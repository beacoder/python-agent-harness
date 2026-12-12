"""Rendering helpers and mixin for the TUI.

Text-trimming helpers, final-check / reasoning strippers, and the
RenderMixin (conversation panel, status bar, Todos panel, scrollback dump).
"""

from __future__ import annotations

import math
import os
import re
import time
from typing import TYPE_CHECKING, Any

from rich import box
from rich.cells import cell_len

try:  # rich has shipped ``_wrap.divide_line`` unchanged since 12.x
    from rich._wrap import divide_line
except ImportError:  # pragma: no cover - older/newer rich layout
    divide_line = None  # type: ignore[assignment]

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..core.models import ImagePart, api_safe, display_args
from ..io.diffrender import render_diff
from ..io.text_filter import is_mode_reminder_text, strip_final_check
from ..prompts import RESERVED_AGENT_NAME
from ..session import config

if TYPE_CHECKING:
    import threading

    from ..entry.controller import Controller
    from .input import UiQuestion

SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

# Cells the status bar's prefix (mode/agent/context) must leave free on
# its first line.  One cell is enough for the bar to stay two rows (the
# status wraps next to the prefix and then onto a second full line), so
# the prefix may never fill the width by itself -- which is what pushed a
# narrow terminal to a third row once the agent name was added.
_MIN_STATUS_CELLS = 1

# message-body colors - distinct from tool colors (tool calls are magenta,
# tool results dim) so roles never blend into tool activity
USER_STYLE = "cyan"
ASSISTANT_STYLE = "green"

# Terminal control sequences, most specific first: string sequences
# (OSC title/clipboard/hyperlink, DCS, SOS, PM, APC) up to their BEL/ST
# terminator -- or the end of the line when unterminated, so a stray
# introducer cannot hide every following line from the user --, CSI
# sequences (cursor movement, screen clearing, colors), both in their
# 7-bit (ESC-prefixed) and 8-bit (C1) forms, other two-byte ESC
# sequences, then any remaining C0/C1 control character except tab and
# newline (\r included: it rewinds the line, letting later text
# overwrite what came before).
_TERMINAL_CONTROL = re.compile(
    r"(?:\x1b[\]PX^_]|[\x90\x98\x9d\x9e\x9f])[^\x07\x1b\x9c\n]*(?:\x07|\x1b\\|\x9c)?"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|\x1b[ -~]?"
    r"|[\x00-\x08\x0b-\x1f\x7f-\x9f]"
)


def sanitize_terminal(text: str) -> str:
    """Strip terminal control sequences from untrusted display text.

    Model output, tool results (file contents, command output, MCP
    results) and diffs are rendered verbatim, and Rich passes escape
    sequences straight through to the terminal: a file the agent read
    could retitle the window, clear or overwrite the screen (hiding
    what actually ran), spoof hyperlinks, or -- on terminals that honor
    OSC 52 -- write the user's clipboard.  Tabs and newlines survive;
    colors in command output are dropped along with everything else.

    Lone surrogates (a non-UTF-8 file read with ``surrogateescape``)
    become U+FFFD: Rich would hand them to the terminal verbatim and the
    UTF-8 encoder raised ``UnicodeEncodeError`` — killing the TUI while
    rendering a restored session.
    """
    return _TERMINAL_CONTROL.sub("", api_safe(text))


# Characters sanitize_terminal would change: any C0/C1 control except
# tab/newline, or a lone surrogate.  A cheap pre-check lets callers skip
# the full regex pass on the common (clean) case.
_NEEDS_SANITIZE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")


def needs_sanitize(text: str) -> bool:
    """Whether sanitize_terminal would change TEXT (cheap pre-check)."""
    return _NEEDS_SANITIZE.search(text) is not None


def safe_markup(value: object) -> str:
    """VALUE made safe to embed in a Rich markup string.

    Paths, error messages and user input interpolated into
    ``f"[red]...{value}...[/red]"`` are parsed as markup: a value like
    ``notes[/draft].md`` raised MarkupError (killing the TUI), and
    ``arr[i]`` silently lost its ``[i]``.  Escapes markup and strips
    terminal control sequences.
    """
    return escape(sanitize_terminal(str(value)))


def _tail_lines(text: str, n: int) -> str:
    """Keep the last N lines of TEXT, marking the cut with an ellipsis."""
    lines = text.splitlines()
    if len(lines) <= n:
        return text
    return "…\n" + "\n".join(lines[-n:])


def _tail_chars(text: str, n: int) -> str:
    """Keep the last N chars of TEXT, marking the cut with an ellipsis."""
    if len(text) <= n:
        return text
    return "…" + text[-n:]


def _head_lines(text: str, n: int) -> str:
    """Keep the first N lines of TEXT, marking the cut with a count."""
    lines = text.splitlines()
    if len(lines) <= n:
        return text
    return "\n".join(lines[:n]) + f"\n… [{len(lines) - n} more lines]"


def _head_chars(text: str, n: int) -> str:
    """Keep the first N chars of TEXT, marking the cut with an ellipsis."""
    if len(text) <= n:
        return text
    return text[:n] + "…"


def _truncate_cells(text: str, cells: int) -> str:
    """Keep the head of TEXT that fits in CELLS terminal cells.

    ``len()`` counts characters, not cells: a CJK/emoji character is two
    cells wide, so a value cut at "N chars" rendered twice as wide as the
    budget it was given and wrapped into an unbudgeted extra line.  The
    ellipsis is part of the budget, so the result never exceeds CELLS.
    """
    if cells <= 0:
        return ""
    if cell_len(text) <= cells:
        return text
    kept: list[str] = []
    used = 0
    for ch in text:
        width = cell_len(ch)
        if used + width > cells - 1:  # leave a cell for the ellipsis
            break
        kept.append(ch)
        used += width
    return "".join(kept) + "…"


def _expand_tabs_cells(line: str, tab_size: int = 8) -> str:
    """Expand tabs in LINE the way rich does: to the next CELL multiple.

    ``str.expandtabs`` counts characters, so a tab behind a CJK character
    (one character, two cells) advances to the wrong column.  rich's
    ``Text.expand_tabs`` measures cells, so measuring must too: a
    tab-separated row was billed as one line while drawing as three.
    """
    if "\t" not in line:
        return line
    out: list[str] = []
    cell_pos = 0
    chunks = line.split("\t")
    last = len(chunks) - 1
    for index, chunk in enumerate(chunks):
        out.append(chunk)
        cell_pos += cell_len(chunk)
        if index == last:
            break
        out.append(" ")  # the tab itself occupies one cell
        cell_pos += 1
        remainder = cell_pos % tab_size
        if remainder:
            pad = tab_size - remainder
            out.append(" " * pad)
            cell_pos += pad
    return "".join(out)


def _wrapped_rows(line: str, width: int) -> int:
    """Rows rich will draw for one LINE at WIDTH.

    ``divide_line`` is rich's own wrapping primitive, so word wrapping
    (a break at a space costs a line even when the cells would fit) and
    folded long words are counted exactly.  A row that is billed short
    overflows the frame and rich's ``Live`` crops it from the BOTTOM --
    exactly the newest rows the budget exists to protect.
    """
    line = _expand_tabs_cells(line)
    if divide_line is not None:
        try:
            return len(divide_line(line, width, fold=True)) + 1
        except Exception:  # pragma: no cover - defensive
            pass
    return max(1, math.ceil(cell_len(line) / width))


def _tool_result_preview(content: str) -> str:
    """Preview of a tool result: first N lines, capped at N chars.

    Tool results (file reads, command output) can be huge — showing only
    a few lines keeps the TUI fast and readable.  The beginning is kept
    (it carries the result/error); the cut is marked explicitly.
    """
    preview = _head_lines(content, config.TOOL_RESULT_PREVIEW_LINES)
    return _head_chars(preview, config.TOOL_RESULT_PREVIEW_CHARS)


def _is_injected_user_text(text: str) -> bool:
    """True for harness-injected user messages (not user input).

    Live sessions flag injected messages directly; these content checks
    cover restored sessions, where the flag is lost in the markdown
    round-trip: the completion nudge, the post-compaction resume message,
    the <system-reminder>-wrapped plan/build-switch prompts (plan.md,
    plan-mode.md, build-switch.md all start with the reminder tag), and
    the plan-exit approval notice.
    """
    injected = {config.NUDGE_MESSAGE, config.RESUME_MESSAGE}
    if text in injected:
        return True
    return is_mode_reminder_text(text)


def _image_indicator(msg: Any) -> str:
    """A short ``[📎 N image(s)]`` suffix for user messages with images.

    ``Message.text()`` skips ``ImagePart`` objects, so without this the
    conversation panel gives no visual cue that an image was attached.
    """
    content = getattr(msg, "content", None)
    if not isinstance(content, list):
        return ""
    count = sum(1 for p in content if isinstance(p, ImagePart))
    if not count:
        return ""
    noun = "image" if count == 1 else "images"
    return f" [📎 {count} {noun}]"


# shared with the headless view (python_agent_harness.io.text_filter); the
# underscore-prefixed names are kept for existing importers
_strip_final_check = strip_final_check


class ToolRow(Text):
    """A panel row owned by a tool call, and therefore a click target.

    ``tool_id`` is the ``ToolCall.id`` the row displays; asking rich for
    the rendered lines of a row and walking the frame with it is how a
    terminal click is traced back to the call it landed on.

    ``expanded`` tells what the row *stands for*: True for every row of
    an expanded block and for its one-line ``▾ no room`` stand-in, False
    for a collapsed call.  A click acts on what is on screen (expand a
    collapsed row, collapse an expanded one or its stand-in).

    On the *header* of an expanded call, ``tool_call`` is the call it
    displays and ``collapsed_row`` its ``▾ no room`` stand-in, so the row
    budget can re-fit the block or fall back to the stand-in.
    """

    def __init__(self, tool_id: str, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tool_id = tool_id
        self.expanded = False
        self.tool_call: Any = None
        self.collapsed_row: ToolRow | None = None
        self.no_room = False
        # header only, see RenderMixin._refit_expanded
        self.refit_cache: dict[tuple[int, int], list[Any]] | None = None


class RenderMixin:
    """Rendering methods for the TUI.

    Expects the host class to provide: ``_controller``, ``console``,
    ``stream_text``, ``reasoning_text``, ``lock``, ``question``, ``agent_running``,
    ``status``, ``_current_tool``, ``round_start``, ``round_user_text``,
    ``_data_event``, ``_history_cache``, ``_history_dirty``,
    ``_round_times``, ``_run_start``.
    """

    if TYPE_CHECKING:
        _controller: Controller
        console: Console
        stream_text: str
        reasoning_text: str
        lock: threading.Lock
        question: UiQuestion | None
        agent_running: bool
        status: str
        _current_tool: str
        round_start: int
        round_user_text: str
        _data_event: threading.Event
        _history_cache: list[Any] | None
        _history_dirty: bool
        _round_times: list[float]
        _run_start: float | None
        _expanded_tools: set[str]
        _last_frame: Any
        _mouse: Any

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------
    def _banner(self) -> Panel:
        """Startup banner: what this build is and how to drive it.

        Two columns (dim key, value) so every hint group wraps under its
        own label instead of under the panel border, which used to split
        sentences mid-phrase ("Up/Down recall | history").  On a terminal
        too narrow for a label column the labels move onto their own line.

        The command list is DERIVED from the runnable set instead of
        being hand-typed: the old literal had already drifted
        (``/explain`` hardcoded although it is a custom command that
        disappears with ``prompts/commands/explain.md``).

        Startup warnings and the LLM log path are rendered INSIDE the
        frame: printed outside it, a long MCP error wrapped to the
        terminal edge as an unstyled wall of text.
        """
        from .. import __version__
        from .input import SLASH_COMMANDS, _custom_slash_commands

        # Every displayed string goes through sanitize_terminal: the
        # custom part of this list comes from FILE NAMES in the commands
        # directory, and a prompt file checked out of a repo is untrusted
        # input -- a name carrying an OSC/CSI sequence would reach the
        # terminal raw and retitle the window or write the clipboard.
        commands = [sanitize_terminal(name) for name in SLASH_COMMANDS]
        for name in _custom_slash_commands(self._controller.configured_command_paths):
            name = sanitize_terminal(name)
            if name and name not in commands:
                commands.append(name)

        project = sanitize_terminal(str(self._controller.project_dir))
        # expanduser, not Path.home(): Path.home() RAISES RuntimeError
        # when neither $HOME nor a passwd entry resolves, and this runs on
        # the startup path -- a HOME-less container would die instead of
        # just showing the full path.  expanduser leaves "~" untouched in
        # that case, which the guard below then treats as "no shortening".
        home = os.path.expanduser("~")
        if home not in ("", "~") and (project == home or project.startswith(home + os.sep)):
            project = "~" + project[len(home) :]
        logs = ""
        if config.LLM_LOG_ENABLED:
            logs = sanitize_terminal(str(self._controller.client.log_path or ""))
        # Every VALUE is built as Text: rich parses a plain-string table
        # cell as markup, so one bracket in a value (a warning naming
        # notes[/draft].md) raised MarkupError from the render thread and
        # killed the TUI.  Same convention as _todos_panel.
        rows: list[tuple[str, Text]] = [
            ("commands", Text(" ".join(commands))),
            (
                "input",
                Text("Enter newline · Esc+Enter or Alt+Enter submit · Tab complete · ↑↓ history"),
            ),
            ("keys", Text("Ctrl-C cancels the running task · Ctrl-D or /exit quits")),
            ("attach", Text("@path image/text file · @https://… web image")),
            ("project", Text(project, no_wrap=True, overflow="ellipsis")),
        ]
        if logs:
            rows.append(("logs", Text(logs, no_wrap=True, overflow="ellipsis")))
        for index, warning in enumerate(self._controller.startup_warnings):
            rows.append(
                ("warning" if index == 0 else "", Text(sanitize_terminal(warning), style="yellow"))
            )

        width = getattr(self.console, "width", None) or 80
        panel_width = min(width, 96)
        label_width = max(cell_len(label) for label, _ in rows)
        # Cells the label column and the frame eat before the value column
        # gets anything: 2 borders, 2 panel padding (1 each side) and the
        # grid's 2-cell column padding.  Below 24 cells of value room the
        # labels take their own line -- side by side, a long label would
        # leave the value a couple of cells and wrap it into confetti.
        stacked = panel_width - (label_width + 6) < 24
        if stacked:
            grid = Table.grid()
            for label, value in rows:
                if label:
                    grid.add_row(Text(label, style="dim"))
                grid.add_row(value)
        else:
            grid = Table.grid(padding=(0, 2))
            grid.add_column(style="dim", no_wrap=True, justify="right")
            grid.add_column()
            for label, value in rows:
                grid.add_row(Text(label), value)
        # Rich CUTS a title that does not fit on the border (no ellipsis,
        # so a 20-cell terminal showed "python-agent-harness 1."), and a
        # title clipped mid-word is worse than a shorter one: pick the
        # longest variant that fits, and drop it where even the name
        # alone would be cut.  The -6 is rich's budget: 2 border cells,
        # the space it pads each side of a title with, and 2 more so the
        # border never starts with the title.
        title: Text | None = None
        for candidate in (
            f"python-agent-harness {__version__} — interactive AI coding agent",
            f"python-agent-harness {__version__}",
            "python-agent-harness",
        ):
            if panel_width - 6 >= cell_len(candidate):
                title = Text(candidate, style="bold cyan")
                break
        # A subtitle is drawn over the bottom border: below this width it
        # would be cut mid-word ("/help for the full command re") and the
        # /help hint is useless anyway once the commands row lists it.
        subtitle = (
            Text("/help for the full command reference", style="dim") if panel_width >= 60 else None
        )
        return Panel(
            grid,
            title=title,
            subtitle=subtitle,
            subtitle_align="right",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
            width=panel_width,
        )

    def _build_history_rows(self, full: bool = False) -> list[Any]:
        """Rows for the stored conversation (messages + todos). No stream.

        FULL=True renders the WHOLE conversation with uncapped
        user/assistant bodies (the post-run scrollback dump, where every
        round must be readable).  FULL=False renders only the LATEST
        round — the messages from ``self.round_start`` onward — with the
        tail caps, so the live panel focuses on the current interaction
        instead of replaying every previous round.
        """
        rows: list[Any] = []
        calls_by_id: dict[str, Any] = {}
        all_messages = self._controller.last_messages or []
        # tool-call lookup spans the whole conversation so a diff still
        # resolves even if its call landed in an earlier round
        for m in all_messages:
            if m.role == "assistant" and m.tool_calls:
                for tc in m.tool_calls:
                    calls_by_id[tc.id] = tc

        if full:
            messages = all_messages
        else:
            # clamp: compaction / clear / restore can shrink
            # last_messages below the recorded boundary
            start = min(self.round_start, len(all_messages))
            messages = all_messages[start:]
            # before the round's user message is mirrored into
            # last_messages (during the first assistant stream), show
            # the text the user just submitted so the round isn't blank
            if len(all_messages) <= self.round_start and self.round_user_text:
                body = _tail_lines(sanitize_terminal(self.round_user_text), 12)
                if body.strip():
                    rows.append(Markdown(f"**user:** {body}", style=USER_STYLE, hyperlinks=False))

        # Markdown rows use hyperlinks=False: Rich would otherwise turn
        # [text](url) into a terminal hyperlink showing only TEXT, so
        # model output or a file could display one URL while the click
        # opens another.  Unlinked, the real target is printed beside it.
        for m in messages:
            text = sanitize_terminal(m.text())
            # compacted summaries live in the user turn (system prompt is
            # separate); match on content so both live sessions and
            # restored files (role lost in the markdown round-trip) render
            if text.startswith("**[Compacted Summary]**"):
                rows.append(Text("📦 " + _tail_chars(text, 200), style="dim italic"))
                continue
            if m.role == "user":
                # harness-injected messages (completion nudge,
                # plan/build-mode prompts, build-switch notices,
                # plan-exit approval): they drive the agent loop, but the
                # user never typed them — keep them out of the
                # conversation panel.  The flag covers live sessions; the
                # content checks catch restored sessions, where the flag
                # is lost in the markdown round-trip.
                if m.injected or _is_injected_user_text(m.text()):
                    continue
                body = text if full else _tail_lines(text, 12)
                indicator = _image_indicator(m)
                if body.strip() or indicator:
                    rows.append(
                        Markdown(
                            f"**user:** {body.strip()}{indicator}",
                            style=USER_STYLE,
                            hyperlinks=False,
                        )
                    )
            elif m.role == "assistant":
                body = _strip_final_check(text)
                if not full:
                    body = _tail_lines(body, 12)
                if isinstance(m.reasoning, str) and m.reasoning:
                    # reasoning is kept out of content; a marker shows it happened
                    rows.append(Text("reasoning ...", style="dim"))
                if m.tool_calls:
                    for tc in m.tool_calls:
                        rows.extend(self._tool_call_rows(tc, live=not full))
                if body.strip():
                    rows.append(
                        Markdown(f"**assistant:** {body}", style=ASSISTANT_STYLE, hyperlinks=False)
                    )
            elif m.role == "tool":
                preview = _tool_result_preview(text)
                name = sanitize_terminal((m.name or "tool").lower())
                call = calls_by_id.get(m.tool_call_id)
                # tool failures surface as "Error: ..." results (agent
                # containment, missing args, MCP-reported errors)
                failed = (m.text() or "").startswith("Error")
                marker = "✗" if failed else "✓"
                marker_style = "bold red" if failed else "green"
                elapsed = ""
                if call is not None and call.elapsed is not None:
                    elapsed = f" ({call.elapsed:.1f}s)"
                row = Text(style="dim")
                row.append(f"{marker} {name} result{elapsed}:", style=marker_style)
                row.append(f"\n{preview}")
                # media rides on one injected user message after the
                # round's tool results — surface it here, not as a user row
                if call is not None and call.image_count:
                    count = call.image_count
                    noun = "image" if count == 1 else "images"
                    row.append(f" [📎 {count} {noun} attached]", style="cyan")
                rows.append(row)
                if call is not None and call.diff:
                    rows.append(render_diff(sanitize_terminal(call.diff)))
        return rows

    def _tool_call_rows(self, tc: Any, live: bool = True) -> list[Any]:
        """Rows for one tool call: collapsed by default, expanded on click.

        Collapsed: a single magenta ``▶ tool: Name(k=v, ...)`` line with
        truncated argument values — the compact panel row.

        Expanded: the ``▶`` header line plus one indented row per
        argument carrying the value in full, so a long Bash command can
        be read in place.  Expansion is per tool-call id and happens
        only when the user clicks the ``▶`` row (there is no other
        trigger).

        The expanded rows are sized to the visible area as a *block*:
        the whole call (header + values) has to fit the row budget,
        because ``_apply_budget`` drops a call's rows oldest-first —
        otherwise a tall value would push the header off the panel and
        the expansion would look like a bare ``▾``.  Values are trimmed
        with an ellipsis to make that fit, never silently hidden.

        Every returned row is a ``ToolRow`` carrying the call id, which
        is how ``_on_mouse_click`` maps a clicked terminal row back to
        the call it belongs to (the continuation rows included, so a
        click anywhere in an expanded call collapses it again).
        """
        if tc.id not in getattr(self, "_expanded_tools", ()):
            return [self._collapsed_tool_row(tc)]
        if not display_args(tc.arguments, limit=1):
            # nothing to expand (no arguments, only ``content``, or JSON
            # the model truncated): the one-line row already shows it
            # all, so a click must not turn it into a "no room" stand-in
            return [self._collapsed_tool_row(tc)]
        # The one-line stand-in for this block when it cannot be shown
        # (here, or later in _apply_budget when newer rows took the room)
        no_room = self._no_room_tool_row(tc)
        expanded = self._expanded_tool_rows(tc, no_room)
        if expanded:
            return expanded
        # The block cannot be shown whole (tiny terminal, huge or very
        # wide argument): show the one-line placeholder instead of a
        # ``▾`` header whose values were dropped, but keep the request so
        # the block appears on a later rebuild once there is room.  The
        # post-run dump (not LIVE) is not clickable: plain form.
        return [no_room] if live else [self._collapsed_tool_row(tc)]

    def _no_room_tool_row(self, tc: Any) -> ToolRow:
        """One-line form of an expanded call that has no room to show.

        Marked (``▾ no room``) and flagged ``expanded`` so it behaves
        like the block it stands in for: a click collapses the request.
        An unmarked one looked collapsed, so a click changed nothing.
        """
        width = max(1, getattr(self.console, "width", None) or 80)
        mark = " ▾ no room" if width >= 40 else " ▾" if width >= 3 else ""
        row = self._collapsed_tool_row(tc)
        label = _truncate_cells(row.plain, max(1, width - cell_len(mark)))
        placeholder = ToolRow(tc.id, label, style="magenta")
        placeholder.append(mark, style="dim")
        placeholder.expanded = True
        placeholder.no_room = True
        return placeholder

    def _collapsed_tool_row(self, tc: Any) -> ToolRow:
        """The single-line ``▶ tool: Name(k=v, ...)`` form of TC.

        Cut to the console width in *cells* and not just chars: the row
        is the click target (and the fallback the budget substitutes for
        an expanded block that no longer fits), so it must cost exactly
        one line whatever the argument contains.
        """
        args = display_args(tc.arguments, limit=100)
        if not args:
            label = f"▶ tool: {sanitize_terminal(tc.name)}"
        else:
            params = " ".join(f"{k}={v}" for k, v in args.items())
            label = f"▶ {sanitize_terminal(f'tool: {tc.name}({params})')}"
        width = max(1, getattr(self.console, "width", None) or 80)
        return ToolRow(tc.id, _truncate_cells(label, width), style="magenta")

    def _expanded_tool_rows(
        self, tc: Any, collapsed: ToolRow, lines: int | None = None
    ) -> list[Any]:
        """Header plus one row per argument, or [] if the block cannot fit.

        The line budget (LINES, default ``_expanded_block_lines()``) is
        handed out in *cells* and re-measured after each row, so the
        returned block always occupies at most that many lines: the
        header and its values stay together, and the frame stays inside
        the terminal (a cropped frame has no usable click mapping).
        ``_apply_budget`` calls this again with the space actually left
        when newer rows took part of the default budget.
        """
        args = display_args(tc.arguments, limit=config.TOOL_EXPANDED_ARG_CHARS)
        if not args:
            return []
        if lines is None:
            lines = self._expanded_block_lines()
        width = max(1, getattr(self.console, "width", None) or 80)
        head = ToolRow(tc.id, "▶ ", style="magenta")
        head.append(sanitize_terminal(f"tool: {tc.name} "), style="magenta")
        count = len(args)
        head.append(f"({count} argument{'s' if count != 1 else ''}) ", style="dim")
        head.append("▾", style="dim")
        head.expanded = True
        head.tool_call = tc
        head.collapsed_row = collapsed
        rows: list[Any] = [head]
        left = lines - self._est_lines(head, width)
        if left < count:
            return []  # not even one line per value: never show a partial block
        pending = count
        for key, value in args.items():
            prefix = f"    {key} = "
            # Sanitize BEFORE cutting: a cut through an escape sequence
            # leaves a fragment (``ESC [ 3``) that sanitizing cannot
            # recognise any more, so its tail would show up as literal
            # text ("echo 31…") — and the escape bytes would eat cells
            # the user paid for.
            clean = sanitize_terminal(value)
            share = max(1, left // max(1, pending))
            cells = self._expanded_value_cells(clean, share, prefix)
            row = ToolRow(tc.id, prefix + _truncate_cells(clean, cells), style="dim")
            row.expanded = True
            left -= self._est_lines(row, width)
            pending -= 1
            rows.append(row)
        if left < 0:
            return []  # the block does not fit: never show a partial one
        return rows

    def _expanded_value_cells(self, value: str, lines: int, prefix: str) -> int:
        """Cells VALUE may use so that ``prefix + value`` fits in LINES lines.

        ``TOOL_EXPANDED_ARG_CHARS`` is an absolute ceiling, and it is
        taller than a short terminal can show, so the cap is scaled to
        the visible area and divided between the arguments (see
        ``_expanded_tool_rows``).

        The scale is found by measuring instead of by arithmetic:
        ``lines * width - len(prefix)`` ignores where rich actually
        wraps.  A value that cannot fit after the prefix is folded onto
        a *fresh* line, so the prefix keeps a line of its own and that
        formula over-ran the budget by the prefix's width -- the retry
        loop then walked down to one line.

        The guess walks only one measurement per row: either the value
        continues on the prefix's line (``lines`` rows of ``width`` minus
        the prefix) or it is folded onto a fresh line, wasting the rest
        of the prefix's line (``lines - 1`` full rows, or one row when
        the value must share the prefix's line).  A measurement decides;
        a binary search only runs when the guess was too generous.
        """
        width = max(1, getattr(self.console, "width", None) or 80)
        ceiling = max(1, min(config.TOOL_EXPANDED_ARG_CHARS, cell_len(value)))
        guess = max(
            1,
            min(ceiling, lines * width - cell_len(prefix), max(width, (lines - 1) * width)),
        )

        def fits(cells: int) -> bool:
            row = ToolRow("", prefix + _truncate_cells(value, cells), style="dim")
            return self._est_lines(row, width) <= lines

        if fits(guess):
            return guess
        low, high = 1, guess
        while low < high:
            mid = (low + high + 1) // 2
            if fits(mid):
                low = mid
            else:
                high = mid - 1
        return low

    def _expanded_block_lines(self) -> int:
        """Lines an expanded tool call may occupy on screen.

        It must fit next to the status bar and the pinned Todos panel;
        a frame taller than the terminal gets cropped, and a cropped
        frame has no usable click mapping.
        """
        return max(1, self._visible_row_cap() - 3)

    def _todos_panel(self) -> Group | None:
        """Todos section — rebuilt every frame (not cached), so a
        TodoWrite call shows up immediately even mid-run.

        Defensive against non-dict items / non-str fields: todos come
        from the model, and this runs on the main render thread where a
        raise would kill the TUI (session.update_todos already
        normalizes at the boundary; this covers direct assignment).
        """
        if not self._controller.todos:
            return None
        width = max(1, getattr(self.console, "width", None) or 80)
        t = Table.grid(padding=(0, 1))
        for raw in self._controller.todos[-8:]:
            if isinstance(raw, dict):
                status = raw.get("status", "")
                if not isinstance(status, str):
                    status = ""  # dict.get needs a hashable key
                mark = {"completed": "✅", "in_progress": "⏳", "pending": "⬜"}.get(status, "•")
                content = str(raw.get("content", ""))
            else:
                mark, content = "•", repr(raw)
            # One line per todo: the panel is pinned, and its height is
            # reserved by _visible_row_cap as exactly 1 title + 1 row per
            # todo.  A wrapping content made the panel taller than that
            # reservation, so the frame outgrew the terminal and rich
            # cropped it -- losing the newest conversation rows and
            # leaving every click without a row mapping.
            room = max(1, width - cell_len(mark) - 2)  # + column padding
            # Text, not str: add_row parses plain strings as markup, so a
            # model-written todo like "fix [/tmp] paths" raised
            # MarkupError on the render thread and killed the TUI
            t.add_row(mark, Text(_truncate_cells(sanitize_terminal(content), room)))
        return Group(Text("Todos", style="bold"), t)

    def _history_rows(self) -> list[Any]:
        """Cached history rows; rebuilt only when the conversation changes.

        During streaming only the stream row changes, so we must NOT
        rebuild (and re-parse Markdown for) the whole conversation every
        frame — that cost is what made the scroll lag behind the text.
        """
        with self.lock:
            dirty = self._history_dirty
            cache = self._history_cache
        if dirty or cache is None:
            built = self._build_history_rows()
            with self.lock:
                self._history_cache = built
                self._history_dirty = False
            return list(built)
        return list(cache)

    def _stream_row(self, lines: int | None = None) -> Text | None:
        """Live stream row (cheap Text, tail-capped to LINES lines).

        Reasoning shows dim while it is the only output; once answer text
        arrives it collapses to the same marker history uses.
        """
        with self.lock:
            stream = self.stream_text
            reasoning = getattr(self, "reasoning_text", "")
        cap = self._visible_row_cap()
        width = getattr(self.console, "width", None) or 80
        if lines is None:
            lines = max(3, cap - 3)
        # Sanitize BEFORE stripping: a control sequence inside the
        # [FINAL CHECK] header ("[FINAL\x1b[0m CHECK]") would otherwise
        # defeat the header match and leak the block.
        if needs_sanitize(stream):
            stream = sanitize_terminal(stream)
        # Strip on the FULL buffer: the header can sit arbitrarily far
        # before the tail, so windowing first would leak the block.
        stream = _strip_final_check(stream)
        window = max(lines * max(1, width) * 2, 8192)
        if len(stream) > window:
            stream = stream[-window:]
        if not stream:
            if not reasoning:
                return None
            reasoning = reasoning[-window:]
            if needs_sanitize(reasoning):
                reasoning = sanitize_terminal(reasoning)
            preview = _tail_chars(_tail_lines(reasoning, lines), lines * max(1, width))
            row = Text(f"reasoning: {preview}", style="dim")
        else:
            preview = _tail_lines(stream, lines - 1 if reasoning else lines)
            preview = _tail_chars(preview, lines * max(1, width))
            row = Text(style=ASSISTANT_STYLE)
            if reasoning:
                row.append("reasoning ...\n", style="dim")
            row.append(f"assistant: {preview}")
        # blinking block cursor, 2 Hz phase (same clock as the spinner)
        if int(time.time() * 2) % 2 == 0:
            row.append("▍")
        return row

    def _render_conversation(self) -> Group | Text:
        rows = self._history_rows()
        stream_row = self._stream_row()
        kept = self._apply_budget(rows + ([stream_row] if stream_row is not None else []))
        # An expanded call is what the user chose to read, but the
        # stream row is the newest row and takes the budget first (up to
        # the whole panel), squeezing the block down to its one-line
        # fallback (or a sliver) for as long as the reply streams.  When
        # the block is not shown whole, the stream yields to a third of
        # the panel -- but only if that shows more of the block, so one
        # already out of view never costs the stream its height.
        expanded = [r for r in rows if getattr(r, "expanded", False)]
        if stream_row is not None and expanded:
            width = getattr(self.console, "width", None) or 80

            def shown(candidate: list[Any]) -> int:
                # block lines actually readable: the one-line "no room"
                # stand-in is not worth two thirds of the stream
                return sum(
                    self._est_lines(r, width)
                    for r in candidate
                    if getattr(r, "expanded", False) and not getattr(r, "no_room", False)
                )

            before = shown(kept)
            shorter = None
            if before < shown(expanded):
                shorter = self._stream_row(max(3, self._visible_row_cap() // 3))
            if shorter is not None:
                retry = self._apply_budget([*rows, shorter])
                if shown(retry) > before:
                    kept = retry
        return Group(*kept) if kept else Text("(empty)")

    def _apply_budget(self, rows: list[Any]) -> list[Any]:
        """Keep the NEWEST rows that fit the visible terminal area.

        rich's Live crops a too-tall frame from the bottom, which would
        hide exactly the rows that matter (the latest progress), so we
        drop old rows first and keep the newest content on screen.

        Rows belonging to one tool call form a unit: an expanded call is
        kept or dropped whole, never split, so a click target can never
        end up on screen without the header (or the values) it
        describes.
        """
        width = getattr(self.console, "width", None) or 80
        budget = self._visible_row_cap()
        units: list[list[Any]] = []
        for row in rows:
            tool_id = getattr(row, "tool_id", None)
            if tool_id is not None and units:
                previous = units[-1]
                if getattr(previous[0], "tool_id", None) == tool_id:
                    previous.append(row)
                    continue
            units.append([row])
        kept: list[list[Any]] = []
        for unit in reversed(units):
            est = sum(self._est_lines(row, width) for row in unit)
            if budget - est < 0:
                # The block no longer fits (newer rows -- its own
                # result, the stream -- took part of the space it was
                # sized for).  Re-fit it to what is left, so the values
                # stay readable; only when not even a minimal block fits
                # fall back to its one-line form, so the row the user
                # just clicked never vanishes.
                head = unit[0]
                collapsed = getattr(head, "collapsed_row", None)
                if getattr(head, "tool_call", None) is not None and budget > 0:
                    refit = self._refit_expanded(head, budget)
                    if refit:
                        kept.append(refit)
                        budget -= sum(self._est_lines(row, width) for row in refit)
                        continue
                if collapsed is not None:
                    fallback_est = self._est_lines(collapsed, width)
                    if budget - fallback_est >= 0:
                        kept.append([collapsed])
                        budget -= fallback_est
                continue  # older rows are dropped once the budget is spent
            kept.append(unit)
            budget -= est
        return [row for unit in reversed(kept) for row in unit]

    def _refit_expanded(self, head: ToolRow, lines: int) -> list[Any]:
        """HEAD's block re-sized to LINES, memoised on HEAD itself.

        ``_apply_budget`` runs on every frame (30/s while streaming) and
        sizing a block measures each value a few times, so the result is
        kept for as long as the space and the width are the same -- the
        common case between two stream deltas.  The memo lives on the
        header row, so it is dropped together with the history rows it
        belongs to (every history rebuild starts afresh).
        """
        width = getattr(self.console, "width", None) or 80
        if head.tool_call is None or head.collapsed_row is None:
            return []
        if head.refit_cache is None:
            head.refit_cache = {}
        key = (lines, width)
        rows = head.refit_cache.get(key)
        if rows is None:
            if len(head.refit_cache) > 64:
                head.refit_cache.clear()
            rows = self._expanded_tool_rows(head.tool_call, head.collapsed_row, lines)
            head.refit_cache[key] = rows
        return rows

    def _round_time(self, round_no: int) -> str | None:
        """Formatted HH:MM:SS start time of round N, if recorded.

        Live runs record their start times here; for restored sessions
        the times come back from the persisted session metadata
        (``store.round_times``).
        """
        idx = round_no - 1
        times = self._round_times or self._controller.store.round_times
        if 0 <= idx < len(times):
            return time.strftime("%H:%M:%S", time.localtime(times[idx]))
        return None

    def _dump_conversation(self) -> None:
        """Print the full conversation into the terminal scrollback.

        The Live display overwrites its frames in place and the frame
        budget drops anything that doesn't fit the visible area, so the
        conversation never reaches the terminal's scrollback during a
        run.  When the run finishes, print it again as plain lines so
        the user can scroll back through everything that happened.

        Each user message starts a new round; rounds after the first
        are separated by a rule line (with the round's start time when
        it was recorded live).

        Unlike the live panel, message bodies are printed UNCAPPED
        (``full=True``): the live panel tail-caps long replies to the
        newest lines, but the dump is where the whole answer becomes
        readable — a capped dump would hide the head of long
        summaries exactly like the live view.
        """
        rows = self._build_history_rows(full=True)
        if not rows:
            return
        self.console.print()
        self.console.print("[dim]— full conversation —[/dim]")
        round_no = 0
        for row in rows:
            # a displayed user row starts a new round (injected prompts
            # are already filtered out of the rows)
            if isinstance(row, Markdown) and getattr(row, "markup", "").startswith("**user:**"):
                round_no += 1
                if round_no > 1:
                    title = f"round {round_no}"
                    ts = self._round_time(round_no)
                    if ts is not None:
                        title += f" · {ts}"
                    self.console.rule(title, style="dim")
            self.console.print(row)
        # per-run total, mirroring the per-tool elapsed on tool results
        if self._run_start is not None:
            elapsed = time.time() - self._run_start
            self.console.print(f"[green]✓ time spent ({elapsed:.1f}s):[/green]")

    def _visible_row_cap(self) -> int:
        """Max conversation rows that fit the visible terminal area.

        Uses the live terminal height when known (rich reports None for
        non-terminals, e.g. tests), reserving lines for the status bar,
        the input prompt and the pinned Todos section when visible.

        The status bar is measured instead of assumed: it wraps on a
        narrow terminal, and reserving too little made the whole frame
        taller than the screen (rich then crops it, which leaves no
        usable click mapping).  The result is never below 1, so a tiny
        terminal degrades to "hardly any conversation" rather than to a
        frame that no longer fits.
        """
        height = getattr(self.console, "height", None)
        if not height or height <= 0:
            return 60
        status = self._frame_height(self._status_bar()) or 2
        reserved = status + 1  # + the input prompt
        if self._controller.todos:
            reserved += min(len(self._controller.todos), 8) + 1
        return max(1, height - reserved)

    @staticmethod
    def _est_lines(row: Any, width: int) -> int:
        """Estimated wrapped-line count for ROW at WIDTH (budget math).

        The estimate must never be a LOWER bound: ``_apply_budget`` keeps
        the newest rows by subtracting estimates from a fixed budget, so
        an under-count lets the frame overflow and rich's ``Live`` crops
        it from the BOTTOM -- hiding exactly the newest rows the budget
        exists to protect.

        Real newlines are counted (a ``Group`` -- e.g. a rendered diff --
        recurses into its renderables), and the per-line count comes from
        rich's own wrapping primitive (``divide_line``), so word wrapping
        and double-width characters are counted exactly: a naive
        ``len(line) / width`` billing under-counted by a line per row on
        a value like ``k0 = 'vvv…'`` (wrapping happens at the space).
        """
        width = max(1, width)

        def _wrapped(text: str) -> int:
            return sum(1 if not line else _wrapped_rows(line, width) for line in text.split("\n"))

        if isinstance(row, Text):
            return _wrapped(row.plain)
        if isinstance(row, Markdown):
            return _wrapped(row.markup)
        if isinstance(row, Panel):
            inner = getattr(row.renderable, "renderables", None)
            if isinstance(inner, (list, tuple)):
                return 3 + sum(RenderMixin._est_lines(child, width) for child in inner)
            return 3 + RenderMixin._est_lines(row.renderable, width)
        if isinstance(row, Group):
            return sum(RenderMixin._est_lines(child, width) for child in row.renderables)
        if isinstance(row, Table):
            # One line per table row: the Todos panel truncates its
            # content, so a row never wraps and must not be billed as a
            # single line for the whole table.  A *bordered* table also
            # draws a frame (top/bottom edge, header and its separator)
            # and wraps each cell to its column, so billing it as one
            # line per row under-counted a 2-row table as 2 against the
            # 6 lines it drew -- the same "free space" bug that lets the
            # frame outgrow the terminal.
            rows = max(1, len(row.rows))
            pad = row.padding[0] if row.padding else 0
            framed = row.box is not None or bool(row.show_edge)
            if not framed:
                # grid table: no frame, no wrapping (content is truncated
                # by the caller), so the row count is exact
                return rows * (1 + 2 * pad)
            lines = 2  # top and bottom edge
            if row.show_header and row.columns:
                lines += 2  # header row and its separator
            columns = row.columns or []
            # a column is at least width // ncols wide, so a cell needs at
            # most this many lines even when rich wraps it
            narrowest = max(1, width // max(1, len(columns)))
            for index in range(rows):
                tallest = 1
                for column in columns:
                    cells = getattr(column, "_cells", ())
                    if index >= len(cells):
                        continue
                    cell = cells[index]
                    text = cell.plain if isinstance(cell, Text) else str(cell or "")
                    tallest = max(tallest, _wrapped_rows(text, narrowest))
                lines += tallest + 2 * pad
            return lines
        return 1

    def _render_frame(self) -> Group:
        """Full frame: status bar + Todos pinned on top, conversation below.

        The status bar and the Todos panel are placed FIRST so they stay
        visible no matter how tall the conversation gets — the Todos list
        is pinned like a second mode line instead of competing with the
        conversation rows for the visible budget.

        The frame is remembered (``_last_frame``) so a mouse click can be
        traced back to the row it landed on: the click handler needs the
        exact renderable that produced the visible lines.
        """
        parts: list[Any] = [self._status_bar()]
        todos = self._todos_panel()
        if todos is not None:
            parts.append(todos)
        parts.append(self._render_conversation())
        frame = Group(*parts)
        self._last_frame = frame
        return frame

    # ------------------------------------------------------------------
    # mouse clicks (expand / collapse a tool call)
    # ------------------------------------------------------------------
    def _frame_rows(self, frame: Any) -> list[Any]:
        """Flatten FRAME into its rows, in render order."""
        rows: list[Any] = []
        for part in getattr(frame, "renderables", (frame,)):
            inner = getattr(part, "renderables", None)
            if isinstance(inner, (list, tuple)) and isinstance(part, Group):
                rows.extend(inner)
            else:
                rows.append(part)
        return rows

    def _frame_top(self, total: int) -> int | None:
        """Screen row (1-based) where the frame's first line is drawn.

        The terminal is asked for its cursor row, which sits on the
        frame's last line (rich paints the live renderable through a
        render hook, so its trailing newline lands *before* the frame):
        the top is therefore ``cursor - total + 1``.  Asking is the only
        exact option — a short frame is *not* bottom-anchored, since rich
        repaints from wherever the cursor happened to be, so assuming the
        panel ends at the last row would shift every click by the empty
        space left below it.

        Falls back to the bottom-anchored assumption when no terminal
        answers (``TERM`` without DSR support, unit tests), and returns
        None when the frame is taller than the screen: rich then crops
        it and rows no longer map onto it.
        """
        height = getattr(self.console, "height", None)
        mouse = getattr(self, "_mouse", None)
        if mouse is not None and height and total <= height:
            cursor = mouse.cursor_row()
            if cursor is not None:
                top = cursor - total + 1
                if 1 <= top <= height:
                    return top
        if not height or total > height:
            return None
        return height - total + 1

    def _frame_height(self, frame: Any) -> int | None:
        """Rendered line count of FRAME, or None if it cannot be rendered."""
        try:
            return len(self.console.render_lines(frame, self.console.options, pad=False))
        except Exception:
            return None

    def _panel_top(self) -> tuple[Any, int, int] | None:
        """(frame, line count, screen row of its first line) for a click.

        The frame is captured, measured, and only then is the terminal
        asked for the cursor row — and if the panel repainted in
        between, the answer describes the *newer* frame while the
        measurement describes the old one, so the mapping would be off
        by however many rows the panel shifted.  The identity check
        catches that and measures the fresh frame instead (bounded, so
        a panel that repaints non-stop still yields the best guess
        rather than ignoring the click).
        """
        result: tuple[Any, int, int] | None = None
        for _ in range(3):
            frame = getattr(self, "_last_frame", None)
            if frame is None:
                return None
            total = self._frame_height(frame)
            if total is None:
                return None
            top = self._frame_top(total)
            if top is None:
                return None
            result = (frame, total, top)
            if getattr(self, "_last_frame", None) is frame:
                break
        return result

    def _toggle_tool_at(self, row: int) -> Any:
        """Tool-call id displayed at terminal ROW (1-based), or None."""
        part = self._tool_row_at(row)
        return None if part is None else part.tool_id

    def _tool_row_at(self, row: int) -> Any:
        """The ``ToolRow`` drawn at terminal ROW (1-based), or None.

        Lines are counted with rich's own renderer, so wrapped rows and
        diffs are accounted for exactly: an estimate would drift by a
        line or two and toggle the wrong call.  Only runs on a click,
        so the extra render pass costs nothing in the redraw loop.
        """
        located = self._panel_top()
        if located is None:
            return None
        frame, total, top = located
        line = row - top
        if line < 0 or line >= total:
            return None
        offset = 0
        for part in self._frame_rows(frame):
            row_height = self._frame_height(part)
            if row_height is None:
                return None
            if getattr(part, "tool_id", None) is not None and offset <= line < offset + row_height:
                return part
            offset += row_height
        return None

    def _on_mouse_click(self, column: int, row: int) -> None:
        """Expand/collapse the tool call under a left click.

        ``row`` is 1-based, counted from the top of the terminal.  The
        click is ignored unless it lands on a `▶` tool row of the live
        panel; the run's stream keeps rendering either way.

        The click acts on what the row shows: a collapsed row asks for
        the expansion; an expanded block -- or its ``▾ no room``
        stand-in, when it cannot fit -- is collapsed.  The stand-in is
        marked so the user can see the request is pending; an unmarked
        one looked collapsed, so clicking it changed nothing on screen.
        """
        with self.lock:
            if not self.agent_running:
                return
        part = self._tool_row_at(row)
        if part is None:
            return
        expanded = getattr(self, "_expanded_tools", None)
        if expanded is None:
            return
        if getattr(part, "expanded", False):
            expanded.discard(part.tool_id)
        else:
            expanded.add(part.tool_id)
        with self.lock:
            self._history_dirty = True
        self._data_event.set()

    def _status_bar(self) -> Text:
        mode = self._controller.plan_mode.mode.value
        mode_style = "bold yellow" if mode == "plan" else "bold green"
        mode_display = f" [{mode.upper()}]"
        agent_name = getattr(self._controller.store, "agent", None)
        custom_agent = bool(agent_name)
        # Shown unconditionally: the store holds None for the built-in
        # default agent, and a switch to the default agent (or a restored
        # session) must still be visible, or the bar cannot tell the user
        # which prompt is in effect.
        display_name = str(agent_name or RESERVED_AGENT_NAME)
        # The name is an agent file's frontmatter ``name:`` (or its stem)
        # and is otherwise unvalidated: sanitize it like every other
        # untrusted display path and flatten whitespace, or a name could
        # carry escape sequences (clear the screen, spoof hyperlinks) or
        # newlines that split the pinned bar into unaccounted rows.
        if needs_sanitize(display_name):
            display_name = sanitize_terminal(display_name)
        display_name = " ".join(display_name.split())
        agent_style = "bold magenta" if custom_agent else "dim"
        ratio = self._controller.context_ratio
        ctx = ""
        if ratio is not None:
            pct = round(ratio * 100)
            trigger = round(config.CONTEXT_TRIGGER * 100)
            filled = round(ratio * 10)
            bar = "▓" * filled + "░" * (10 - filled)
            ctx = f" [Ctx:{bar} {pct}%/{trigger}%]"
        # Budget the prefix so it cannot wrap by itself: the status takes
        # at least _MIN_STATUS_CELLS of line 1, and the bar is at most two
        # lines.  On a narrow terminal drop the context gauge first, then
        # shorten the agent name (a long profile name must not push the
        # bar to three rows); the mode tag is never dropped.
        width = self.console.width or 80
        budget = max(1, width - _MIN_STATUS_CELLS)
        name_cells = budget - cell_len(mode_display) - 2  # " @" + one cell left
        agent_display = f" @{_truncate_cells(display_name, name_cells)}" if name_cells > 1 else ""
        if ctx and cell_len(mode_display) + cell_len(agent_display) + cell_len(ctx) > budget:
            ctx = ""
        t = Text()
        t.append(mode_display, style=mode_style)
        t.append(agent_display, style=agent_style)
        if ctx:
            over = ratio is not None and ratio >= config.CONTEXT_TRIGGER
            t.append(ctx, style="bold" if over else "")
        if self._controller.save_error:
            t.append(" [!save]", style="red bold")
        if self.agent_running:
            frame = SPINNER_FRAMES[int(time.time() * 10) % len(SPINNER_FRAMES)]
            t.append(f" {frame}", style="bold cyan")
            with self.lock:
                tool = self._current_tool
                status = self.status
            if tool:
                t.append(f" {sanitize_terminal(tool)}", style="bold cyan")
        elif self.question is not None:
            t.append(" ❓", style="yellow")
            with self.lock:
                status = self.status
        else:
            with self.lock:
                status = self.status
        t.append(self._fit_status(cell_len(str(t)), status), style=self._status_style())
        return t

    def _fit_status(self, used: int, msg: str) -> str:
        """Fit the status message on the status bar: up to two lines.

        Line 1 shares its row with the mode/context prefix (``used``
        cells); line 2 gets the full terminal width.  Newlines in the
        message are flattened, words break at spaces where possible,
        and anything beyond two lines is truncated with an ellipsis.

        The status is the one display path that reaches the terminal
        unsanitized: it is set from endpoint/MCP error text
        (``error_display_text``) and ``_on_log`` messages (``agent
        error: {e}``, ``compaction failed: {e}``, ``MCP: [{server}]
        {err}``), any of which can carry a hostile server's escape
        sequences.  Strip them here -- the single sink for every status
        source -- mirroring the sibling paths (tool name, history rows)
        that already call ``sanitize_terminal``.  Sanitizing BEFORE the
        newline flatten below keeps a stray OSC introducer from hiding
        the rest of the line.

        The pre-check mirrors ``_stream_row``: the status bar is measured
        on every frame, so the sanitizer must not run unconditionally.
        """
        if needs_sanitize(msg):
            msg = sanitize_terminal(msg)
        msg = " ".join(msg.splitlines())
        width = self.console.width or 80
        avail1 = max(1, width - used - 1)
        avail2 = max(1, width - 2)
        line1, rest = self._wrap_line(msg, avail1)
        if not rest:
            return line1
        line2, rest2 = self._wrap_line(rest, avail2)
        if rest2:
            # re-wrap reserving a cell so the ellipsis fits the line
            line2, _ = self._wrap_line(rest, max(1, avail2 - 1))
            return f"{line1}\n{line2}…"
        return f"{line1}\n{line2}"

    @staticmethod
    def _wrap_line(text: str, avail: int) -> tuple[str, str]:
        """Split ``text`` into ``(line, remainder)`` where ``line`` is the
        longest prefix fitting ``avail`` cells.

        Breaks at a space so words stay whole; a single word wider than
        the line (long JSON tokens, URLs) is hard-broken at the cell
        boundary instead of dropped.
        """
        if cell_len(text) <= avail:
            return text, ""
        words = text.split(" ")
        line = ""
        for idx, word in enumerate(words):
            candidate = word if not line else f"{line} {word}"
            if cell_len(candidate) <= avail:
                line = candidate
                continue
            if not line:
                # one word wider than the whole line: cut mid-word
                take = ""
                for ch in word:
                    if cell_len(take) + cell_len(ch) > avail:
                        break
                    take += ch
                rest_word = word[len(take) :]
                tail = words[idx + 1 :]
                remainder = " ".join([rest_word, *tail]) if rest_word else " ".join(tail)
                return take, remainder
            return line, " ".join(words[idx:])
        return line, ""

    def _status_style(self) -> str:
        """Status-bar color by state: errors red, activity cyan, idle dim."""
        with self.lock:
            s = self.status
        if "error" in s or "failed" in s:
            return "bold red"
        if " ⏳" in s or " running" in s or "retrying" in s:
            return "cyan"
        return "dim"
