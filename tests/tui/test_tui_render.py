"""TUI rendering regression tests (panel, status bar, rows)."""

import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from rich.console import Console
from rich.live import Live

from python_agent_harness.core.models import ImagePart, Message, TextPart, ToolCall
from python_agent_harness.session import config
from tests.support import plan_cleanup  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
from tests.support.tui_test_utils import make_tui


class TestTuiRender(unittest.TestCase):
    def test_render_conversation(self):
        tui, buf = make_tui()
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertIn("hello agent", out)
        self.assertIn("file contents", out)
        self.assertIn("Todos", out)

    def test_tool_result_marker_with_elapsed(self):
        """Tool results render as a plain dim text row whose first line
        carries the ✓/✗ marker (and the elapsed time when recorded)."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="run it"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Bash", arguments="{}", elapsed=1.26)],
            ),
            Message(role="tool", content="ok\n", tool_call_id="1", name="Bash"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("✓ bash result (1.3s):", out)  # title with marker + elapsed
        self.assertIn("ok", out)
        # failure results get a red ✗ marker
        buf2 = io.StringIO()
        tui2, _ = make_tui()
        tui2.console = Console(file=buf2, width=100, force_terminal=False)
        tui2.session.last_messages = [
            Message(role="user", content="run it"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Bash", arguments="{}")],
            ),
            Message(role="tool", content="Error: boom", tool_call_id="1", name="Bash"),
        ]
        tui2.console.print(tui2._render_conversation())
        out2 = buf2.getvalue()
        self.assertIn("✗ bash result:", out2)

    def test_tool_result_shows_attached_image_count(self):
        """A tool result whose images were delivered shows a 📎 count; the
        injected media message itself is not rendered as a user row."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="look"),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="1", name="Shot", arguments="{}", image_count=2),
                    ToolCall(id="2", name="Shot", arguments="{}", image_count=1),
                    ToolCall(id="3", name="Shot", arguments="{}"),
                ],
            ),
            Message(
                role="tool", content="[image: image/png, 9 bytes]", tool_call_id="1", name="Shot"
            ),
            Message(
                role="tool", content="[image: image/png, 9 bytes]", tool_call_id="2", name="Shot"
            ),
            Message(role="tool", content="none", tool_call_id="3", name="Shot"),
            Message(role="user", content=[ImagePart(data=b"x")] * 3, injected=True),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("📎 2 images attached", out)
        self.assertIn("📎 1 image attached", out)
        self.assertEqual(out.count("📎"), 2)
        self.assertEqual(out.count("user:"), 1)

    def test_frame_includes_status_bar(self):
        """The full frame (used by Live and idle loop) must show the status bar."""
        tui, buf = make_tui()
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertIn("hello agent", out)
        self.assertIn("[BUILD]", out)
        self.assertIn("Ctx:", out)
        self.assertIn("55%", out)  # context percentage
        self.assertIn("▓", out)  # context mini progress bar
        self.assertIn("░", out)

    def test_status_bar_pinned_on_top(self):
        """The status bar must come BEFORE the conversation panel so a
        tall panel can't push it off the bottom of the terminal."""
        tui, buf = make_tui()
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertLess(out.index("[BUILD]"), out.index("hello agent"))

    def test_status_bar_fits_terminal_width(self):
        """The status bar is at most two lines: a long status wraps
        onto a second line, and anything beyond two lines is
        truncated with an ellipsis."""
        tui, buf = make_tui()
        long_msg = "agent error: " + "y" * 120  # 131 cells: fits a wide terminal
        tui._on_log(long_msg)
        # wide terminal: message shown in full (no fixed 60-char cap)
        tui.console.width = 200
        tui.console.file = io.StringIO()
        tui.console.print(tui._status_bar())
        self.assertIn(long_msg, tui.console.file.getvalue())
        # narrow terminal: wraps to two lines, tail ellipsized
        tui.console.width = 40
        tui.console.file = io.StringIO()
        tui.console.print(tui._status_bar())
        lines = tui.console.file.getvalue().rstrip("\n").split("\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].endswith("…"))

    def test_status_bar_wraps_long_error_two_lines(self):
        """A long API error must be readable: it wraps word-wise onto
        the second status line instead of being cut at one line."""
        tui, buf = make_tui()
        msg = (
            "Error: API error 429: "
            '{"error":{"code":"insufficient_quota","message":"You exceeded '
            'your current quota"}}'
        )
        tui._on_log(msg)
        tui.console.width = 100
        tui.console.file = io.StringIO()
        tui.console.print(tui._status_bar())
        out = tui.console.file.getvalue()
        self.assertIn("insufficient_quota", out)
        self.assertIn("current quota", out)
        self.assertNotIn("…", out)

    def test_status_bar_shows_active_agent(self):
        """The status bar reports which agent profile is in effect, so a
        /agent switch is visible without scrolling back to its message."""
        tui, buf = make_tui()
        tui.console.print(tui._status_bar())
        self.assertIn("@default", buf.getvalue())
        buf.truncate(0)
        ok, _ = tui._controller.switch_agent("reviewer")
        self.assertTrue(ok)
        tui.console.print(tui._status_bar())
        self.assertIn("@reviewer", buf.getvalue())
        buf.truncate(0)
        tui._controller.switch_agent("default")
        tui.console.print(tui._status_bar())
        out = buf.getvalue()
        self.assertIn("@default", out)
        self.assertNotIn("@reviewer", out)

    def test_status_bar_beyond_two_lines_ellipsized(self):
        """Content wider than two lines ends with an ellipsis on line 2."""
        tui, buf = make_tui()
        msg = "Error: " + " ".join(f"word{i}" for i in range(200))
        tui._on_log(msg)
        tui.console.width = 40
        tui.console.file = io.StringIO()
        tui.console.print(tui._status_bar())
        lines = tui.console.file.getvalue().rstrip("\n").split("\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].endswith("…"))
        self.assertFalse(lines[0].endswith("…"))

    def test_status_bar_single_long_word_hard_breaks(self):
        """One unbroken token wider than the line is cut mid-word,
        not dropped, and still fits exactly two lines."""
        tui, buf = make_tui()
        msg = "Error: " + "z" * 300
        tui._on_log(msg)
        tui.console.width = 40
        tui.console.file = io.StringIO()
        tui.console.print(tui._status_bar())
        lines = tui.console.file.getvalue().rstrip("\n").split("\n")
        self.assertEqual(len(lines), 2)
        rendered = "".join(lines).replace(" ", "").replace("…", "")
        self.assertIn("Error:", rendered)
        self.assertIn("zzz", rendered)

    def test_wrap_line_splits_on_space(self):
        """_wrap_line returns the fitting prefix and the remainder."""
        tui, _ = make_tui()
        line, rest = tui._wrap_line("alpha beta gamma", 10)
        self.assertEqual(line, "alpha beta")
        self.assertEqual(rest, "gamma")
        # short text: everything fits, no remainder
        line, rest = tui._wrap_line("short", 10)
        self.assertEqual((line, rest), ("short", ""))

    def test_wrap_line_hard_breaks_oversized_word(self):
        """A single word wider than the line is cut at the boundary."""
        tui, _ = make_tui()
        line, rest = tui._wrap_line("abcdefghij", 5)
        self.assertEqual(line, "abcde")
        self.assertEqual(rest, "fghij")

    def test_status_bar_two_lines_reserved_in_row_budget(self):
        """The visible-row cap reserves two lines for the status bar."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        tui.session.todos = []
        tui.console = SimpleNamespace(height=24, width=100)
        # 24 - 3 (status 2 + prompt 1) = 21
        self.assertEqual(tui._visible_row_cap(), 21)

    def test_role_labels(self):
        """Roles render as user / assistant / tool, not You / Agent."""
        tui, buf = make_tui()
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("user: hello agent", out)
        self.assertIn("assistant: hi", out)
        self.assertIn("read result:", out)
        self.assertIn("file contents", out)
        self.assertNotIn("read result: file contents", out)  # body on its own line
        self.assertNotIn("You:", out)
        self.assertNotIn("Agent:", out)

    def test_message_colors_distinct(self):
        """User and assistant bodies get distinct colors that do NOT
        collide with the tool colors (tool calls are magenta, tool
        results dim): cyan for user, green for assistant."""
        from python_agent_harness.tui import ASSISTANT_STYLE, USER_STYLE

        tui, _ = make_tui()
        rows = tui._build_history_rows()
        styles = [getattr(r, "style", None) for r in rows]
        self.assertIn(USER_STYLE, styles)  # user body
        self.assertIn(ASSISTANT_STYLE, styles)  # assistant body
        self.assertIn("magenta", styles)  # tool call label
        self.assertIn("dim", styles)  # tool result
        self.assertNotEqual(USER_STYLE, ASSISTANT_STYLE)
        # user must not be confused with tool activity (magenta/dim) nor
        # with the panel border (plain blue)
        self.assertNotIn(USER_STYLE, ("magenta", "dim", "blue"))
        self.assertNotIn(ASSISTANT_STYLE, ("magenta", "dim", "blue"))

    def test_stream_row_assistant_color(self):
        """The live stream row uses the assistant color so the in-flight
        response matches the stored assistant rows."""
        from python_agent_harness.tui import ASSISTANT_STYLE

        tui, _ = make_tui()
        tui.stream_text = "streaming answer text"
        row = tui._stream_row()
        self.assertEqual(row.style, ASSISTANT_STYLE)

    def test_dump_rows_keep_message_colors(self):
        """The full scrollback dump shares the role colors (same row
        builder as the live panel)."""
        from python_agent_harness.tui import ASSISTANT_STYLE, USER_STYLE

        tui, _ = make_tui()
        rows = tui._build_history_rows(full=True)
        styles = [getattr(r, "style", None) for r in rows]
        self.assertIn(USER_STYLE, styles)
        self.assertIn(ASSISTANT_STYLE, styles)

    def test_image_indicator_shown_for_multimodal_user_message(self):
        """A user message with an ImagePart must show a [📎 N image(s)]
        indicator — Message.text() skips ImagePart, so without it the
        panel gives no cue an image was attached."""
        tui, _ = make_tui()
        tui.session.last_messages = [
            Message(
                role="user",
                content=[TextPart(text="what is this?"), ImagePart(data=b"\x89PNG")],
            ),
            Message(role="assistant", content="a screenshot"),
        ]
        rows = tui._build_history_rows(full=True)
        user_rows = [r for r in rows if getattr(r, "markup", "").startswith("**user:**")]
        self.assertTrue(any("📎" in r.markup for r in user_rows))
        self.assertTrue(any("1 image" in r.markup for r in user_rows))

    def test_no_image_indicator_for_text_only_message(self):
        tui, _ = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="plain text"),
            Message(role="assistant", content="hi"),
        ]
        rows = tui._build_history_rows(full=True)
        user_rows = [r for r in rows if getattr(r, "markup", "").startswith("**user:**")]
        self.assertFalse(any("📎" in r.markup for r in user_rows))

    def test_injected_user_prompts_hidden(self):
        """Auto-injected user prompts (plan / plan-mode / build-switch
        reminders, plan-exit notices) are harness bookkeeping — the TUI
        shows only what the user actually typed.  Messages flagged
        ``injected`` never render as user rows; real user input stays."""
        from python_agent_harness.session import config

        tui, buf = make_tui()
        plan_file = "/tmp/python-agent-plans-proj-ab12cd/PLAN.md"
        tui.session.last_messages = [
            Message(role="user", content="real typed request"),
            Message(role="user", content="plan.md contents", injected=True),
            Message(role="user", content="plan-mode.md contents", injected=True),
            Message(
                role="user",
                content=config.PLAN_EXIT_APPROVED_MESSAGE % plan_file,
                injected=True,
            ),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("real typed request", out)
        self.assertNotIn("plan.md contents", out)
        self.assertNotIn("plan-mode.md contents", out)
        self.assertNotIn("plan at ", out)
        self.assertNotIn(plan_file, out)
        # the stored messages are untouched
        self.assertEqual(len(tui.session.last_messages), 4)

    def test_restored_injected_prompts_hidden(self):
        """Sessions restored from disk lose the ``injected`` flag (plain
        markdown round-trip) — the content checks must still keep
        harness prompts out of the panel: nudge, the
        <system-reminder>-wrapped plan/build-switch prompts, and the
        plan-exit approval notice."""
        from python_agent_harness.session import config

        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="typed during the restored session"),
            Message(role="user", content=config.NUDGE_MESSAGE),
            Message(
                role="user",
                content=("<system-reminder>\n# Plan Mode - System Reminder\n\nplan.md body"),
            ),
            Message(
                role="user",
                content=(
                    "<system-reminder>\nYour operational mode has changed "
                    "from plan to build.\nYou are no longer in read-only mode."
                ),
            ),
            Message(
                role="user",
                content=config.PLAN_EXIT_APPROVED_MESSAGE % "/old/plan/PLAN.md",
            ),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("typed during the restored session", out)
        self.assertNotIn("Plan Mode - System Reminder", out)
        self.assertNotIn("no longer in read-only mode", out)
        self.assertNotIn(config.NUDGE_MESSAGE, out)
        self.assertNotIn("The plan at ", out)

    def test_nudge_and_final_check_hidden(self):
        """Harness bookkeeping is hidden from the panel: the injected
        completion-nudge user prompt and the assistant's [FINAL CHECK]
        block never show up — even when the check block is the reply's
        ONLY content (a reply carrying real content keeps its content).
        The stored messages are untouched — the agent loop keeps
        working exactly as before."""
        from python_agent_harness.session import config

        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="build the thing"),
            Message(
                role="assistant",
                content="Done. All tests pass.\n\n[FINAL CHECK]\n"
                "- Goal: build the thing\n- Status: SUCCESS\n"
                "- Evidence: tests pass",
            ),
            Message(role="user", content=config.NUDGE_MESSAGE),
            Message(
                role="assistant",
                content="[FINAL CHECK]\n- Goal: build the thing\n"
                "- Status: SUCCESS\n- Evidence: tests pass",
            ),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("build the thing", out)
        self.assertIn("Done. All tests pass.", out)
        # the [FINAL CHECK] block is hidden even when it is the whole
        # reply — check-only messages never render
        self.assertNotIn("FINAL CHECK", out)
        self.assertNotIn("Status: SUCCESS", out)
        self.assertNotIn(config.NUDGE_MESSAGE, out)
        # the agent loop's history is untouched
        self.assertEqual(
            tui.session.last_messages[1].text(),
            "Done. All tests pass.\n\n[FINAL CHECK]\n"
            "- Goal: build the thing\n- Status: SUCCESS\n"
            "- Evidence: tests pass",
        )
        self.assertEqual(
            tui.session.last_messages[-1].text(),
            "[FINAL CHECK]\n- Goal: build the thing\n- Status: SUCCESS\n- Evidence: tests pass",
        )

    def test_final_check_markdown_variants_hidden(self):
        """Markdown-decorated check blocks are hidden too.

        Models reformat the block: bold header, heading header, labels
        with the colon outside the emphasis ("**Goal**:"), and a reply
        that starts with blank lines (what's left after the leading
        reasoning is stripped).  None of these carry a literal
        "[FINAL CHECK] ... Goal:" sequence, and all of them leaked into
        the panel before the pattern was made decoration-tolerant.
        """
        from python_agent_harness.tui import _strip_final_check

        variants = [
            "\n\n**[FINAL CHECK]**\n\n- **Goal**: g\n- **Status**: SUCCESS\n- **Evidence**: e",
            "[FINAL CHECK]\n- **Goal:** g\n- **Status:** SUCCESS\n- **Evidence:** e",
            "## Final Check\n\n- Goal: g\n- Status: SUCCESS\n- Evidence: e\n",
            "answer.\n\n[Final check]\n* `Goal`: g\n* `Status`: SUCCESS\n* `Evidence`: e",
        ]
        for text in variants:
            with self.subTest(text=text):
                self.assertNotIn("Goal", _strip_final_check(text))
                # no dangling markdown decoration left behind
                self.assertNotIn("*", _strip_final_check(text))
        # a reply's real content survives the strip
        self.assertEqual(_strip_final_check(variants[-1]), "answer.")

    def test_final_check_prose_mention_kept(self):
        """ "...the final check..." in prose is not a header: only a
        bracketed or line-starting header truncates a reply, so talking
        about the check block doesn't delete the answer."""
        from python_agent_harness.tui import _strip_final_check

        text = (
            "I ran the final check pass. The Goal: field, the Status: "
            "field and the Evidence: field are all filled in."
        )
        self.assertEqual(_strip_final_check(text), text)

    def test_final_check_without_header_kept(self):
        """A reply WITHOUT the [FINAL CHECK] header (just checklist
        bullets) is NOT hidden — only the header pattern filters."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="build the thing"),
            Message(
                role="assistant",
                content="Done.\n\n- Goal: build the thing\n"
                "- Status: SUCCESS\n- Evidence: tests pass",
            ),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("Done.", out)
        self.assertIn("Goal:", out)
        self.assertIn("Status: SUCCESS", out)
        self.assertIn("Evidence:", out)

    def test_stream_pure_final_check_hidden(self):
        """A stream that is only the [FINAL CHECK] block never renders
        — the row goes blank on the final reply instead of flashing
        bookkeeping."""
        tui, _ = make_tui()
        tui.stream_text = "[FINAL CHECK]\n- Goal: x\n- Status: SUCCESS\n- Evidence: y"
        row = tui._stream_row()
        self.assertIsNone(row)

    def test_stream_final_check_longer_than_window_hidden(self):
        """A [FINAL CHECK] block whose header sits further back than the
        sanitize window must still be stripped: the strip runs on the
        full buffer, only the sanitize is windowed.  Windowing first
        leaked the block's content (the header fell outside the window)."""
        tui, _ = make_tui()
        block = (
            "[FINAL CHECK]\n"
            + ("- Goal: " + "x" * 100 + "\n") * 200
            + "- Status: SUCCESS\n- Evidence: y"
        )
        tui.stream_text = "answer text\n\n" + block
        row = tui._stream_row()
        self.assertIsNotNone(row)
        self.assertIn("answer text", row.plain)
        self.assertNotIn("FINAL CHECK", row.plain)
        self.assertNotIn("Status: SUCCESS", row.plain)
        self.assertNotIn("Evidence:", row.plain)

    def test_stream_final_check_with_escape_in_header_hidden(self):
        """A control sequence inside the [FINAL CHECK] header must not
        defeat the strip: sanitize runs BEFORE the strip, so the header
        matches.  Stripping first leaked the block (the escape broke the
        header regex)."""
        tui, _ = make_tui()
        tui.stream_text = (
            "answer text\n\n[FINAL\x1b[0m CHECK]\n- Goal: x\n- Status: SUCCESS\n- Evidence: y"
        )
        row = tui._stream_row()
        self.assertIsNotNone(row)
        self.assertIn("answer text", row.plain)
        self.assertNotIn("FINAL CHECK", row.plain)
        self.assertNotIn("Status: SUCCESS", row.plain)
        self.assertNotIn("Evidence:", row.plain)

    def test_needs_sanitize_precheck_agrees_with_sanitizer(self):
        """_stream_row skips the full sanitize pass when needs_sanitize
        says the text is clean.  If the two ever disagree in the unsafe
        direction (False, yet the sanitizer would change the text), a
        control sequence or lone surrogate reaches the terminal — the
        bug class that killed the TUI (see the surrogate test below)."""
        from python_agent_harness.tui.render import needs_sanitize, sanitize_terminal

        for cp in list(range(0x00, 0x300)) + [0x7F, 0x9B, 0x200B, 0x2FFF, 0x1F389, 0x20000]:
            ch = chr(cp)
            with self.subTest(cp=f"U+{cp:04X}"):
                self.assertEqual(
                    needs_sanitize(ch),
                    sanitize_terminal(ch) != ch,
                    f"pre-check disagrees with the sanitizer for U+{cp:04X}",
                )

    def test_needs_sanitize_handles_escape_sequences_and_surrogates(self):
        """Whole sequences (not just single chars) and lone surrogates are
        flagged; plain prose, tabs and newlines are not."""
        from python_agent_harness.tui.render import needs_sanitize

        for text in (
            "\x1b[0m",
            "\x1b]0;title\x07",
            "\x1b]52;c;ZGF0YQ==\x1b\\",
            "\x9b0m",
            "cr\rhere",
            "caf\udce9",
        ):
            with self.subTest(text=repr(text)):
                self.assertTrue(needs_sanitize(text))
        for text in ("plain answer", "tab\there", "line\nbreak", "日本語 🎉", ""):
            with self.subTest(text=repr(text)):
                self.assertFalse(needs_sanitize(text))

    def test_stream_row_skips_sanitize_only_for_clean_text(self):
        """The pre-check must actually gate the pass: clean text never runs
        the sanitizer, dirty text always does."""
        from unittest import mock

        from python_agent_harness.tui.render import sanitize_terminal

        tui, _ = make_tui()
        tui.stream_text = "clean answer text"
        with mock.patch(
            "python_agent_harness.tui.render.sanitize_terminal", wraps=sanitize_terminal
        ) as san:
            row = tui._stream_row()
        self.assertEqual(san.call_count, 0)
        self.assertIn("clean answer text", row.plain)

        tui.stream_text = "dirty\x1b[31manswer"
        with mock.patch(
            "python_agent_harness.tui.render.sanitize_terminal", wraps=sanitize_terminal
        ) as san:
            row = tui._stream_row()
        self.assertEqual(san.call_count, 1)
        self.assertNotIn("\x1b[31m", row.plain)
        self.assertIn("dirtyanswer", row.plain)

    def test_reasoning_streams_dim_until_answer(self):
        """Live reasoning renders dim on its own; once answer text
        arrives it collapses to the marker above the answer."""
        tui, _ = make_tui()
        tui.reasoning_text = "thinking hard..."
        row = tui._stream_row()
        self.assertIn("reasoning: thinking hard...", row.plain)
        self.assertNotIn("assistant:", row.plain)
        self.assertEqual(row.style, "dim")
        tui.stream_text = "answer here"
        row = tui._stream_row()
        self.assertIn("reasoning ...", row.plain)
        self.assertIn("assistant: answer here", row.plain)
        self.assertNotIn("thinking hard", row.plain)
        self.assertLess(row.plain.index("reasoning ..."), row.plain.index("assistant:"))

    def test_reasoning_marker_in_history(self):
        """History shows the answer plus a dim marker; content is never
        edited by the reasoning (stored message untouched)."""
        tui, buf = make_tui()
        reasoning = "Let me think: Rayleigh scattering dominates..."
        tui.session.last_messages = [
            Message(role="user", content="why is the sky blue?"),
            Message(
                role="assistant",
                content="The sky is blue due to Rayleigh scattering.",
                reasoning=reasoning,
            ),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("reasoning ...", out)
        self.assertIn("Rayleigh scattering.", out)
        self.assertNotIn("Let me think", out)
        self.assertEqual(tui.session.last_messages[1].reasoning, reasoning)

    def test_reasoning_marker_shows_without_answer(self):
        """A reasoning-only assistant message still shows the marker."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(role="assistant", content="", reasoning="pensive thoughts here"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("reasoning ...", out)
        self.assertNotIn("pensive thoughts", out)

    def test_reasoning_marker_before_tool_call_label(self):
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="read the file"),
            Message(
                role="assistant",
                content="",
                reasoning="let me check the path first",
                tool_calls=[ToolCall(id="1", name="Read", arguments="{}")],
            ),
            Message(role="tool", content="file contents", tool_call_id="1", name="Read"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("tool: Read", out)
        self.assertLess(out.index("reasoning ..."), out.index("tool: Read"))
        self.assertNotIn("let me check", out)

    def test_restored_message_shows_no_marker(self):
        """Restored sessions carry no reasoning field: no marker."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(role="assistant", content="the answer"),
        ]
        tui.console.print(tui._render_conversation())
        self.assertNotIn("reasoning ...", buf.getvalue())

    def test_non_string_reasoning_does_not_crash(self):
        """A malformed (non-string) reasoning value must not raise."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(role="assistant", content="full text here", reasoning=["not", "a", "string"]),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("full text here", out)
        self.assertNotIn("reasoning ...", out)

    def test_long_conversation_bounded(self):
        """A long conversation is capped so rendering stays fast."""
        tui, buf = make_tui()
        msgs = []
        for i in range(120):
            msgs.append(Message(role="user", content=f"message number {i}"))
        tui.session.last_messages = msgs
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        # oldest rows are dropped (only the last ~60 rows are rendered)
        self.assertNotIn("message number 0", out)
        self.assertIn("message number 119", out)

    def test_height_budget_keeps_newest(self):
        """On a 24-line terminal only ~18 rows are kept — the NEWEST ones."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        tui.session.last_messages = [Message(role="user", content=f"m{i}") for i in range(100)]
        tui.console = SimpleNamespace(height=24, width=100)  # cap_rows = 18
        panel = tui._render_conversation()
        out_console, buf = make_tui()
        out_console.console.print(panel)
        out = buf.getvalue()
        self.assertIn("m99", out)  # newest row visible
        self.assertNotIn("m0", out)  # oldest dropped
        self.assertNotIn("m50", out)  # middle rows dropped too

    def test_stream_tail_visible_when_huge(self):
        """A huge stream must keep its TAIL (the progress) on screen."""
        tui, buf = make_tui()
        tui.agent_running = True
        tui.stream_text = "".join(f"line {i}\n" for i in range(2000))
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("line 1999", out)  # newest progress visible
        self.assertNotIn("line 0\n", out)  # head dropped
        self.assertLess(len(out), 20_000)

    def test_delta_wakes_render_event(self):
        """Each stream delta must set the data event so the render loop
        wakes immediately (text pushes the scroll, no tick delay)."""
        tui, _ = make_tui()
        self.assertFalse(tui._data_event.is_set())
        tui._on_delta("chunk one ")
        self.assertTrue(tui._data_event.is_set())
        tui._data_event.clear()
        tui._on_delta("chunk two")
        self.assertTrue(tui._data_event.is_set())
        self.assertEqual(tui.stream_text, "chunk one chunk two")

    def test_reasoning_delta_uses_own_buffer(self):
        """on_reasoning_delta fills reasoning_text (not stream_text),
        wakes the render loop, and is cleared at the same boundaries."""
        tui, _ = make_tui()
        tui.on_reasoning_delta("thinking hard...")
        self.assertTrue(tui._data_event.is_set())
        tui.on_delta("answer here")
        self.assertEqual(tui.reasoning_text, "thinking hard...")
        self.assertEqual(tui.stream_text, "answer here")
        for kind in ("tool_start", "retry", "run_finished"):
            tui.reasoning_text = "x"
            tui.on_notify(kind, [])
            self.assertEqual(tui.reasoning_text, "", kind)

    def test_reasoning_live_row_sanitized_and_bounded(self):
        """Reasoning is model text written to the terminal: control
        sequences are neutralized, and its buffer is bounded."""
        tui, _ = make_tui()
        tui.on_reasoning_delta("x" * 100_050)
        self.assertEqual(len(tui.reasoning_text), 100_000)
        tui.reasoning_text = "think \x1b]0;pwned\x07 hard"
        row = tui._stream_row()
        self.assertNotIn("\x1b", row.plain)
        self.assertIn("hard", row.plain)

    def test_delta_buffer_bounded(self):
        """The stream buffer is bounded so per-frame slicing stays fast
        even for very long generations."""
        tui, _ = make_tui()
        for _ in range(5000):
            tui._on_delta("x" * 100)  # 500KB total
        self.assertLessEqual(len(tui.stream_text), 100_000)
        self.assertEqual(tui.stream_text, "x" * 100_000)  # tail kept

    def test_history_rows_cached_between_stream_updates(self):
        """History rows must be cached while streaming: only the stream
        row changes per frame, so rendering keeps up with fast text."""
        tui, _ = make_tui()
        rows_a = tui._history_rows()
        tui.stream_text = "streaming data"  # no history change
        rows_b = tui._history_rows()
        self.assertEqual(len(rows_a), len(rows_b))
        self.assertTrue(all(x is y for x, y in zip(rows_a, rows_b, strict=True)))
        tui._history_dirty = True
        rows_c = tui._history_rows()
        self.assertFalse(all(x is y for x, y in zip(rows_c, rows_b, strict=True)))

    def test_render_fast_with_cached_history(self):
        """Rendering with cached history + growing stream must stay fast."""
        import time

        tui, _ = make_tui()
        tui._history_rows()  # warm the cache
        tui.stream_text = "x" * 2000
        t0 = time.perf_counter()
        for _ in range(50):
            tui._render_frame()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0, f"50 frames took {elapsed:.2f}s")

    def test_frame_spinner_while_running(self):
        tui, buf = make_tui()
        tui.agent_running = True
        tui.status = " running tools"
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertIn("[BUILD]", out)
        self.assertIn("running tools", out)
        self.assertTrue(any(ch in out for ch in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"))

    def test_live_render_no_crash(self):
        """Regression: Live(console) used to crash with NotRenderableError.

        The renderable must be the first positional argument; the console
        must be passed by keyword.
        """
        tui, _ = make_tui()
        with Live(
            tui._render_conversation(),
            console=tui.console,
            refresh_per_second=10,
            screen=False,
        ):
            pass

    def test_diff_rendered_for_edit_tool_call(self):
        """A ToolCall.diff on an Edit/Write call is rendered in the panel."""
        tui, buf = make_tui()
        diff_text = "--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,2 @@\n line1\n-old line\n+new line\n"
        tui.session.last_messages = [
            Message(role="user", content="edit the file"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="e1", name="Edit", arguments="{}", diff=diff_text)],
            ),
            Message(
                role="tool",
                content="Successfully replaced text in f.py",
                tool_call_id="e1",
                name="Edit",
            ),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("old line", out)
        self.assertIn("new line", out)
        self.assertIn("@@", out)

    def test_no_diff_panel_when_diff_absent(self):
        """Tool calls without a diff (e.g. Read) render no diff block."""
        tui, buf = make_tui()
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertNotIn("@@", out)
        self.assertNotIn("no changes", out)

    def test_tool_result_line_limited(self):
        """A tool result with many lines shows only the first few lines,
        with an explicit 'N more lines' marker — not the whole output."""
        tui, buf = make_tui()
        big = "".join(f"output line {i}\n" for i in range(200))
        tui.session.last_messages = [
            Message(role="user", content="read it"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Read", arguments="{}")],
            ),
            Message(role="tool", content=big, tool_call_id="1", name="Read"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("output line 0", out)  # head shown
        self.assertIn("output line 4", out)  # within the 5-line cap
        self.assertNotIn("output line 5\n", out)
        self.assertNotIn("output line 199", out)
        self.assertIn("more lines", out)  # truncation marker

    def test_tool_result_short_untouched(self):
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="run it"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Bash", arguments="{}")],
            ),
            Message(role="tool", content="ok\n", tool_call_id="1", name="Bash"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("ok", out)
        self.assertNotIn("more lines", out)

    def test_tool_result_long_single_line_capped(self):
        """Even without newlines, a huge tool result is char-capped."""
        tui, buf = make_tui()
        huge = "x" * 50_000
        tui.session.last_messages = [
            Message(role="user", content="run it"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Bash", arguments="{}")],
            ),
            Message(role="tool", content=huge, tool_call_id="1", name="Bash"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertLess(len(out), 5000)
        self.assertIn("…", out)

    def test_tool_call_bad_json_arguments(self):
        """Unparseable tool-call JSON renders as a bare tool label."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Read", arguments="{oops")],
            ),
            Message(role="tool", content="x", tool_call_id="1", name="Read"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("tool: Read", out)

    def test_tool_call_non_dict_arguments(self):
        """A JSON array of arguments renders as a bare tool label."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Bash", arguments='["ls", "-la"]')],
            ),
            Message(role="tool", content="x", tool_call_id="1", name="Bash"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("tool: Bash", out)
        self.assertNotIn("ls", out)

    def test_tool_call_args_shown(self):
        """Short arguments render inside the tool label."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Read", arguments='{"file_path": "a.py"}')],
            ),
            Message(role="tool", content="x", tool_call_id="1", name="Read"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("tool: Read(file_path='a.py')", out)

    def test_tool_call_long_args_truncated_not_dropped(self):
        """A long argument value (e.g. a long Bash command) is truncated
        with an ellipsis, not dropped from the label."""
        tui, buf = make_tui()
        cmd = "echo " + "y" * 300
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Bash", arguments=f'{{"command": "{cmd}"}}')],
            ),
            Message(role="tool", content="ok", tool_call_id="1", name="Bash"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("tool: Bash(command=", out)
        self.assertIn("…", out)  # truncation marker present
        self.assertNotIn(cmd, out)  # full value not rendered
        self.assertIn("y" * 50, out)  # head of the value shown

    def test_tool_call_content_arg_hidden(self):
        """The 'content' argument stays hidden (huge payloads, noise)."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="Write",
                        arguments='{"file_path": "a.py", "content": "huge body"}',
                    )
                ],
            ),
            Message(role="tool", content="ok", tool_call_id="1", name="Write"),
        ]
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("tool: Write(file_path='a.py')", out)
        self.assertNotIn("huge body", out)

    # ------------------------------------------------------------------
    # row budget: visible-row cap and line estimates
    # ------------------------------------------------------------------
    def test_visible_row_cap_defaults_without_height(self):
        """Without a terminal height the cap falls back to 60 rows."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        tui.console = SimpleNamespace(height=0, width=80)
        self.assertEqual(tui._visible_row_cap(), 60)

    def test_est_lines_for_panels(self):
        """Panel rows estimate 3 lines plus their inner renderables."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.text import Text

        from python_agent_harness.tui import Tui

        self.assertEqual(Tui._est_lines(Panel("short"), 80), 4)
        self.assertEqual(Tui._est_lines(Panel(Group(Text("a"), Text("b"))), 80), 5)

    def test_est_lines_counts_newlines_and_groups(self):
        """Multi-line Text and Group rows must never be billed as 1 line.

        Regression: the old estimate divided the TOTAL length by the width
        (so 20 short lines counted as ~1) and returned a flat 1 for any
        Group -- a rendered diff is one Text per diff line, so a 300-line
        Edit diff was billed as a single row.  Under-estimating a tall row
        lets it through the budget, the frame overflows, and rich's Live
        crops it from the bottom: exactly the newest rows the budget
        exists to keep on screen disappear.
        """
        from rich.text import Text

        from python_agent_harness.io.diffrender import render_diff
        from python_agent_harness.tui import Tui

        self.assertEqual(Tui._est_lines(Text("a\nb\nc"), 80), 3)
        diff = "".join(f"+line {i}\n" for i in range(300))
        self.assertEqual(Tui._est_lines(render_diff(diff), 100), 300)

    def test_budget_drops_tall_diff_and_keeps_newest_rows(self):
        """The newest row survives even when a huge diff row is present."""
        from rich.text import Text

        from python_agent_harness.core.models import Message, ToolCall

        tui, _ = make_tui()
        diff = "".join(f"+line {i}\n" for i in range(300))
        tui._controller.last_messages = [
            Message(role="user", content="edit"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Edit", arguments="{}", diff=diff)],
            ),
            Message(role="tool", content="done", tool_call_id="1", name="Edit"),
        ]
        tui._history_dirty = True
        rows = tui._history_rows()
        stream = Text("assistant: streaming now")
        kept = tui._apply_budget(rows + [stream])
        self.assertIs(kept[-1], stream)  # newest row kept
        # the 300-line diff row cannot fit the budget and is dropped
        self.assertLess(len(kept), len(rows) + 1)
        self.assertNotIn(rows[-1], kept)

    # ------------------------------------------------------------------
    # Todos panel
    # ------------------------------------------------------------------
    def test_todos_panel_visible_after_midrun_update(self):
        """TodoWrite mid-run: session.todos is set while the history cache
        is already built; the pinned Todos panel must still appear
        without waiting for the run to finish."""
        tui, buf = make_tui()
        tui.session.todos = []  # no todos at run start
        tui._history_rows()  # build cache without todos
        self.assertIsNone(tui._todos_panel())
        # TodoWrite runs mid-run:
        tui.session.update_todos(
            [
                {"content": "task one", "status": "in_progress"},
                {"content": "task two", "status": "pending"},
            ]
        )
        self.assertEqual(tui.session.todos[0]["content"], "task one")
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertIn("Todos", out)
        self.assertIn("task one", out)
        self.assertIn("task two", out)

    def test_todos_pinned_above_conversation(self):
        """The Todos panel is pinned below the status bar and ABOVE the
        conversation, so a long conversation can't push it away."""
        tui, buf = make_tui()
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertLess(out.index("[BUILD]"), out.index("Todos"))
        self.assertLess(out.index("Todos"), out.index("hello agent"))
        # even with a huge conversation, the Todos panel stays pinned
        tui.session.last_messages = [Message(role="user", content=f"m{i}") for i in range(200)]
        tui._history_dirty = True
        buf2 = io.StringIO()
        out_c2 = Console(file=buf2, width=100, force_terminal=False)
        out_c2.print(tui._render_frame())
        out2 = buf2.getvalue()
        self.assertLess(out2.index("Todos"), out2.index("m199"))
        self.assertNotIn("m0", out2)

    def test_todos_panel_hidden_when_empty(self):
        tui, buf = make_tui()
        tui.session.todos = []
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertNotIn("Todos", out)

    def test_todos_panel_survives_malformed_items(self):
        """Regression: todos are model-controlled; a non-dict item or a
        non-str content/status (which bypasses the session normalizer
        via direct assignment) must not crash the main render thread."""
        tui, buf = make_tui()
        tui.session.todos = ["junk", 42, {"content": "real", "status": "pending"}]  # type: ignore[list-item]
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertIn("Todos", out)
        self.assertIn("real", out)
        self.assertIn("'junk'", out)
        tui.session.todos = [{"content": "a", "status": ["weird", "list"]}]  # type: ignore[dict-item]
        tui.console.print(tui._render_frame())
        self.assertIn("a", buf.getvalue())

    # ------------------------------------------------------------------
    # status bar markers / compacted summary rendering
    # ------------------------------------------------------------------
    def test_status_bar_shows_save_error_marker(self):
        tui, buf = make_tui()
        tui.session._save_error = "disk full"
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertIn("[!save]", out)
        buf.seek(0)
        buf.truncate()
        tui.session._save_error = None
        tui.console.print(tui._render_frame())
        self.assertNotIn("[!save]", buf.getvalue())

    def test_compacted_summary_renders_as_user_message(self):
        """The compacted summary lives in the user turn: the frame must
        render as the dim 📦 row even with role=user (live sessions),
        not as a normal user body."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(
                role="user",
                content="**[Compacted Summary]**\n\nfixed the bug\n\n---\n\n"
                "**[Context compacted]**\n\n---\n\n",
            ),
        ]
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertIn("📦", out)
        self.assertIn("fixed the bug", out)
        self.assertNotIn("**user:**", out)

    def test_resume_message_not_rendered_as_user_input(self):
        """The post-compaction resume message is harness-injected: it
        must not show up as something the user typed (live sessions flag
        it, restored sessions fall back to the content check)."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content=config.RESUME_MESSAGE, injected=True),
            Message(role="user", content=config.RESUME_MESSAGE),
        ]
        tui.console.print(tui._render_frame())
        out = buf.getvalue()
        self.assertNotIn("**user:**", out)
        self.assertNotIn("Do not repeat completed steps", out)

    def test_lone_surrogates_never_reach_the_terminal(self):
        """A restored session can carry lone surrogates (the tools read
        non-UTF-8 files with surrogateescape).  Rich hands them to the
        terminal verbatim, where the UTF-8 encoder raised
        UnicodeEncodeError — killing the TUI while rendering."""
        tui, buf = make_tui()
        tui._controller.last_messages = [Message(role="user", content="caf\udce9 byte")]
        tui.console.print(tui._render_frame())
        self.assertNotIn("\udce9", buf.getvalue())
        self.assertIn("caf\ufffd byte", buf.getvalue())

        # the same text through a real strict-UTF-8 stream must not raise
        import tempfile

        path = tempfile.mktemp()
        with open(path, "w", encoding="utf-8", errors="strict", newline="") as fh:
            Console(file=fh, width=80).print(tui._render_frame())
        import os

        os.unlink(path)


if __name__ == "__main__":
    unittest.main()
