"""Tool execution for the agent FSM: run/deliver tool calls, salvage history.

Extracted from agent.py (no logic changes): the FSM driver delegates
tool plumbing to ``ToolRunner``, which reads/writes the loop's shared
state (``messages`` / ``pending`` / ``info``) through the loop
reference.  Tool calls are always executed and delivered via the
loop's ``_execute_tool_call`` / ``_deliver_tool_result`` methods so
subclass or test overrides of those methods keep working.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from ..io.paths import is_windows, repair_path_escapes
from ..session import config
from ..tools.base import PendingToolResult, ToolResult
from .models import ImagePart, Message, TextPart, ToolCall, is_injected_media_message

if TYPE_CHECKING:
    from .agent import AgentLoop

NIL_RESULT_PLACEHOLDER = (
    "Error: tool produced no result (it may have been interrupted or failed to return)."
)

# A lone backslash in JSON (from an unescaped Windows path like "C:\Users").
# "\u" is only valid with 4 hex digits, so "C:\users" is a lone backslash too.
_LONE_BACKSLASH_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})')

# Path-valued args that may need escape repair (content keys excluded).
_PATH_ARGS = frozenset({"path", "file_path", "filename", "dir_path", "cwd"})


def _loads_lenient(raw: str) -> Any:
    """``json.loads``, retrying with lone backslashes escaped (Windows only)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        if "escape" not in e.msg or not is_windows():
            raise
        return json.loads(_LONE_BACKSLASH_RE.sub(lambda _: "\\\\", raw))


def _normalize_args(args: dict) -> dict:
    """Restore backslashes eaten by JSON escaping in path args.  No-op off Windows."""
    if not is_windows():
        return args
    args = dict(args)
    for key in _PATH_ARGS & args.keys():
        value = args[key]
        if isinstance(value, str):
            args[key] = repair_path_escapes(value)
    return args


# Upper bound on threads spawned for a parallel readonly round: the
# round size is driven by model output (one response can emit dozens of
# Read/Grep calls), so cap peak concurrency to avoid a thread explosion.
MAX_PARALLEL_READONLY = 8


def sanitize_tool_result(result: object) -> str:
    """Sanitize a tool result for the model.

    A str (incl. empty) is kept as-is; None becomes an error placeholder
    (backends reject JSON null content); a ToolResult keeps its parts
    and sanitizes its text; anything else is stringified.
    """
    if result is None:
        return NIL_RESULT_PLACEHOLDER
    if isinstance(result, ToolResult):
        # ToolResult subclasses str: sanitize the text, keep the parts
        return ToolResult(sanitize_tool_result(str(result)), result.parts)
    if isinstance(result, str):
        return result
    return str(result)


def image_part_bytes(part: object) -> int:
    """Decoded size of an ImagePart's inline data (0 for other parts or remote URLs)."""
    if not isinstance(part, ImagePart):
        return 0
    if part.data is not None:
        return len(part.data)
    if part.url and part.url.startswith("data:"):
        return (len(part.url) - part.url.find(",") - 1) * 3 // 4
    return 0


def _message_images(m: Message) -> list[ImagePart]:
    return [p for p in m.content if isinstance(p, ImagePart)] if isinstance(m.content, list) else []


def _n_images(n: int) -> str:
    return f"{n} image" if n == 1 else f"{n} images"


# One per attached image, in part order; keep in sync with tools/mcp.py and
# tools/read.py.  Exact, so look-alike tool text is never rewritten.
_IMAGE_PLACEHOLDER_RE = re.compile(
    r"\[image: ("
    r"image/[\w.+-]+, \d+ bytes"
    r"|[^\n]*? \(image/[\w.+-]+, \d+ (?:KB|bytes)\)"
    r")\]"
)


def _relabel_placeholders(text: str, label: str, sent: list[bool] | None = None) -> str:
    """Rewrite TEXT's image placeholders as ``[LABEL BODY]``.

    With SENT (per image, in order) only unsent ones are rewritten, and
    TEXT is kept unless placeholders and images line up one-to-one.
    """
    matches = list(_IMAGE_PLACEHOLDER_RE.finditer(text))
    if sent is None:
        sent = [False] * len(matches)
    elif len(sent) != len(matches):
        return text
    out: list[str] = []
    pos = 0
    for mo, was_sent in zip(matches, sent, strict=True):
        if not was_sent:
            out += [text[pos : mo.start()], f"[{label} {mo.group(1)}]"]
            pos = mo.end()
    out.append(text[pos:])
    return "".join(out)


def _mark_evicted_round(msgs: list[Message], media_idx: int) -> None:
    """Relabel the placeholders of the round directly before MEDIA_IDX.

    Replaces rather than mutates: the objects are shared with
    ``session.last_messages``, which a cancelled or stale run must not touch.
    """
    j = media_idx - 1
    while j >= 0 and msgs[j].role == "tool":
        j -= 1
    if j < 0 or msgs[j].role != "assistant" or not msgs[j].tool_calls:
        return
    assistant = msgs[j]
    calls = {tc.id: tc for tc in assistant.tool_calls or []}
    replaced: dict[str, ToolCall] = {}
    for k in range(j + 1, media_idx):
        m = msgs[k]
        tc = calls.get(m.tool_call_id or "")
        if tc is None or not tc.image_count or not isinstance(m.content, str):
            continue
        content = _relabel_placeholders(m.content, "image evicted from context:")
        msgs[k] = dataclasses.replace(m, content=content)
        replaced[tc.id] = dataclasses.replace(tc, result=content, image_count=0)
    if replaced:
        new_calls = [replaced.get(tc.id, tc) for tc in assistant.tool_calls or []]
        msgs[j] = dataclasses.replace(assistant, tool_calls=new_calls)


class ToolRunner:
    """Runs and delivers tool calls for one agent loop."""

    def __init__(self, loop: AgentLoop) -> None:
        self.loop = loop
        # media parts of the round being delivered, flushed as one
        # injected user message after the round's last tool message
        self._round_media: list = []

    def execute_tool_call(self, call: ToolCall) -> str | PendingToolResult:
        loop = self.loop
        if not loop.top_level and call.name in config.SUBAGENT_EXCLUDED_TOOLS:
            # defense in depth: a hallucinated call must never reach the
            # registry — the spec was filtered, so refuse it here too
            return f"Error: {call.name} is not available to sub-agents — it is a parent-only tool"
        args = call.arguments
        if isinstance(args, str):
            try:
                args = _loads_lenient(args)
            except json.JSONDecodeError as e:
                # Do NOT fall back to {}: the required-argument check
                # below would then report "missing required argument(s)"
                # for arguments the model DID send -- typically a large
                # Write/Edit cut off by max_tokens -- and the model tends
                # to retry the identical oversized call.
                return (
                    f"Error: {call.name} arguments are not valid JSON ({e.msg} at char "
                    f"{e.pos} of {len(args)}). If the arguments are large (e.g. a whole "
                    "file), the response was probably truncated by the output token "
                    "limit: split the change into smaller calls."
                )
        args = {} if not isinstance(args, dict) else _normalize_args(args)
        tool = loop.session.registry.get(call.name)
        if tool is not None:
            required = tool.parameters.get("required", [])
            missing = [k for k in required if k not in args]
            if missing:
                return f"Error: {call.name} is missing required argument(s): {', '.join(missing)}"
        hooks = getattr(loop.session, "hooks", None)  # test doubles may lack it
        if hooks is not None:
            blocked = hooks.before_tool(call.name, args, call.id, not loop.top_level)
            if isinstance(blocked, str):  # not just "not None": hooks may be replaced
                return blocked
        return loop.session.execute_tool(call.name, args, call_id=call.id)

    def deliver_tool_result(self, p: ToolCall, result: str) -> None:
        """Append one tool result message for call P (parent thread only).

        Media parts are collected for ``flush_round_media`` (backends
        only accept string tool content, and nothing may sit between
        the tool messages of one round).
        """
        loop = self.loop
        parts: list = []
        if isinstance(result, ToolResult):
            parts = result.parts
            result = result.text
        # tool.after: the result is final here for sync AND async tools,
        # and delivery is sequential in call order on the loop's thread.
        # HookRunner never raises (its own boundary): no handling here.
        hooks = getattr(loop.session, "hooks", None)  # test doubles may lack it
        if hooks is not None:
            final = hooks.after_tool(p.name, p.arguments, p.id, not loop.top_level, result)
            if isinstance(final, str):  # a replaced hooks object may return anything
                # appended feedback keeps the media; a rewritten result
                # (redacted, blocked) must not ship the original images
                if final != result and not final.startswith(result + "\n"):
                    dropped = sum(1 for part in parts if isinstance(part, ImagePart))
                    parts = []
                    if dropped:
                        # the rewritten text may still describe the image
                        note = f"[{_n_images(dropped)} not shown: result rewritten by a tool.after hook]"
                        final = f"{final}\n{note}" if final else note
                result = final
        if parts:
            parts, note, sent = self._admit_media(parts)
            if not all(sent):
                result = _relabel_placeholders(result, "image not shown:", sent)
            if note:
                result = f"{result}\n{note}" if result else note
            self._round_media.extend(parts)
            p.image_count = sum(1 for part in parts if isinstance(part, ImagePart))
        p.result = result
        take_diff = getattr(loop.session, "take_diff", None)  # test doubles may lack it
        if take_diff is not None:
            p.diff = take_diff(p.id)
        loop.messages.append(
            Message(
                role="tool",
                content=result,
                tool_call_id=p.id,
                name=p.name,
            )
        )
        if loop.top_level and not loop._is_cancelled():
            # only the top-level loop mirrors its messages onto the
            # shared session: a sub-agent runs inside the parent's
            # tool round and must never clobber the parent's
            # conversation history (the TUI renders from it)
            loop.session.last_messages = list(loop.messages)

    def _images_supported(self) -> bool:
        session = self.loop.session
        attr = "supports_image_input" if self.loop.top_level else "subagent_supports_image_input"
        return bool(getattr(session, attr, False))

    def _admit_media(self, parts: list) -> tuple[list, str, list[bool]]:
        """Filter one result's media against the model and the round budget.

        Returns the parts to deliver, a note naming what was dropped (so
        the model never believes it sees an image it was not sent), and
        a per-image sent flag.
        """
        images = [part for part in parts if isinstance(part, ImagePart)]
        if not images:
            return parts, "", []
        if not self._images_supported():
            kept = [part for part in parts if not isinstance(part, ImagePart)]
            note = f"[{_n_images(len(images))} not shown: model does not support image input]"
            return kept, note, [False] * len(images)
        count = sum(1 for part in self._round_media if isinstance(part, ImagePart))
        size = sum(image_part_bytes(part) for part in self._round_media)
        kept, sent = [], []
        for part in parts:
            if isinstance(part, ImagePart):
                nbytes = image_part_bytes(part)
                if (
                    count + 1 > config.TOOL_IMAGE_MAX_COUNT
                    or size + nbytes > config.TOOL_IMAGE_MAX_BYTES
                ):
                    sent.append(False)
                    continue
                sent.append(True)
                count += 1
                size += nbytes
            kept.append(part)
        dropped = sent.count(False)
        note = f"[{_n_images(dropped)} not shown: per-round image limit reached]" if dropped else ""
        return kept, note, sent

    def flush_round_media(self) -> None:
        """Append the round's collected media as one injected user message.

        Called after the round's last tool message: an OpenAI-style
        backend rejects anything between the tool results answering
        one assistant message's ``tool_calls``.  Older tool media is
        evicted to keep the whole history within the image budget.
        """
        loop = self.loop
        parts, self._round_media = self._round_media, []
        if not parts:
            return
        evicted = self._evict_media(
            sum(1 for part in parts if isinstance(part, ImagePart)),
            sum(image_part_bytes(part) for part in parts),
        )
        if evicted:
            parts = [
                TextPart(
                    text=f"[{_n_images(evicted)} from earlier tool results removed "
                    "from context to stay within the image budget]"
                ),
                *parts,
            ]
        loop.messages.append(Message(role="user", content=parts, injected=True))
        if loop.top_level and not loop._is_cancelled():
            loop.session.last_messages = list(loop.messages)
            if evicted:
                # earlier messages were removed: indexes into the shared
                # history (the TUI's round start) must be recomputed
                loop.session.notify("media_evicted", evicted)

    def _evict_media(self, new_count: int, new_bytes: int) -> int:
        """Drop the oldest tool media messages until NEW media fits; return images dropped.

        An evicted round's placeholders are relabelled so they no longer
        claim an image the model cannot see.
        """
        msgs = self.loop.messages
        held = [(i, m) for i, m in enumerate(msgs) if is_injected_media_message(m)]
        count = new_count + sum(len(_message_images(m)) for _, m in held)
        size = new_bytes + sum(image_part_bytes(p) for _, m in held for p in _message_images(m))
        evicted = 0
        drop: set[int] = set()
        for i, m in held:
            if count <= config.TOOL_IMAGE_MAX_COUNT and size <= config.TOOL_IMAGE_MAX_BYTES:
                break
            # a whole message goes: it sits after a complete round, so
            # removing it never splits a call from its result
            drop.add(i)
            images = _message_images(m)
            count -= len(images)
            size -= sum(image_part_bytes(p) for p in images)
            evicted += len(images)
        if drop:
            for i in drop:
                _mark_evicted_round(msgs, i)
            msgs[:] = [m for i, m in enumerate(msgs) if i not in drop]
        return evicted

    def run_tools(self, calls: list[ToolCall], results: dict[str, str]) -> None:
        """Run CALLS in model-emitted order, filling RESULTS.

        Mirrors gptel's `gptel--handle-tool-use': synchronous tools
        (Read, Edit, Glob, ...) execute ONE AT A TIME, in call order;
        asynchronous tools (Bash, Agent — those whose ``run`` returns a
        ``PendingToolResult``) are dispatched in line and run
        concurrently in the background, their results awaited afterwards
        in original call order.  Delivery happens later, by the caller.

        When every call in the round is readonly (``Tool.is_readonly``),
        the round is dispatched concurrently via a thread pool:
        readonly tools only read state, so none can depend on
        another's side effects, and running them in parallel reduces
        latency for read-heavy rounds (e.g. the model reading several
        files at once).  Mixed rounds fall back to sequential dispatch.

        A cancel landing before a call starts skips it (tools have side
        effects); a call already running — or an async tool already
        dispatched — cannot be stopped, but its result stays local to
        the (dead) run.
        """
        loop = self.loop
        if calls and self._all_readonly(calls):
            self._run_parallel(calls, results)
            return
        async_calls: list[tuple[ToolCall, PendingToolResult]] = []
        for p in calls:
            # A cancel landing while a call is still QUEUED must skip it
            # (tools have side effects).
            if loop._is_cancelled():
                results[p.id] = "Error: tool call cancelled (user aborted the run)."
                continue
            # Notify the TUI which tool is executing so the status bar can
            # show the active tool name beside the spinner.
            if loop.top_level:
                loop.session.notify("tool_running", p.name)
            start = time.monotonic()
            try:
                result = loop._execute_tool_call(p)
            except Exception as e:  # noqa: BLE001 - containment boundary
                p.elapsed = time.monotonic() - start
                results[p.id] = f"Error: tool {p.name!r} crashed during execution — {e}"
                continue
            if isinstance(result, PendingToolResult):
                # async tool (e.g. Bash): run() spawned the work and
                # returned its handle immediately; await the real result
                # after the sequential loop so sibling calls keep
                # executing in the meantime
                async_calls.append((p, result))
            else:
                p.elapsed = time.monotonic() - start
                results[p.id] = sanitize_tool_result(result)
        for p, pending in async_calls:
            start = time.monotonic()
            try:
                result = pending.wait()
            except Exception as e:  # noqa: BLE001 - containment boundary
                results[p.id] = f"Error: tool {p.name!r} crashed during execution — {e}"
            else:
                p.elapsed = time.monotonic() - start
                results[p.id] = sanitize_tool_result(result)

    def _all_readonly(self, calls: list[ToolCall]) -> bool:
        """True when every call's tool is marked ``is_readonly``."""
        loop = self.loop
        for p in calls:
            tool = loop.session.registry.get(p.name)
            if tool is None or not tool.is_readonly:
                return False
        return True

    def _run_parallel(self, calls: list[ToolCall], results: dict[str, str]) -> None:
        """Dispatch all calls concurrently via a thread pool.

        Used only when every call is readonly.  Each tool runs in its
        own thread; results are collected in original call order.
        """
        loop = self.loop
        futures: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=min(len(calls), MAX_PARALLEL_READONLY)) as pool:
            for p in calls:
                if loop._is_cancelled():
                    results[p.id] = "Error: tool call cancelled (user aborted the run)."
                    continue
                if loop.top_level:
                    loop.session.notify("tool_running", p.name)
                futures[p.id] = pool.submit(self._exec_one, p)
            for p in calls:
                fut = futures.get(p.id)
                if fut is None:
                    continue
                try:
                    result = fut.result()
                except Exception as e:  # noqa: BLE001 - containment boundary
                    results[p.id] = f"Error: tool {p.name!r} crashed during execution — {e}"
                else:
                    if isinstance(result, PendingToolResult):
                        result = result.wait()
                    results[p.id] = sanitize_tool_result(result)

    def _exec_one(self, p: ToolCall) -> str | PendingToolResult:
        """Execute one tool call, recording its elapsed time.

        Thin wrapper around ``loop._execute_tool_call`` used by
        ``_run_parallel``.
        """
        loop = self.loop
        start = time.monotonic()
        try:
            result = loop._execute_tool_call(p)
        except Exception as e:  # noqa: BLE001 - containment boundary
            p.elapsed = time.monotonic() - start
            return f"Error: tool {p.name!r} crashed during execution — {e}"
        p.elapsed = time.monotonic() - start
        return result

    def execute_pending(self) -> None:
        """TOOL state: run the round's pending tool calls.

        The assistant message carrying the tool calls was already
        appended by the WAIT state.  Results land in
        ``self.info["tool_result"]`` and are delivered by the TRET
        state in original tool-call order.
        """
        loop = self.loop
        pending = list(loop.pending)
        if not pending:
            return
        if loop._is_cancelled():
            # Ctrl-C before the round started: do not run tools (they
            # have side effects) and do not touch shared state — a stale
            # worker must never mirror its partial history over the next
            # run's `session.last_messages`.
            return
        results: dict[str, str] = {}
        loop._run_tools(pending, results)
        if loop._is_cancelled():
            # cancelled mid-round: tools already submitted may have run
            # (their side effects are done), but the results stay local
            # to this (dead) run
            loop.pending = []
            return
        loop.info["tool_result"] = results

    def deliver_results(self) -> None:
        """TRET state: deliver the round's results to the conversation.

        Results are appended as tool messages in the original
        tool-call order regardless of execution order.  On cancel the
        partial delivery is discarded — the shared history salvage
        cuts the dangling round so no tool call is left unanswered.
        """
        loop = self.loop
        self._round_media = []  # never carry media over from a dropped round
        pending = list(loop.pending)
        if not pending:
            return
        if loop._is_cancelled():
            loop.pending = []
            return
        results = loop.info.get("tool_result", {})
        for p in pending:
            if loop._is_cancelled():
                self._round_media = []
                loop.pending = []
                return
            loop._deliver_tool_result(p, results[p.id])
            # Notify per-tool so the TUI rebuilds history progressively:
            # each result appears as soon as it is committed, not all at
            # once at the end.
            if loop.top_level:
                loop.session.notify("tools")
        if loop._is_cancelled():
            # cancelled after the last result: the run is dead, drop its media
            self._round_media = []
        self.flush_round_media()
        loop.pending = []

    def salvage_messages(self) -> list[Message]:
        """Longest valid prefix of ``self.messages`` for the shared history.

        A cancelled run may end mid-tool-round: the assistant message
        carrying the tool calls is present but some (or all) results are
        missing.  Committing that as-is would hand the next turn an
        invalid request (a tool call without its response), so cut back
        to the last complete round — the model redoes the dangling work
        on the next turn.
        """
        loop = self.loop
        msgs = loop.messages
        open_round: int | None = None
        pending: dict[str, bool] = {}
        for i, m in enumerate(msgs):
            # the injected media follow-up belongs to the tool round it
            # was delivered with: it must not count as a foreign message
            # that closes (and truncates) an open round
            if is_injected_media_message(m):
                continue
            if m.role == "assistant":
                if m.tool_calls:
                    if open_round is not None:
                        return msgs[:open_round]
                    open_round = i
                    pending = {tc.id: False for tc in m.tool_calls}
                elif open_round is not None:
                    return msgs[:open_round]
            elif m.role == "tool":
                if m.tool_call_id in pending:
                    pending[m.tool_call_id] = True
                    if all(pending.values()):
                        open_round = None
                        pending = {}
            elif open_round is not None:
                return msgs[:open_round]
        if open_round is not None:
            return msgs[:open_round]
        return msgs
