"""Tool base classes, the tool registry."""

from __future__ import annotations

import os
import threading
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..core.models import ToolSpec
from ..io.paths import msys_to_native

if TYPE_CHECKING:
    from ..core.models import ContentPart


def resolve_path(raw: str, cwd: str) -> str:
    """Canonical absolute path for a tool's path argument.

    ``~`` is expanded; a relative path resolves against *cwd* (the
    session's project dir, i.e. ``ToolContext.cwd``) -- the directory
    ``Bash`` runs in -- NOT the process working directory, which differs
    under ``--project`` or after a project switch.  An absolute path is
    unaffected (``os.path.join`` discards *cwd*).  Symlinks are resolved,
    which the atomic writers require (see ``atomic_write_text``).  On
    Windows, Git Bash spellings (``/c/...``) map to their drive.
    """
    return os.path.realpath(os.path.join(cwd, msys_to_native(os.path.expanduser(raw))))


class ToolResult(str):
    """A tool's final result: the result text plus optional media parts.

    Subclasses ``str`` so existing string handling works unchanged.
    ``parts`` is a generic content-part list (today ``ImagePart``; a
    new type like audio is added here without touching any interface).
    Backends only accept string content in ``role="tool"`` messages, so
    the runner delivers the text as the tool message and the parts as a
    separate harness-injected user message (see
    ``ToolRunner.flush_round_media``).
    """

    parts: list[ContentPart]

    def __new__(cls, text: str, parts: list[ContentPart] | None = None) -> ToolResult:
        self = super().__new__(cls, text)
        self.parts = list(parts or [])
        return self

    @property
    def text(self) -> str:
        return str(self)


class PendingToolResult:
    """Handle for an asynchronous tool result (mirrors ``:async t``).

    An async tool's ``run`` returns this handle instead of a result: it
    starts its background work (e.g. a spawned process) and returns
    immediately, then delivers the final result later via
    ``deliver`` — so the wait never blocks the sequential tool loop.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._result: ToolResult | None = None

    def deliver(self, result: str) -> None:
        """Deliver the final result.

        First delivery wins and later duplicates are no-ops (mirrors the
        gptel-agent FSM's idempotent-result advice).
        """
        if not self._event.is_set():
            self._result = result if isinstance(result, ToolResult) else ToolResult(text=result)
            self._event.set()

    def wait(self) -> str:
        """Block until the result has been delivered."""
        self._event.wait()
        # not `self._result or ...`: an empty-text ToolResult is falsy
        # and would drop its parts
        return self._result if self._result is not None else ToolResult(text="")


@runtime_checkable
class ToolRuntime(Protocol):
    """The session surface a ``ToolContext`` proxies to.

    ``ToolContext`` needs only this slice of the full ``Session`` —
    a project directory, a cancel event, and a handful of callbacks
    for user questions, diff/todo recording, skill lookup, sub-agent
    delegation, and plan-mode exit.  Typing the context against this
    protocol (instead of ``Any``) documents the real dependency and
    lets a tool be exercised with a lightweight fake runtime, no full
    ``Session`` required::

        class FakeRuntime:
            project_dir = "/tmp"
            cancel_event = threading.Event()
            def ask_questions(self, questions): return "..."
            ...  # every ToolRuntime member (see below)

        ctx = ToolContext(FakeRuntime())
        tool.run(args, ctx)

    ``ToolContext`` still accepts ``None`` (its methods fall back to safe
    no-op defaults when there is no session).  For a non-``None`` runtime
    it proxies each call unconditionally (no ``hasattr`` probing): a
    complete runtime like the real ``Session`` always works, and a
    partial fake works too *as long as the tool under test only reaches
    for members it implements* — a missing member surfaces as a plain
    ``AttributeError`` rather than a silent default.  Test doubles that
    stand in for a full ``Session`` therefore implement every member and
    assert conformance via ``x: ToolRuntime = FakeThing()``.

    ``project_dir`` / ``cancel_event`` are declared as read-only
    properties (``ToolContext`` only ever reads them): that admits both
    a plain-attribute implementation (the real ``Session``) and a
    property-backed one (test doubles), whereas a plain mutable-attribute
    declaration would be invariant and reject a ``property``.
    """

    @property
    def project_dir(self) -> str: ...

    @property
    def cancel_event(self) -> threading.Event: ...

    @property
    def config_path(self) -> str | None: ...

    def ask_questions(self, questions: list[dict]) -> str: ...

    def record_diff(self, diff_text: str) -> None: ...

    def update_todos(self, todos: list[dict]) -> None: ...

    def find_skill(self, name: str) -> str | None: ...

    def run_subagent(self, description: str, prompt: str) -> str: ...

    def plan_exit(self) -> str: ...


class ToolContext:
    """Runtime context handed to tools.

    Tools may call back into the session for user questions,
    plan-mode checks, and sub-agent delegation.  All methods
    proxy to the session when present; defaults are safe no-ops.
    """

    def __init__(self, session: ToolRuntime | None = None) -> None:
        self.session = session

    @property
    def cwd(self) -> str:
        return self.session.project_dir if self.session else "."

    def ask_questions(self, questions: list[dict]) -> str:
        if self.session:
            return self.session.ask_questions(questions)
        return "Unanswered"

    def record_diff(self, diff_text: str) -> None:
        """Attach a unified diff to the currently-executing tool call."""
        if self.session:
            self.session.record_diff(diff_text)

    def update_todos(self, todos: list[dict]) -> None:
        if self.session:
            self.session.update_todos(todos)

    def find_skill(self, name: str) -> str | None:
        if self.session:
            return self.session.find_skill(name)
        return None

    def run_subagent(self, description: str, prompt: str) -> str:
        if self.session:
            return self.session.run_subagent(description, prompt)
        return f"Error: Task {description!r} returned an unexpected response — no session"

    def plan_exit(self) -> str:
        if self.session:
            return self.session.plan_exit()
        return "Not in plan mode; PlanExit has no effect.  Continue as normal."

    @property
    def cancel_event(self) -> threading.Event | None:
        """Session cancel event (set when the user presses Ctrl-C)."""
        if self.session:
            return self.session.cancel_event
        return None

    @property
    def config_path(self) -> str | None:
        """Path to the active config file (None = default resolution).

        Tools that read the config file use this so a session started
        with ``--config PATH`` reads the same file.
        """
        if self.session:
            return self.session.config_path
        return None


class Tool(ABC):
    name: str = ""
    description: str = ""
    # Detailed usage instructions injected into the system prompt for
    # this tool (when to use / not use / how).  An empty string means
    # no per-tool instructions are emitted (the ``description`` field
    # in the tool spec is the only guidance the model receives).
    instructions: str = ""
    # True for tools that only read state (Read, Glob, Grep, Skill):
    # when EVERY call in a round is readonly, the runner dispatches
    # them concurrently via a thread pool instead of one-at-a-time,
    # since none can depend on another's side effects.
    is_readonly: bool = False
    # Plain class-level default (Tool is an ABC, not a dataclass): it must
    # be a real dict, because a dataclasses.field() sentinel here would
    # silently become the "parameters" of any tool that forgot to override
    # it and then fail JSON serialization.
    parameters: dict[str, Any] = {}

    @abstractmethod
    def run(self, args: dict[str, Any], ctx: ToolContext) -> str | PendingToolResult:
        """Execute the tool and return the result string.

        A ``ToolResult`` (a ``str`` subclass) may carry media parts
        alongside the text (delivered as a separate harness-injected
        message, since tool messages must be strings).  Async tools
        return a ``PendingToolResult`` instead (see ``Bash``): the
        background work is spawned here and the final result is
        delivered later via ``PendingToolResult.deliver``.
        """

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._lock = threading.Lock()

    def register(self, tool: Tool) -> None:
        with self._lock:
            self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        with self._lock:
            self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self, names: list[str] | None = None) -> list[ToolSpec]:
        with self._lock:
            items = list(self._tools.items())
        wanted = set(names) if names is not None else {n for n, _ in items}
        return [t.spec() for name, t in items if name in wanted]

    def tool_instructions(self, names: list[str] | None = None) -> dict[str, str]:
        """Return ``{tool_name: instructions}`` for tools with non-empty
        ``instructions``.  When *names* is given, only those tools are
        included; otherwise every registered tool with instructions is
        returned.  Tools are returned in registration order.
        """
        with self._lock:
            items = list(self._tools.items())
        wanted = set(names) if names is not None else {n for n, _ in items}
        return {
            name: tool.instructions for name, tool in items if name in wanted and tool.instructions
        }

    def execute(self, name: str, args: dict[str, Any], ctx: ToolContext) -> str | PendingToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool {name!r}"
        try:
            return tool.run(args, ctx)
        except Exception as e:  # noqa: BLE001 - errors become tool results
            return f"Error: tool {name} failed — {e}"
