"""End-to-end agent loop tests with a fake client and fake session."""

import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from python_agent_harness.core.agent import AgentLoop
from python_agent_harness.core.models import Message, ToolCall
from tests.support import (
    plan_cleanup,  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
    session_sandbox,  # noqa: F401,E402  (side-effect: redirect SESSION_DIR)
)
from tests.support.agent_test_utils import (  # noqa: E402,F401
    FakeClient,
    ParallelToolSession,
    RealParallelSession,
    RecordingSession,
    SerialPromptSession,
    StaggeredSession,
    agent_call,
)


class TestToolRounds(unittest.TestCase):
    def test_cancel_before_round_skips_all_tools(self):
        """Ctrl-C landing BEFORE a tool round starts must skip every
        queued tool (tools have side effects): the round-level guard
        refuses to run anything, mirroring the sequential loop's
        per-call pre-check — no tool executes, no result is delivered."""
        session = RecordingSession()
        session.tools_enabled = False
        session.cancel()
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        loop.pending = [
            ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}'),
            ToolCall(id="2", name="Bash", arguments='{"command": "echo hi"}'),
        ]
        loop._run_tool_round()
        self.assertEqual(session.executed, [])
        self.assertFalse(any(m.role == "tool" for m in loop.messages))

    def test_empty_pending_round_is_noop(self):
        """A round with nothing pending must return without touching
        the conversation or executing anything."""
        session = RecordingSession()
        session.tools_enabled = False
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        loop.pending = []
        loop._run_tool_round()
        self.assertEqual(session.executed, [])
        self.assertEqual(len(loop.messages), 1)
        self.assertEqual(loop.pending, [])

    def test_sync_tools_execute_in_call_order(self):
        """Sync tools execute in model-emitted call order: the recorded
        completion order equals the call order (Read 0.5s first, then
        Bash 0.05s, then Grep 0.1s — the fake session treats all three
        as sync), peak concurrency stays 1, and results are delivered
        in the same order."""
        session = StaggeredSession({"Read": 0.5, "Bash": 0.05, "Grep": 0.1})
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [
                    ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}'),
                    ToolCall(id="2", name="Bash", arguments='{"command": "echo hi"}'),
                    ToolCall(id="3", name="Grep", arguments='{"regex": "x", "path": "/tmp"}'),
                ],
            ),
            "done",
        ]
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        start = time.monotonic()
        result = loop.run()
        elapsed = time.monotonic() - start
        self.assertEqual(result, "done")
        # one at a time...
        self.assertEqual(session.max_active, 1)
        # ...and finished in call order, ~the 0.65s serial sum
        self.assertEqual(session.completed, ["Read", "Bash", "Grep"])
        self.assertGreaterEqual(elapsed, 0.6)
        # delivery follows the original call order
        self.assertEqual(
            [m.tool_call_id for m in loop.messages if m.role == "tool"],
            ["1", "2", "3"],
        )
        by_id = {m.tool_call_id: m.text() for m in loop.messages if m.role == "tool"}
        self.assertEqual(by_id["1"], "result of Read")
        self.assertEqual(by_id["2"], "result of Bash")
        self.assertEqual(by_id["3"], "result of Grep")

    def test_cancel_during_delivery_discards_partial_round(self):
        """Ctrl-C landing while results are being DELIVERED (after all
        tools already ran) must stop the delivery loop: the tools'
        side effects are done, but already-delivered results stay local
        to the dead run, and the salvaged shared history cuts the
        dangling round — no tool call is left without its response."""
        session = RecordingSession()
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [
                    ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}'),
                    ToolCall(id="2", name="Read", arguments='{"path": "/tmp/b.py"}'),
                    ToolCall(id="3", name="Read", arguments='{"path": "/tmp/c.py"}'),
                ],
            ),
        ]
        calls = {"n": 0}
        orig_deliver = AgentLoop._deliver_tool_result

        def cancelling_deliver(self, p, result):
            calls["n"] += 1
            if calls["n"] == 2:
                session.cancel()  # Ctrl-C during the 2nd delivery
            return orig_deliver(self, p, result)

        loop = AgentLoop(session, messages=[Message(role="user", content="read all")])
        with mock.patch.object(AgentLoop, "_deliver_tool_result", cancelling_deliver):
            self.assertIsNone(loop.run())
        # all three tools ran (side effects are done), but only two
        # results were delivered before the cancel landed
        self.assertEqual(len(session.executed), 3)
        self.assertEqual(
            [m.tool_call_id for m in loop.messages if m.role == "tool"],
            ["1", "2"],
        )
        # the salvaged history cuts the dangling round entirely: only
        # the user message survives (the round's results cannot stand
        # without the full set)
        self.assertEqual([m.role for m in session.last_messages], ["user"])
        self.assertEqual(session.last_messages[0].text(), "read all")

    def test_real_subagent_round_runs_inside_parent_round(self):
        """A REAL Agent call is dispatched (async) and spawns a
        sub-agent whose own tool round executes through the same
        shared session while the parent's sync sibling tool runs
        inline: the sub-agent's tools overlap with the parent's Glob
        (peak concurrency 2 — the parent never waits for the
        sub-agent before running its next sync tool), results arrive
        in original order, and the sub-agent's internals never leak
        into the parent's shared history."""
        session = RealParallelSession(duration=0.4)
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [
                    agent_call("1", "sub task", "sub prompt"),
                    ToolCall(id="2", name="Glob", arguments='{"pattern": "*.py"}'),
                ],
            ),
            (
                "",
                [
                    ToolCall(id="s1", name="Bash", arguments='{"command": "echo hi"}'),
                    ToolCall(id="s2", name="Read", arguments='{"path": "/tmp/x.py"}'),
                ],
            ),
            "sub done",
            "parent done",
        ]
        loop = AgentLoop(session, messages=[Message(role="user", content="delegate")])
        result = loop.run()
        self.assertEqual(result, "parent done")
        # the sub-agent's tools overlapped with the parent's Glob:
        # both were in flight at once
        self.assertGreaterEqual(session.max_active, 2)
        self.assertEqual(sorted(session.executed_names), ["Bash", "Glob", "Read"])
        # the parent round delivered in original order; the Agent result
        # is the sub-agent's return string
        tool_rows = [(m.tool_call_id, m.text()) for m in loop.messages if m.role == "tool"]
        self.assertEqual([t[0] for t in tool_rows], ["1", "2"])
        self.assertEqual(tool_rows[0][1], "sub done")
        self.assertEqual(tool_rows[1][1], "result of Glob")
        # the sub-agent's internal conversation never reached the
        # parent's shared history
        texts = [m.text() for m in session.last_messages]
        self.assertFalse(any("sub prompt" in t for t in texts))

    def test_salvage_cuts_open_round_variants(self):
        """_salvage_messages must cut any round that is not fully
        closed — a second tool-call message while one is open, an
        assistant text reply mid-round, or a stray tool result — back
        to the last complete round (the defensive branches protecting
        the tool-round cancellation recovery)."""
        a1 = Message(
            role="assistant", content="", tool_calls=[ToolCall(id="1", name="Read", arguments="{}")]
        )
        a2 = Message(
            role="assistant", content="", tool_calls=[ToolCall(id="2", name="Read", arguments="{}")]
        )
        t1 = Message(role="tool", content="r1", tool_call_id="1", name="Read")
        session = RecordingSession()
        # a second tool-call message while a round is open → cut back to
        # the last COMPLETE round (before the open one)
        loop = AgentLoop(
            session,
            messages=[
                Message(role="user", content="u"),
                a1,
                t1,
                a2,
                Message(
                    role="assistant",
                    content="",
                    tool_calls=[ToolCall(id="3", name="Read", arguments="{}")],
                ),
            ],
        )
        self.assertEqual(
            [m.role for m in loop._salvage_messages()],
            ["user", "assistant", "tool"],
        )
        # an assistant TEXT reply while a round is open → cut to the
        # last complete prefix (the user message only)
        loop = AgentLoop(
            session,
            messages=[
                Message(role="user", content="u"),
                a1,
                Message(role="assistant", content="text"),
            ],
        )
        self.assertEqual([m.role for m in loop._salvage_messages()], ["user"])
        # a USER message while a round is open → cut to the last
        # complete prefix (the user message only)
        loop = AgentLoop(
            session,
            messages=[
                Message(role="user", content="u"),
                a1,
                Message(role="user", content="interrupt"),
            ],
        )
        self.assertEqual([m.role for m in loop._salvage_messages()], ["user"])
        # the injected image follow-up belongs to the round it was
        # delivered with: it must NOT close (and truncate) an open round
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message

        img_msg = Message(
            role="user", content=[ImagePart(data=b"x", media_type="image/png")], injected=True
        )
        self.assertTrue(is_injected_media_message(img_msg))
        # a1's round is still OPEN (two calls, only t1 delivered):
        # the injected image follow-up after t1 must not count as a
        # foreign message — without the skip, salvage would truncate
        # to ["user"] at the image message's position
        a1b = Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(id="1", name="Read", arguments="{}"),
                ToolCall(id="2", name="Read", arguments="{}"),
            ],
        )
        t2 = Message(role="tool", content="r2", tool_call_id="2", name="Read")
        loop = AgentLoop(
            session,
            messages=[
                Message(role="user", content="u"),
                a1b,
                t1,
                img_msg,
                t2,
                Message(role="assistant", content="text"),
            ],
        )
        self.assertEqual(
            [m.role for m in loop._salvage_messages()],
            ["user", "assistant", "tool", "user", "tool", "assistant"],
        )


class TestToolResultImages(unittest.TestCase):
    """A tool result carrying images is delivered as the string tool
    message plus a harness-injected user message with the ImageParts
    (backends only accept string content in role="tool" messages)."""

    def _loop_with_image_tool(self):
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import ToolResult

        session = RecordingSession()
        session.supports_image_input = True
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}')],
            ),
            "done",
        ]
        img = ImagePart(data=b"png-bytes", media_type="image/png")
        session.execute_tool = lambda name, args, call_id=None: ToolResult("result of Read", [img])
        return session, AgentLoop(session, messages=[Message(role="user", content="go")])

    def test_image_result_delivers_tool_message_plus_injected_user(self):
        session, loop = self._loop_with_image_tool()
        self.assertEqual(loop.run(), "done")
        tool_msgs = [m for m in loop.messages if m.role == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].content, "result of Read")
        self.assertEqual(tool_msgs[0].tool_call_id, "1")
        # the image rides on the injected user message right after
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message

        idx = loop.messages.index(tool_msgs[0])
        nxt = loop.messages[idx + 1]
        self.assertTrue(is_injected_media_message(nxt))
        self.assertEqual(nxt.content, [ImagePart(data=b"png-bytes", media_type="image/png")])
        self.assertTrue(nxt.injected)
        # the injected message is mirrored onto the shared session
        self.assertIn(nxt, session.last_messages)

    def test_plain_string_result_has_no_injected_followup(self):
        from python_agent_harness.core.tool_runner import is_injected_media_message

        session = RecordingSession()
        session.supports_image_input = True
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}')],
            ),
            "done",
        ]
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        self.assertEqual(loop.run(), "done")
        self.assertFalse(any(is_injected_media_message(m) for m in loop.messages))

    def test_tool_result_is_a_str(self):
        """ToolResult subclasses str: existing string handling works."""
        from python_agent_harness.tools.base import ToolResult

        r = ToolResult("hello")
        self.assertEqual(r, "hello")
        self.assertEqual(r.text, "hello")
        self.assertEqual(r.parts, [])
        self.assertTrue(r.startswith("hel"))

    def test_empty_text_result_keeps_its_parts(self):
        """An empty-text ToolResult is falsy (str subclass): wait() must
        not use `or`, which would silently drop the media parts."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import PendingToolResult, ToolResult

        img = ImagePart(data=b"x", media_type="image/png")
        p = PendingToolResult()
        p.deliver(ToolResult("", [img]))
        result = p.wait()
        self.assertEqual(len(result.parts), 1)
        self.assertEqual(result.parts[0], img)

    def test_empty_text_result_still_delivers_media(self):
        """A tool returning only an image (no text) must still deliver
        the injected media message."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.tools.base import ToolResult

        session = RecordingSession()
        session.supports_image_input = True
        session.tools_enabled = False
        session.client.script = [
            ("", [ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.png"}')]),
            "done",
        ]
        img = ImagePart(data=b"png", media_type="image/png")
        session.execute_tool = lambda name, args, call_id=None: ToolResult("", [img])
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        self.assertEqual(loop.run(), "done")
        self.assertTrue(any(is_injected_media_message(m) for m in loop.messages))

    def test_read_image_end_to_end_delivers_media(self):
        """Read on an image file delivers the image to the model as an
        injected user message — the screenshot verify loop."""
        import base64
        import tempfile

        from python_agent_harness.core.tool_runner import is_injected_media_message

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "shot.png")
            with open(path, "wb") as f:
                f.write(png)
            session = RecordingSession()
            session.tools_enabled = False
            session.supports_image_input = True  # vision model
            # delegate to the real registry so the real Read tool runs
            session.execute_tool = lambda name, args, call_id=None: session.registry.execute(
                name, args, session.tool_ctx
            )
            session.client.script = [
                ("", [ToolCall(id="1", name="Read", arguments=json.dumps({"path": path}))]),
                "done",
            ]
            loop = AgentLoop(session, messages=[Message(role="user", content="check the render")])
            self.assertEqual(loop.run(), "done")
            tool_msg = next(m for m in loop.messages if m.role == "tool")
            self.assertIn("[image: ", tool_msg.text())
            media = [m for m in loop.messages if is_injected_media_message(m)]
            self.assertEqual(len(media), 1)
            self.assertEqual(len(media[0].content), 1)
            # the media message follows the round's last tool message
            idx = loop.messages.index(media[0])
            self.assertEqual(loop.messages[idx - 1].role, "tool")

    def test_read_image_dropped_for_text_only_model(self):
        """A text-only model gets a note instead of the image, so it
        never believes it saw one."""
        import base64
        import tempfile

        from python_agent_harness.core.tool_runner import is_injected_media_message

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "shot.png")
            with open(path, "wb") as f:
                f.write(png)
            session = RecordingSession()
            session.tools_enabled = False
            session.supports_image_input = False
            session.execute_tool = lambda name, args, call_id=None: session.registry.execute(
                name, args, session.tool_ctx
            )
            session.client.script = [
                ("", [ToolCall(id="1", name="Read", arguments=json.dumps({"path": path}))]),
                "done",
            ]
            loop = AgentLoop(session, messages=[Message(role="user", content="go")])
            self.assertEqual(loop.run(), "done")
            tool_msg = next(m for m in loop.messages if m.role == "tool")
            self.assertIn("not shown: model does not support image input", tool_msg.text())
            self.assertFalse(any(is_injected_media_message(m) for m in loop.messages))

    def test_subagent_budget_exhaustion_detected_after_media_followup(self):
        """_handle_done's mid-round check must skip the injected media
        message: the round still ended on a tool result."""
        from python_agent_harness.core.models import ImagePart

        session = RecordingSession()
        session.supports_image_input = True
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        loop.messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="1", name="Read", arguments="{}")],
            ),
            Message(role="tool", content="", tool_call_id="1", name="Read"),
            Message(
                role="user", content=[ImagePart(data=b"x", media_type="image/png")], injected=True
            ),
        ]
        loop._handle_done()
        self.assertIn("budget exhausted mid-tool-round", loop.result or "")

    def _multi_call_media_loop(self, image_ids):
        """A 3-call round where calls in IMAGE_IDS return one image each."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import ToolResult

        session = RecordingSession()
        session.supports_image_input = True
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [
                    ToolCall(id=i, name="Read", arguments=f'{{"path": "/tmp/{i}"}}')
                    for i in ("1", "2", "3")
                ],
            ),
            "done",
        ]

        def execute(name, args, call_id=None):
            if call_id in image_ids:
                return ToolResult(f"r{call_id}", [ImagePart(data=call_id.encode())])
            return f"r{call_id}"

        session.execute_tool = execute
        return session, AgentLoop(session, messages=[Message(role="user", content="go")])

    def test_multi_call_round_media_follows_last_tool_message(self):
        """Nothing may sit between one round's tool messages (OpenAI-style
        backends reject it): all media goes on ONE injected message after
        the round's last tool result, in call order."""
        from python_agent_harness.core.tool_runner import is_injected_media_message

        session, loop = self._multi_call_media_loop({"1", "3"})
        self.assertEqual(loop.run(), "done")
        shape = [(m.role, m.tool_call_id) for m in loop.messages]
        self.assertEqual(
            shape,
            [
                ("user", None),
                ("assistant", None),
                ("tool", "1"),
                ("tool", "2"),
                ("tool", "3"),
                ("user", None),
                ("assistant", None),
            ],
        )
        media = loop.messages[5]
        self.assertTrue(is_injected_media_message(media))
        self.assertEqual([p.data for p in media.content], [b"1", b"3"])
        self.assertIn(media, session.last_messages)
        calls = loop.messages[1].tool_calls
        self.assertEqual([c.image_count for c in calls], [1, 0, 1])

    def test_media_of_first_call_only_not_interleaved(self):
        """Regression: an image from a non-last call must not land
        between that call's tool message and the next one."""
        _, loop = self._multi_call_media_loop({"1"})
        self.assertEqual(loop.run(), "done")
        roles = [m.role for m in loop.messages]
        self.assertEqual(roles, ["user", "assistant", "tool", "tool", "tool", "user", "assistant"])

    def test_cancel_mid_delivery_drops_collected_media(self):
        """A round cancelled mid-delivery must not leak its collected
        media into the next round's delivery."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.tools.base import ToolResult

        session = RecordingSession()
        session.supports_image_input = True
        session.tools_enabled = False
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        calls = [
            ToolCall(id="1", name="Read", arguments="{}"),
            ToolCall(id="2", name="Read", arguments="{}"),
        ]
        loop.pending = list(calls)
        loop.info["tool_result"] = {"1": ToolResult("r1", [ImagePart(data=b"x")]), "2": "r2"}
        orig = AgentLoop._deliver_tool_result

        def cancelling_deliver(self_, p, result):
            orig(self_, p, result)
            session.cancel()

        with mock.patch.object(AgentLoop, "_deliver_tool_result", cancelling_deliver):
            loop._deliver_results()
        self.assertFalse(any(is_injected_media_message(m) for m in loop.messages))
        # nothing left over for the next round's flush
        self.assertEqual(loop._tool_runner._round_media, [])

    def _deliver_media_with_hook(self, after_tool, text="shot"):
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import ToolResult

        session = RecordingSession()
        session.supports_image_input = True
        session.hooks = mock.Mock()
        session.hooks.after_tool.side_effect = after_tool
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        call = ToolCall(id="1", name="mcp__x__shot", arguments="{}")
        loop.pending = [call]
        loop.info["tool_result"] = {"1": ToolResult(text, [ImagePart(data=b"x")])}
        loop._deliver_results()
        return loop, call

    def test_hook_on_empty_text_result(self):
        """Empty text is a prefix of everything: feedback keeps the media,
        a rewrite still drops it."""
        from python_agent_harness.core.tool_runner import is_injected_media_message

        loop, _ = self._deliver_media_with_hook(lambda *a: f"{a[-1]}\n\n[feedback]", text="")
        self.assertTrue(is_injected_media_message(loop.messages[-1]))
        loop, call = self._deliver_media_with_hook(lambda *a: "redacted", text="")
        self.assertFalse(any(is_injected_media_message(m) for m in loop.messages))
        self.assertEqual(call.image_count, 0)

    # -- dispatch paths, model support, budget -----------------------------
    def _image_round(self, calls, execute, vision=True, script_tail=("done",)):
        session = RecordingSession()
        session.tools_enabled = False
        session.supports_image_input = vision
        session.client.script = [("", calls), *script_tail]
        session.execute_tool = execute
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        self.assertEqual(loop.run(), "done")
        return session, loop

    def test_media_survives_every_dispatch_path(self):
        """Sequential sync, async (PendingToolResult) and parallel-readonly
        dispatch all deliver a ToolResult's images."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.tools.base import PendingToolResult, ToolResult

        def sync(name, args, call_id=None):
            return ToolResult(f"r{call_id}", [ImagePart(data=call_id.encode())])

        def async_(name, args, call_id=None):
            pending = PendingToolResult()
            threading.Thread(target=lambda: pending.deliver(sync(name, args, call_id))).start()
            return pending

        bash = '{"command": "x"}'
        read = '{"path": "/tmp/a"}'
        cases = {
            "sync": ([ToolCall(id="1", name="Bash", arguments=bash)], sync),
            "async": ([ToolCall(id="1", name="Bash", arguments=bash)], async_),
            "parallel": (
                [
                    ToolCall(id="1", name="Read", arguments=read),
                    ToolCall(id="2", name="Read", arguments=read),
                ],
                sync,
            ),
        }
        for label, (calls, execute) in cases.items():
            with self.subTest(label):
                _, loop = self._image_round(calls, execute)
                media = [m for m in loop.messages if is_injected_media_message(m)]
                self.assertEqual(len(media), 1)
                self.assertEqual([p.data for p in media[0].content], [c.id.encode() for c in calls])
                self.assertEqual(
                    [m.content for m in loop.messages if m.role == "tool"],
                    [f"r{c.id}" for c in calls],
                )

    def test_text_only_model_gets_note_not_media_message(self):
        """No stray user turn for a model that cannot see images: the tool
        text says the image was not shown, and nothing image-related is sent."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import ToolResult

        session, loop = self._image_round(
            [ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a"}')],
            lambda n, a, call_id=None: ToolResult(
                "[image: image/png, 1 bytes]", [ImagePart(data=b"x")]
            ),
            vision=False,
        )
        self.assertEqual(
            [m.role for m in loop.messages], ["user", "assistant", "tool", "assistant"]
        )
        self.assertIn(
            "1 image not shown: model does not support image input", loop.messages[2].content
        )
        self.assertEqual(loop.messages[1].tool_calls[0].image_count, 0)
        # the request after the tool round has no user turn after the tool result
        sent = session.client.calls[-1]
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "tool"])

    def test_subagent_uses_subagent_image_support(self):
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import ToolResult

        session = RecordingSession()
        session.supports_image_input = True
        session.subagent_supports_image_input = False
        loop = AgentLoop(session, messages=[Message(role="user", content="go")], top_level=False)
        loop.pending = [ToolCall(id="1", name="Read", arguments="{}")]
        loop.info["tool_result"] = {"1": ToolResult("shot", [ImagePart(data=b"x")])}
        loop._deliver_results()
        self.assertEqual(loop.messages[-1].role, "tool")
        self.assertIn("not shown: model does not support image input", loop.messages[-1].content)

    def test_image_budget_defaults(self):
        """Per image 20 MiB (enforced at load); history-wide 32 MiB, so a
        maximum-size image fits and the base64 request stays bounded."""
        from python_agent_harness.io.attachments import MAX_IMAGE_SIZE
        from python_agent_harness.session import config as cfg

        self.assertEqual(MAX_IMAGE_SIZE, 20 * 1024 * 1024)
        self.assertEqual(cfg.TOOL_IMAGE_MAX_BYTES, 32 * 1024 * 1024)
        self.assertGreaterEqual(cfg.TOOL_IMAGE_MAX_BYTES, MAX_IMAGE_SIZE)

    def test_round_image_budget_drops_excess_with_note(self):
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        read = '{"path": "/tmp/a"}'
        calls = [ToolCall(id=str(i), name="Read", arguments=read) for i in (1, 2, 3)]

        def execute(name, args, call_id=None):
            return ToolResult(f"r{call_id}", [ImagePart(data=b"ab"), ImagePart(data=b"cd")])

        with self.subTest("count"), mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 3):
            _, loop = self._image_round(calls, execute)
            tools = [m for m in loop.messages if m.role == "tool"]
            self.assertEqual([c.image_count for c in loop.messages[1].tool_calls], [2, 1, 0])
            self.assertNotIn("not shown", tools[0].content)
            self.assertIn("1 image not shown: per-round image limit reached", tools[1].content)
            self.assertIn("2 images not shown: per-round image limit reached", tools[2].content)
            (media,) = [m for m in loop.messages if is_injected_media_message(m)]
            self.assertEqual(len(media.content), 3)
        calls = [ToolCall(id=str(i), name="Read", arguments=read) for i in (1, 2, 3)]
        with self.subTest("bytes"), mock.patch.object(cfg, "TOOL_IMAGE_MAX_BYTES", 5):
            _, loop = self._image_round(calls, execute)
            self.assertEqual([c.image_count for c in loop.messages[1].tool_calls], [2, 0, 0])

    def test_history_image_budget_evicts_oldest_media(self):
        """Across rounds the oldest tool media message is evicted whole, the
        new one says so, and tool messages stay contiguous."""
        from python_agent_harness.core.models import ImagePart, TextPart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read(i):
            return ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a"}')

        def execute(name, args, call_id=None):
            img = ImagePart(data=call_id.encode())
            return ToolResult(f"[image: image/png, {len(call_id)} bytes]", [img, img])

        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 3):
            session, loop = self._image_round(
                [read(1)], execute, script_tail=(("", [read(2)]), "done")
            )
        media = [m for m in loop.messages if is_injected_media_message(m)]
        self.assertEqual(len(media), 1)
        note, *images = media[0].content
        self.assertIsInstance(note, TextPart)
        self.assertIn("2 images from earlier tool results removed", note.text)
        self.assertEqual([p.data for p in images], [b"2", b"2"])
        self.assertEqual(
            [m.role for m in loop.messages],
            ["user", "assistant", "tool", "assistant", "tool", "user", "assistant"],
        )
        self.assertEqual(session.last_messages, loop.messages)
        # the evicted round no longer claims an image
        evicted_tool = loop.messages[2]
        self.assertIn("[image evicted from context", evicted_tool.content)
        self.assertNotIn("[image:", evicted_tool.content)
        self.assertEqual(loop.messages[1].tool_calls[0].image_count, 0)
        # the surviving round's tool message keeps its true placeholder
        self.assertIn("[image:", loop.messages[4].content)
        self.assertEqual(loop.messages[3].tool_calls[0].image_count, 2)

    def test_history_image_budget_eviction_keeps_tui_in_sync(self):
        """Eviction also clears the ToolCall's image_count/result (TUI badge)."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read(i):
            return ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a"}')

        def execute(name, args, call_id=None):
            return ToolResult(
                f"[image: image/png, {len(call_id)} bytes]", [ImagePart(data=call_id.encode())]
            )

        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 1):
            session, loop = self._image_round(
                [read(1)], execute, script_tail=(("", [read(2)]), "done")
            )
        media = [m for m in loop.messages if is_injected_media_message(m)]
        self.assertEqual(len(media), 1)
        evicted_tool = loop.messages[2]
        self.assertIn("[image evicted from context", evicted_tool.content)
        self.assertNotIn("[image:", evicted_tool.content)
        self.assertEqual(loop.messages[1].tool_calls[0].image_count, 0)
        self.assertEqual(loop.messages[1].tool_calls[0].result, evicted_tool.content)
        # the new round's image is still attached
        self.assertIn("[image:", loop.messages[4].content)
        self.assertEqual(loop.messages[3].tool_calls[0].image_count, 1)

    def test_history_image_budget_eviction_rewrites_only_evicted_round(self):
        """Rounds whose media survived keep their placeholders."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read(i):
            return ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a"}')

        def execute(name, args, call_id=None):
            return ToolResult(
                f"[image: image/png, {len(call_id)} bytes]", [ImagePart(data=call_id.encode())]
            )

        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 2):
            session, loop = self._image_round(
                [read(1)],
                execute,
                script_tail=(("", [read(2)]), ("", [read(3)]), "done"),
            )
        media = [m for m in loop.messages if is_injected_media_message(m)]
        self.assertEqual(len(media), 2)
        # round 1's media was evicted: its tool message is rewritten
        self.assertIn("[image evicted from context", loop.messages[2].content)
        self.assertEqual(loop.messages[1].tool_calls[0].image_count, 0)
        # round 2's media survived: its tool message keeps the true placeholder
        self.assertIn("[image: image/png, 1 bytes]", loop.messages[4].content)
        self.assertNotIn("evicted", loop.messages[4].content)
        self.assertEqual(loop.messages[3].tool_calls[0].image_count, 1)
        # round 3's media is the newest
        self.assertIn("[image: image/png, 1 bytes]", loop.messages[7].content)
        self.assertEqual(loop.messages[6].tool_calls[0].image_count, 1)

    def test_history_image_budget_eviction_with_reused_call_ids(self):
        """Ids reused across rounds (the client's ``call_N`` fallback) are made unique."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read():
            return ToolCall(id="call_0", name="Read", arguments='{"path": "/tmp/a"}')

        n = iter(range(3))

        def execute(name, args, call_id=None):
            return ToolResult(
                f"[image: /tmp/img{next(n)}.png (image/png, 1 bytes)]", [ImagePart(data=b"x")]
            )

        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 1):
            _, loop = self._image_round(
                [read()], execute, script_tail=(("", [read()]), ("", [read()]), "done")
            )
        ids = [m.tool_calls[0].id for m in loop.messages if m.tool_calls]
        self.assertEqual(len(set(ids)), 3)
        # rounds 1 and 2 evicted, round 3 attached
        evicted = "[image evicted from context: /tmp/img{}.png (image/png, 1 bytes)]"
        self.assertEqual(loop.messages[2].content, evicted.format(0))
        self.assertEqual(loop.messages[4].content, evicted.format(1))
        self.assertEqual(loop.messages[6].content, "[image: /tmp/img2.png (image/png, 1 bytes)]")
        for i, count in ((1, 0), (3, 0), (5, 1)):
            tc = loop.messages[i].tool_calls[0]
            self.assertEqual(tc.image_count, count)
            self.assertEqual(tc.result, loop.messages[i + 1].content)

    def test_eviction_replaces_rather_than_mutates_shared_messages(self):
        """Eviction replaces messages: shared history objects stay untouched."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read(i):
            return ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a"}')

        def execute(name, args, call_id=None):
            return ToolResult(
                f"[image: /tmp/{call_id}.png (image/png, 1 bytes)]", [ImagePart(data=b"x")]
            )

        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 1):
            _, first = self._image_round([read(1)], execute)
            shared = list(first.messages)
            shared_tool, shared_call = shared[2], shared[1].tool_calls[0]
            session = RecordingSession()
            session.tools_enabled = False
            session.supports_image_input = True
            session.client.script = [("", [read(2)]), "done"]
            session.execute_tool = execute
            second = AgentLoop(session, messages=[*shared, Message(role="user", content="more")])
            self.assertEqual(second.run(), "done")
        self.assertIn("[image evicted from context:", second.messages[2].content)
        self.assertEqual(second.messages[1].tool_calls[0].image_count, 0)
        # shared objects untouched
        self.assertEqual(shared_tool.content, "[image: /tmp/1.png (image/png, 1 bytes)]")
        self.assertEqual(shared_call.image_count, 1)
        self.assertEqual(shared_call.result, shared_tool.content)

    def test_eviction_leaves_imageless_calls_of_the_round_alone(self):
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read(i):
            return ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a"}')

        def execute(name, args, call_id=None):
            if call_id == "2":
                return "[image: image/png, 1 bytes] quoted by a text tool"
            return ToolResult("[image: image/png, 1 bytes]", [ImagePart(data=b"x")])

        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 1):
            _, loop = self._image_round(
                [read(1), read(2)], execute, script_tail=(("", [read(3)]), "done")
            )
        self.assertIn("evicted", loop.messages[2].content)
        self.assertEqual(
            loop.messages[3].content, "[image: image/png, 1 bytes] quoted by a text tool"
        )
        first, second = loop.messages[1].tool_calls
        self.assertEqual((first.image_count, second.image_count), (0, 0))
        self.assertEqual(second.result, loop.messages[3].content)

    def test_unsent_image_placeholder_is_relabelled_at_delivery(self):
        """An image dropped by the round budget is never called evicted."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read(i):
            return ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a"}')

        def execute(name, args, call_id=None):
            if call_id == "1":
                text = "[image: image/png, 1 bytes]\n[image: image/png, 2 bytes]"
                return ToolResult(text, [ImagePart(data=b"x"), ImagePart(data=b"yy")])
            return ToolResult("[image: image/png, 1 bytes]", [ImagePart(data=b"z")])

        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 1):
            _, loop = self._image_round([read(1)], execute, script_tail=(("", [read(2)]), "done"))
        self.assertEqual(
            loop.messages[2].content,
            "[image evicted from context: image/png, 1 bytes]\n"
            "[image not shown: image/png, 2 bytes]\n"
            "[1 image not shown: per-round image limit reached]",
        )

    def test_text_only_model_placeholder_is_relabelled(self):
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import ToolResult

        _, loop = self._image_round(
            [ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a"}')],
            lambda n, a, call_id=None: ToolResult(
                "[image: image/png, 1 bytes]", [ImagePart(data=b"x")]
            ),
            vision=False,
        )
        self.assertTrue(
            loop.messages[2].content.startswith("[image not shown: image/png, 1 bytes]")
        )

    def test_cancel_after_last_result_drops_media(self):
        """A cancel landing after the last result but before the flush
        must not append the media message."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.core.tool_runner import is_injected_media_message
        from python_agent_harness.tools.base import ToolResult

        session = RecordingSession()
        session.supports_image_input = True
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        loop.pending = [ToolCall(id="1", name="Read", arguments="{}")]
        loop.info["tool_result"] = {"1": ToolResult("r1", [ImagePart(data=b"x")])}
        orig = AgentLoop._deliver_tool_result

        def deliver_then_cancel(self_, p, result):
            orig(self_, p, result)
            session.cancel()

        with mock.patch.object(AgentLoop, "_deliver_tool_result", deliver_then_cancel):
            loop._deliver_results()
        self.assertFalse(any(is_injected_media_message(m) for m in loop.messages))
        self.assertEqual(loop._tool_runner._round_media, [])

    def test_hook_feedback_keeps_media(self):
        """tool.after feedback is appended: the images still belong to the result."""
        from python_agent_harness.core.tool_runner import is_injected_media_message

        loop, call = self._deliver_media_with_hook(lambda *a: f"{a[-1]}\n\n[feedback]")
        self.assertTrue(is_injected_media_message(loop.messages[-1]))
        self.assertEqual(call.image_count, 1)

    def test_hook_rewritten_result_drops_media(self):
        """A hook that replaces the result (redact/block) must not let the
        original images through — and the model is told they were dropped."""
        from python_agent_harness.core.tool_runner import is_injected_media_message

        loop, call = self._deliver_media_with_hook(lambda *a: "Error: redacted")
        self.assertEqual(
            loop.messages[-1].content,
            "Error: redacted\n[1 image not shown: result rewritten by a tool.after hook]",
        )
        self.assertFalse(any(is_injected_media_message(m) for m in loop.messages))
        self.assertEqual(call.image_count, 0)

    def test_compaction_skips_tool_media_and_eviction_note(self):
        """Auto-compaction neither summarizes the eviction note nor replays
        it as a user prompt; the data URL never becomes text."""
        from python_agent_harness.core import context_manager
        from python_agent_harness.core.models import ImagePart, TextPart

        session = RecordingSession()
        url = "data:image/png;base64," + "A" * 64
        loop = AgentLoop(session, messages=[Message(role="user", content="real request")])
        loop.messages.append(
            Message(
                role="user",
                injected=True,
                content=[
                    TextPart(text="[2 images from earlier tool results removed]"),
                    ImagePart(url=url),
                ],
            )
        )
        seen = {}

        def summary(client, conversation, cancel_check=None):
            seen["conversation"] = conversation
            return "SUMMARY"

        with mock.patch.object(context_manager, "compact_summary", summary):
            self.assertTrue(loop._context_manager.compact())
        self.assertNotIn("removed", seen["conversation"])
        texts = [m.text() for m in loop.messages]
        self.assertFalse(any("removed" in t or "base64" in t for t in texts), texts)
        self.assertTrue(any("real request" in t for t in texts))

    def test_hook_feedback_without_newline_counts_as_rewrite(self):
        loop, _ = self._deliver_media_with_hook(lambda *a: f"{a[-1]} [lint ok]")
        self.assertIn("not shown: result rewritten by a tool.after hook", loop.messages[-1].content)

    def test_eviction_notifies_and_tui_round_start_follows(self):
        """Evicting an earlier run's media shifts the shared history: the
        runner notifies, and the TUI re-anchors the live panel on the
        current prompt (its own row must not drop out)."""
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.session import config as cfg
        from python_agent_harness.tools.base import ToolResult

        def read(i):
            return ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a"}')

        def execute(name, args, call_id=None):
            return ToolResult(f"r{call_id}", [ImagePart(data=b"x"), ImagePart(data=b"y")])

        session = RecordingSession()
        session.tools_enabled = False
        session.supports_image_input = True
        session.execute_tool = execute
        events = []
        session.notify_fn = lambda kind, data=None: events.append((kind, data))
        with mock.patch.object(cfg, "TOOL_IMAGE_MAX_COUNT", 3):
            session.client.script = [("", [read(1)]), "first"]
            loop = AgentLoop(session, messages=[Message(role="user", content="one")])
            self.assertEqual(loop.run(), "first")
            history = list(loop.messages)
            round_start = len(history)  # what the TUI records at run start
            self.assertNotIn(("media_evicted", 2), events)
            session.client.script = [("", [read(2)]), "second"]
            prompt = Message(role="user", content="two")
            loop = AgentLoop(session, messages=[*history, prompt])
            self.assertEqual(loop.run(), "second")
        self.assertIn(("media_evicted", 2), events)
        # the stale index now skips the current prompt; the recomputed one does not
        msgs = session.last_messages
        self.assertNotIn(prompt, msgs[round_start:])
        from python_agent_harness.tui.core import _last_prompt_index

        self.assertIs(msgs[_last_prompt_index(msgs)], prompt)


class TestImagePlaceholders(unittest.TestCase):
    """The placeholder relabelling helpers in tool_runner."""

    def test_exact_formats_only(self):
        from python_agent_harness.core.tool_runner import _relabel_placeholders

        cases = {
            # Read, path with "]" and "("
            "[image: /p/[a] (1).png (image/png, 21 KB)]": "[X /p/[a] (1).png (image/png, 21 KB)]",
            # MCP
            "a [image: image/jpeg, 5 bytes] b": "a [X image/jpeg, 5 bytes] b",
            # look-alikes
            "[image: see below]": "[image: see below]",
            "[image omitted: mimeType=image/png, tool reported an error]": (
                "[image omitted: mimeType=image/png, tool reported an error]"
            ),
        }
        for text, want in cases.items():
            with self.subTest(text):
                self.assertEqual(_relabel_placeholders(text, "X"), want)

    def test_sent_mask(self):
        from python_agent_harness.core.tool_runner import _relabel_placeholders

        text = "[image: image/png, 1 bytes] [image: image/png, 2 bytes]"
        self.assertEqual(
            _relabel_placeholders(text, "X", [True, False]),
            "[image: image/png, 1 bytes] [X image/png, 2 bytes]",
        )
        # not one-to-one: kept
        self.assertEqual(_relabel_placeholders(text, "X", [False]), text)

    def test_mark_evicted_round_without_preceding_round_is_noop(self):
        from python_agent_harness.core.tool_runner import _mark_evicted_round

        msgs = [Message(role="user", content="go"), Message(role="user", content=[])]
        before = list(msgs)
        _mark_evicted_round(msgs, 1)
        self.assertEqual([id(m) for m in msgs], [id(m) for m in before])


class TestParallelReadonly(unittest.TestCase):
    """When every call in a round is readonly (Read, Glob, Grep, Skill),
    the runner dispatches them concurrently via a thread pool: peak
    concurrency equals the call count, wall time is roughly the slowest
    tool (not the serial sum), and results are still delivered in
    original call order."""

    def test_all_readonly_round_runs_in_parallel(self):
        """Three readonly tools (Read, Grep, Glob) with staggered
        durations run concurrently: peak concurrency is 3, wall time
        is ~max(0.5, 0.1, 0.2)=0.5s (not the 0.8s serial sum), and
        results are delivered in original call order."""
        session = StaggeredSession({"Read": 0.5, "Grep": 0.1, "Glob": 0.2})
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [
                    ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}'),
                    ToolCall(id="2", name="Grep", arguments='{"regex": "x", "path": "/tmp"}'),
                    ToolCall(id="3", name="Glob", arguments='{"pattern": "*.py"}'),
                ],
            ),
            "done",
        ]
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        start = time.monotonic()
        result = loop.run()
        elapsed = time.monotonic() - start
        self.assertEqual(result, "done")
        self.assertEqual(session.max_active, 3)
        self.assertLess(elapsed, 0.8)
        self.assertGreaterEqual(elapsed, 0.45)
        self.assertEqual(
            [m.tool_call_id for m in loop.messages if m.role == "tool"],
            ["1", "2", "3"],
        )
        by_id = {m.tool_call_id: m.text() for m in loop.messages if m.role == "tool"}
        self.assertEqual(by_id["1"], "result of Read")
        self.assertEqual(by_id["2"], "result of Grep")
        self.assertEqual(by_id["3"], "result of Glob")

    def test_mixed_round_stays_sequential(self):
        """A round with any non-readonly tool (Bash) falls back to
        sequential dispatch: peak concurrency is 1, wall time is the
        serial sum."""
        session = StaggeredSession({"Read": 0.3, "Bash": 0.2, "Grep": 0.1})
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [
                    ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}'),
                    ToolCall(id="2", name="Bash", arguments='{"command": "echo hi"}'),
                    ToolCall(id="3", name="Grep", arguments='{"regex": "x", "path": "/tmp"}'),
                ],
            ),
            "done",
        ]
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        start = time.monotonic()
        result = loop.run()
        elapsed = time.monotonic() - start
        self.assertEqual(result, "done")
        self.assertEqual(session.max_active, 1)
        self.assertGreaterEqual(elapsed, 0.55)

    def test_single_readonly_tool_runs(self):
        """A single readonly tool still works (no parallelism needed,
        but the code path must handle len(calls)==1)."""
        session = StaggeredSession({"Read": 0.1})
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}')],
            ),
            "done",
        ]
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        result = loop.run()
        self.assertEqual(result, "done")
        self.assertEqual(session.max_active, 1)
        by_id = {m.tool_call_id: m.text() for m in loop.messages if m.role == "tool"}
        self.assertEqual(by_id["1"], "result of Read")

    def test_readonly_round_cancel_before_start(self):
        """Ctrl-C before a readonly round starts must skip all tools."""
        session = StaggeredSession({"Read": 0.1, "Grep": 0.1})
        session.tools_enabled = False
        session.cancel()
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        loop.pending = [
            ToolCall(id="1", name="Read", arguments='{"path": "/tmp/a.py"}'),
            ToolCall(id="2", name="Grep", arguments='{"regex": "x", "path": "/tmp"}'),
        ]
        loop._run_tool_round()
        self.assertEqual(session.max_active, 0)
        self.assertFalse(any(m.role == "tool" for m in loop.messages))

    def test_large_readonly_round_caps_concurrency(self):
        """A readonly round larger than MAX_PARALLEL_READONLY must not
        spawn one thread per call: peak concurrency is capped, yet
        every call still runs and results are delivered in order."""
        from python_agent_harness.core.tool_runner import MAX_PARALLEL_READONLY

        n = MAX_PARALLEL_READONLY + 4
        session = ParallelToolSession(duration=0.1)
        session.tools_enabled = False
        session.client.script = [
            (
                "",
                [
                    ToolCall(id=str(i), name="Read", arguments='{"path": "/tmp/a.py"}')
                    for i in range(n)
                ],
            ),
            "done",
        ]
        loop = AgentLoop(session, messages=[Message(role="user", content="go")])
        result = loop.run()
        self.assertEqual(result, "done")
        # every call ran, but never more than the cap at once
        self.assertEqual(session.executed_count, n)
        self.assertEqual(session.max_active, MAX_PARALLEL_READONLY)
        # results delivered in original call order
        self.assertEqual(
            [m.tool_call_id for m in loop.messages if m.role == "tool"],
            [str(i) for i in range(n)],
        )
