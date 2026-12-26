"""Tests for the remaining tool modules: base (ToolContext/Registry),
Question, PlanExit, Skill, TodoWrite, Bash internals, and AgentTool.

These tools are normally exercised end-to-end through Session
integration tests; this file drives them directly through their
injection points (session callbacks) so the interactive/async paths and
error containment boundaries are covered.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from python_agent_harness.tools.agent_tool import AgentTool
from python_agent_harness.tools.base import (
    PendingToolResult,
    Registry,
    Tool,
    ToolContext,
    ToolRuntime,
)
from python_agent_harness.tools.planexit import PlanExit
from python_agent_harness.tools.question import Question
from python_agent_harness.tools.skill import Skill
from python_agent_harness.tools.todo import TodoWrite
from tests.support import session_sandbox  # noqa: F401,E402  (side-effect: redirect SESSION_DIR)


def _platform_bash() -> type:
    """The Bash tool class the registry uses on this platform."""
    from python_agent_harness.tools.bash import Bash
    from python_agent_harness.tools.bash_win import BashWin

    return BashWin if sys.platform == "win32" else Bash


class FakeSession:
    """Session double satisfying the ToolContext callback protocol."""

    def __init__(self) -> None:
        self.project_dir = "/tmp"
        self.config_path: str | None = None
        self.received_todos: list[dict] = []
        self._cancel = threading.Event()

    def ask_questions(self, questions: list[dict]) -> str:
        return "answer"

    def record_diff(self, diff_text: str) -> None:
        pass

    def update_todos(self, todos: list[dict]) -> None:
        self.received_todos = todos

    def find_skill(self, name: str) -> str | None:
        return None

    def run_subagent(self, description: str, prompt: str) -> str:
        return f"ran {description}"

    def plan_exit(self) -> str:
        return "approved"

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel


# static conformance: the FakeSession double must satisfy the same
# ToolRuntime interface the real Session does, so these tests exercise
# the genuine ToolContext surface rather than an ad-hoc shape.
_fake_session_is_tool_runtime: ToolRuntime = FakeSession()


class TestToolContext(unittest.TestCase):
    """Proxy-to-session and default no-op behavior of ToolContext."""

    def test_cwd_defaults_dot(self):
        self.assertEqual(ToolContext().cwd, ".")

    def test_cwd_uses_session_project_dir(self):
        self.assertEqual(ToolContext(FakeSession()).cwd, "/tmp")

    def test_ask_questions_proxies_to_session(self):
        sess = FakeSession()
        sess.ask_questions = lambda qs: "picked A"
        self.assertEqual(ToolContext(sess).ask_questions([{"question": "q"}]), "picked A")

    def test_ask_questions_defaults_unanswered(self):
        self.assertEqual(ToolContext().ask_questions([{"question": "q"}]), "Unanswered")

    def test_update_todos_proxies_to_session(self):
        sess = FakeSession()
        todos = [{"content": "a", "status": "pending"}]
        ToolContext(sess).update_todos(todos)
        self.assertEqual(sess.received_todos, todos)

    def test_find_skill_proxies_to_session(self):
        sess = FakeSession()
        sess.find_skill = lambda name: "/skills/x.md"
        self.assertEqual(ToolContext(sess).find_skill("x"), "/skills/x.md")

    def test_find_skill_defaults_none(self):
        self.assertIsNone(ToolContext().find_skill("x"))

    def test_run_subagent_defaults_to_error(self):
        out = ToolContext().run_subagent("do it", "p")
        self.assertIn("no session", out)
        self.assertIn("do it", out)

    def test_plan_exit_proxies_to_session(self):
        sess = FakeSession()
        sess.plan_exit = lambda: "switched"
        self.assertEqual(ToolContext(sess).plan_exit(), "switched")

    def test_plan_exit_defaults_not_in_plan_mode(self):
        self.assertIn("Not in plan mode", ToolContext().plan_exit())

    def test_cancel_event_proxies_to_session(self):
        sess = FakeSession()
        self.assertIs(ToolContext(sess).cancel_event, sess._cancel)

    def test_cancel_event_defaults_none(self):
        self.assertIsNone(ToolContext().cancel_event)

    def test_config_path_defaults_none(self):
        self.assertIsNone(ToolContext().config_path)

    def test_config_path_proxies_to_session(self):
        sess = FakeSession()
        sess.config_path = "/tmp/my-config.json"
        self.assertEqual(ToolContext(sess).config_path, "/tmp/my-config.json")


class TestRegistry(unittest.TestCase):
    """Registry lifecycle and error wrapping."""

    def test_register_get_unregister(self):
        reg = Registry()
        tool = TodoWrite()
        reg.register(tool)
        self.assertIs(reg.get("TodoWrite"), tool)
        reg.unregister("TodoWrite")
        self.assertIsNone(reg.get("TodoWrite"))
        reg.unregister("TodoWrite")  # idempotent: must not raise

    def test_specs_names_filter(self):
        reg = Registry()
        reg.register(TodoWrite())
        reg.register(AgentTool())
        specs = reg.specs(["TodoWrite"])
        self.assertEqual([s.name for s in specs], ["TodoWrite"])

    def test_execute_unknown_tool(self):
        out = Registry().execute("Nope", {}, ToolContext())
        self.assertEqual(out, "Error: unknown tool 'Nope'")

    def test_execute_wraps_tool_exception(self):
        class Boom(TodoWrite):
            def run(self, args, ctx):
                raise RuntimeError("boom")

        reg = Registry()
        reg.register(Boom())
        out = reg.execute("TodoWrite", {}, ToolContext())
        self.assertIn("Error: tool TodoWrite failed", out)


class TestQuestionTool(unittest.TestCase):
    """Question sync contract (mirrors gptel's non-``:async t``
    Question tool): run() blocks and returns the answers as a plain
    string — it executes one at a time, in call order."""

    def test_list_questions_delivers_answer(self):
        sess = FakeSession()
        sess.ask_questions = lambda qs: "42"
        result = Question().run({"questions": [{"question": "q1"}]}, ToolContext(sess))
        self.assertEqual(result, "42")

    def test_dict_wrapped_questions_without_session(self):
        result = Question().run({"questions": {"questions": [{"question": "q"}]}}, ToolContext())
        self.assertEqual(result, "Unanswered")

    def test_invalid_questions_returns_error(self):
        result = Question().run({"questions": "nope"}, ToolContext())
        self.assertEqual(result, "Error: questions must be an array")

    def test_ask_questions_exception_contained(self):
        def boom(qs):
            raise RuntimeError("ui broke")

        sess = FakeSession()
        sess.ask_questions = boom
        result = Question().run({"questions": [{"question": "q"}]}, ToolContext(sess))
        self.assertIn("Error: Question failed", result)


class TestPlanExitTool(unittest.TestCase):
    """PlanExit sync contract (mirrors gptel's non-``:async t``
    PlanExit tool): run() blocks and returns the outcome as a plain
    string; failures contained as error strings."""

    def test_plan_exit_success(self):
        sess = FakeSession()
        sess.plan_exit = lambda: "approved"
        result = PlanExit().run({}, ToolContext(sess))
        self.assertEqual(result, "approved")

    def test_plan_exit_without_session(self):
        result = PlanExit().run({}, ToolContext())
        self.assertEqual(
            result,
            "Not in plan mode; PlanExit has no effect.  Continue as normal.",
        )

    def test_plan_exit_exception_contained(self):
        def boom():
            raise RuntimeError("no")

        sess = FakeSession()
        sess.plan_exit = boom
        result = PlanExit().run({}, ToolContext(sess))
        self.assertIn("Error: PlanExit failed", result)


class TestSkillTool(unittest.TestCase):
    """Skill load: not-found error and content loading from disk."""

    def test_skill_not_found(self):
        out = Skill().run({"skill": "nope"}, ToolContext())
        self.assertIn("skill 'nope' not found", out)

    def test_skill_found_reads_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "skill.md")
            with open(p, "w") as f:
                f.write("instructions")
            sess = FakeSession()
            sess.find_skill = lambda name: p
            out = Skill().run({"skill": "my-skill"}, ToolContext(sess))
            self.assertEqual(out, "[Skill: my-skill]\n\ninstructions")


class TestTodoWriteTool(unittest.TestCase):
    """TodoWrite updates the session and returns the JSON payload."""

    def test_updates_todos_and_returns_json(self):
        sess = FakeSession()
        todos = [
            {"content": "a", "status": "pending"},
            {"content": "b", "status": "in_progress"},
        ]
        out = TodoWrite().run({"todos": todos}, ToolContext(sess))
        self.assertEqual(sess.received_todos, todos)
        parsed = json.loads(out)
        self.assertEqual(parsed["count"], 2)
        self.assertEqual(parsed["todos"], todos)

    def test_missing_todos_defaults_empty(self):
        out = TodoWrite().run({}, ToolContext())
        parsed = json.loads(out)
        self.assertEqual(parsed["todos"], [])
        self.assertEqual(parsed["count"], 0)


class TestAgentTool(unittest.TestCase):
    """Agent async contract: sub-agent result delivered from a
    background thread; failures contained as error strings."""

    def test_empty_prompt_rejected(self):
        out = AgentTool().run({"prompt": ""}, ToolContext())
        self.assertEqual(out, "Error: prompt must not be empty")

    def test_run_subagent_delivers_result(self):
        sess = FakeSession()
        sess.run_subagent = lambda d, p: f"result for {d}"
        result = AgentTool().run(
            {"description": "do it", "prompt": "work"},
            ToolContext(sess),
        )
        self.assertIsInstance(result, PendingToolResult)
        self.assertEqual(result.wait(), "result for do it")

    def test_run_subagent_without_session(self):
        result = AgentTool().run({"prompt": "p"}, ToolContext())
        self.assertIn("unexpected response — no session", result.wait())

    def test_agent_tool_contained_subagent_exception(self):
        def boom(d, p):
            raise RuntimeError("subagent crashed")

        sess = FakeSession()
        sess.run_subagent = boom
        result = AgentTool().run({"description": "task", "prompt": "p"}, ToolContext(sess))
        self.assertIn("Error: Task 'task' failed", result.wait())


@unittest.skipIf(sys.platform == "win32", "process-group kill is POSIX-only")
class TestBashInternals(unittest.TestCase):
    """Bash process-group kill, bounded output collection, and
    read-failure containment."""

    def test_kill_pgid_swallows_process_lookup_error(self):
        from python_agent_harness.tools.bash import _kill_pgid

        with mock.patch("os.killpg", side_effect=ProcessLookupError):
            _kill_pgid(1234)  # must not raise

    def test_kill_pgid_swallows_kill_failure(self):
        from python_agent_harness.tools.bash import _kill_pgid

        with mock.patch("os.killpg", side_effect=PermissionError):
            _kill_pgid(1234)  # must not raise

    def test_kill_pgid_kills_stored_group_id(self):
        from python_agent_harness.tools.bash import _kill_pgid

        with mock.patch("os.killpg") as killpg:
            _kill_pgid(42)
        killpg.assert_called_once_with(42, 9)  # SIGKILL, no getpgid

    def test_read_failure_delivered_as_error(self):
        from python_agent_harness.tools.bash import Bash

        fake = mock.Mock()
        fake.stdout = mock.Mock()
        fake.stdout.fileno.side_effect = RuntimeError("pipe broke")
        with mock.patch("python_agent_harness.tools.bash.subprocess.Popen", return_value=fake):
            result = Bash().run({"command": "echo hi"}, ToolContext())
        self.assertIsInstance(result, PendingToolResult)
        self.assertIn("Error: Bash failed", result.wait())

    def test_popen_gets_devnull_stdin(self):
        """Bash must not inherit the harness's stdin: commands that read
        stdin would steal keystrokes from the TUI."""
        import subprocess

        from python_agent_harness.tools.bash import Bash

        r_fd, w_fd = os.pipe()
        fake = mock.Mock()
        fake.pid = 4242
        fake.stdout = os.fdopen(r_fd, "rb", buffering=0)
        fake.poll.return_value = None
        fake.wait.return_value = 0
        with mock.patch(
            "python_agent_harness.tools.bash.subprocess.Popen", return_value=fake
        ) as popen:
            result = Bash().run({"command": "echo hi"}, ToolContext())
        os.close(w_fd)  # EOF: the collector breaks out promptly
        result.wait()
        kwargs = popen.call_args.kwargs
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertIs(kwargs["stdout"], subprocess.PIPE)
        self.assertIs(kwargs["stderr"], subprocess.STDOUT)

    def test_large_output_truncated_and_bounded(self):
        """A >20 KB output is truncated to head + tail and the delivered
        string stays within the cap (the old code could deliver more
        than the input when a single line exceeded the cap)."""
        from python_agent_harness.tools.bash import _MAX_OUTPUT, Bash

        result = Bash().run({"command": "seq 1 10000"}, ToolContext())
        out = result.wait()
        self.assertIn("[truncated", out)
        self.assertLess(len(out), _MAX_OUTPUT + 300)
        self.assertTrue(out.startswith("1\n2\n"))  # head kept
        self.assertTrue(out.endswith("9999\n10000\nExit code: 0"))  # tail kept + exit code

    def test_single_giant_line_truncated(self):
        """A single line far beyond the cap must not blow the delivered
        size (the old code kept the whole line in the tail)."""
        from python_agent_harness.tools.bash import _MAX_OUTPUT, Bash

        result = Bash().run(
            {"command": f"{sys.executable} -c \"print('a' * 100000)\""}, ToolContext()
        )
        out = result.wait()
        self.assertIn("[truncated", out)
        self.assertLess(len(out), _MAX_OUTPUT + 300)
        self.assertTrue(out.startswith("a" * 100))

    def test_detached_child_holding_pipe_does_not_wedge(self):
        """A daemonized child that keeps the stdout pipe open after the
        shell exits must not block delivery: the collector stops reading
        shortly after the process exits instead of waiting for EOF."""
        from python_agent_harness.tools.bash import Bash

        result = Bash().run({"command": "sleep 2 & echo done"}, ToolContext())
        start = time.monotonic()
        out = result.wait()
        elapsed = time.monotonic() - start
        self.assertEqual(out, "done\nExit code: 0")
        self.assertLess(elapsed, 5)

    def test_cancel_preset_skips_spawn(self):
        """If Ctrl-C is already pending, Bash must not spawn a process
        that would be killed moments later — it returns the cancelled
        error synchronously instead."""
        from python_agent_harness.tools.bash import Bash

        sess = FakeSession()
        sess._cancel.set()
        result = Bash().run({"command": "sleep 30"}, ToolContext(sess))
        self.assertIsInstance(result, str)
        self.assertEqual(result, "Error: Bash command cancelled.")

    def test_cancel_actually_kills_process_group(self):
        """Cancel must leave no orphan behind: the deliverer kills the
        process group itself (no watcher race), so the shell and its
        children die and are reaped."""
        from python_agent_harness.tools.bash import Bash

        with tempfile.TemporaryDirectory(prefix="pah-kill-") as d:
            pidfile = os.path.join(d, "pid")
            sess = FakeSession()
            result = Bash().run({"command": f"echo $$ > {pidfile}; sleep 30"}, ToolContext(sess))
            deadline = time.monotonic() + 3
            while not os.path.exists(pidfile) and time.monotonic() < deadline:
                time.sleep(0.05)
            with open(pidfile) as f:
                pgid = int(f.read().strip())
            sess._cancel.set()
            self.assertIn("cancelled", result.wait())
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    os.kill(pgid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                self.fail("process group survived cancel")

    def test_silence_timeout_kills_and_reports(self):
        """A command silent for the silence budget is killed (SIGTERM ->
        SIGKILL), reported as timed out, and leaves no orphan behind."""
        from python_agent_harness.tools import bash as bash_mod
        from python_agent_harness.tools.bash import Bash

        with tempfile.TemporaryDirectory(prefix="pah-timeout-") as d:
            pidfile = os.path.join(d, "pid")
            sess = FakeSession()
            with mock.patch.object(bash_mod, "BASH_TIMEOUT_SILENCE", 0.5):
                result = Bash().run(
                    {"command": f"echo $$ > {pidfile}; sleep 30"}, ToolContext(sess)
                )
                deadline = time.monotonic() + 3
                while not os.path.exists(pidfile) and time.monotonic() < deadline:
                    time.sleep(0.05)
                with open(pidfile) as f:
                    pgid = int(f.read().strip())
                start = time.monotonic()
                out = result.wait()
            self.assertIn("timed out", out)
            self.assertIn("no output for", out)
            self.assertLess(time.monotonic() - start, 8)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    os.kill(pgid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                self.fail("process group survived silence timeout")

    def test_silence_timeout_activity_resets_timer(self):
        """A command that keeps printing must NOT be killed: the silence
        timer resets on every chunk (the long-build scenario)."""
        from python_agent_harness.tools import bash as bash_mod
        from python_agent_harness.tools.bash import Bash

        sess = FakeSession()
        # startup and reader stalls count as silence; the ~3 s run must exceed the timeout
        with mock.patch.object(bash_mod, "BASH_TIMEOUT_SILENCE", 1.5):
            result = Bash().run(
                {
                    "command": (
                        f'{sys.executable} -c "import sys,time; '
                        '[print(i, flush=True) or time.sleep(0.05) for i in range(60)]"'
                    )
                },
                ToolContext(sess),
            )
            out = result.wait()
        self.assertNotIn("timed out", out)
        self.assertIn("Exit code: 0", out)
        self.assertIn("59", out)  # full output delivered

    def test_max_timeout_cap_fires_despite_output(self):
        """BASH_TIMEOUT_MAX is an absolute ceiling: it fires even while
        output is flowing."""
        from python_agent_harness.tools import bash as bash_mod
        from python_agent_harness.tools.bash import Bash

        sess = FakeSession()
        with (
            mock.patch.object(bash_mod, "BASH_TIMEOUT_SILENCE", None),
            mock.patch.object(bash_mod, "BASH_TIMEOUT_MAX", 1.0),
        ):
            result = Bash().run(
                {
                    "command": (
                        f'{sys.executable} -c "import sys,time; '
                        '[print(i, flush=True) or time.sleep(0.1) for i in range(300)]"'
                    )
                },
                ToolContext(sess),
            )
            start = time.monotonic()
            out = result.wait()
        self.assertIn("timed out", out)
        self.assertIn("maximum", out)
        self.assertLess(time.monotonic() - start, 8)

    def test_exit_code_reported(self):
        """Normal completion appends the exit code; it survives
        truncation (always the last line of the kept tail)."""
        from python_agent_harness.tools.bash import Bash

        self.assertTrue(
            Bash().run({"command": "true"}, ToolContext()).wait().endswith("Exit code: 0")
        )
        self.assertTrue(
            Bash().run({"command": "exit 3"}, ToolContext()).wait().endswith("Exit code: 3")
        )
        out = Bash().run({"command": "seq 1 100000; exit 7"}, ToolContext()).wait()
        self.assertIn("[truncated", out)
        self.assertTrue(out.endswith("Exit code: 7"))


class TestBashEnvScrubbing(unittest.TestCase):
    """Bash commands must not inherit credentials from the harness env."""

    # values are unique markers so a leak is unambiguous in `env` output
    SECRETS = {
        "OPENAI_API_KEY": "leak-marker-00",
        "OPENAI_SUBAGENT_API_KEY": "leak-marker-01",
        "AWS_SECRET_ACCESS_KEY": "leak-marker-02",
        "AWS_SESSION_TOKEN": "leak-marker-03",
        "GH_TOKEN": "leak-marker-04",
        "DB_PASSWORD": "leak-marker-05",
        "MY_SERVICE_PASS": "leak-marker-06",
        "GITHUB_PAT": "leak-marker-07",
        "STRIPE_SECRET": "leak-marker-08",
        "SIGNING_PRIVATE_KEY": "leak-marker-09",
        "GOOGLE_APPLICATION_CREDENTIALS": "leak-marker-10",
        "lowercase_api_key": "leak-marker-11",
    }
    KEPT = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/home/u",
        "PWD": "/proj",
        "OLDPWD": "/",
        "SSH_AUTH_SOCK": "/tmp/agent.sock",
        "XAUTHORITY": "/home/u/.Xauthority",
        "TOKENIZERS_PARALLELISM": "false",
        "AWS_REGION": "eu-north-1",
        "VIRTUAL_ENV": "/proj/venv",
    }

    def test_secret_names_removed_others_kept(self):
        from python_agent_harness.tools.bash import scrubbed_env

        env = scrubbed_env({**self.SECRETS, **self.KEPT})
        self.assertEqual(env, self.KEPT)

    def test_passthrough_is_case_insensitive_opt_in(self):
        from python_agent_harness.tools.bash import scrubbed_env

        env = scrubbed_env({**self.SECRETS, **self.KEPT}, passthrough={"gh_token"})
        self.assertEqual(env["GH_TOKEN"], self.SECRETS["GH_TOKEN"])
        self.assertNotIn("OPENAI_API_KEY", env)

    def test_existing_path_values_are_kept(self):
        """A secret-looking NAME holding an existing absolute path is a
        pointer to a credentials file (which stays readable anyway), so
        it is kept; tools like gcloud/aws keep finding their creds."""
        from python_agent_harness.tools.bash import scrubbed_env

        with tempfile.TemporaryDirectory() as d:
            creds = os.path.join(d, "sa.json")
            with open(creds, "w") as f:
                f.write("{}")
            env = scrubbed_env(
                {
                    "GOOGLE_APPLICATION_CREDENTIALS": creds,
                    "AWS_SHARED_CREDENTIALS_FILE": creds,
                    "PASSWORD_STORE_DIR": d,
                    # not kept: relative, missing, or not a path at all
                    "RELATIVE_SECRET": "sa.json",
                    "MISSING_CREDENTIALS": os.path.join(d, "nope.json"),
                    "PATH_LIKE_TOKEN": "/x" + "a" * 5000,  # overlong: exists() is False
                    "NUL_TOKEN": "/tmp\x00x",
                }
            )
        self.assertEqual(
            set(env),
            {"GOOGLE_APPLICATION_CREDENTIALS", "AWS_SHARED_CREDENTIALS_FILE", "PASSWORD_STORE_DIR"},
        )

    def test_home_relative_path_values_are_kept(self):
        from python_agent_harness.tools.bash import scrubbed_env

        with tempfile.TemporaryDirectory() as home:
            os.makedirs(os.path.join(home, ".aws"))
            with open(os.path.join(home, ".aws", "credentials"), "w") as f:
                f.write("")
            # Windows' expanduser() reads USERPROFILE, POSIX reads HOME
            with mock.patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}):
                env = scrubbed_env(
                    {
                        "AWS_SHARED_CREDENTIALS_FILE": "~/.aws/credentials",
                        "MISSING_CREDENTIALS": "~/.aws/nope",
                    }
                )
        self.assertEqual(env, {"AWS_SHARED_CREDENTIALS_FILE": "~/.aws/credentials"})

    def test_hung_path_check_does_not_stall_and_strips(self):
        """A stat that never returns (hung NFS/AFS mount) is abandoned
        after the budget; the unconfirmed value is stripped."""
        from python_agent_harness.tools import bash as bash_mod

        release = threading.Event()
        real_exists = os.path.exists

        def hanging_exists(path):
            if str(path).startswith("/hung/"):
                release.wait(10)
                return True
            return real_exists(path)

        try:
            with mock.patch.object(bash_mod.os.path, "exists", hanging_exists):
                start = time.monotonic()
                env = bash_mod.scrubbed_env(
                    {"NFS_CREDENTIALS": "/hung/creds", "PLAIN": "x"}, passthrough=()
                )
                elapsed = time.monotonic() - start
        finally:
            release.set()  # let the abandoned daemon thread finish
        self.assertLess(elapsed, bash_mod._PATH_CHECK_TIMEOUT + 1.0)
        self.assertEqual(env, {"PLAIN": "x"})

    def test_public_keys_and_flag_values_are_not_secrets(self):
        from python_agent_harness.tools.bash import is_secret_env_name, scrubbed_env

        self.assertFalse(is_secret_env_name("JWT_PUBLIC_KEY"))
        self.assertFalse(is_secret_env_name("deploy_pubkey"))
        self.assertTrue(is_secret_env_name("SIGNING_PRIVATE_KEY"))
        env = scrubbed_env(
            {
                "JWT_PUBLIC_KEY": "-----BEGIN PUBLIC KEY-----",
                "HF_HUB_DISABLE_TOKEN": "1",
                "USE_SECRET_STORE": " True ",
                "EMPTY_TOKEN": "",
                "GH_TOKEN": "leak-marker-real",
            }
        )
        self.assertEqual(
            set(env), {"JWT_PUBLIC_KEY", "HF_HUB_DISABLE_TOKEN", "USE_SECRET_STORE", "EMPTY_TOKEN"}
        )

    def test_original_variable_order_is_kept(self):
        from python_agent_harness.tools.bash import scrubbed_env

        with tempfile.TemporaryDirectory() as d:
            env = scrubbed_env({"A": "1", "X_CREDENTIALS": d, "B_TOKEN": "s", "C": "3"})
        self.assertEqual(list(env), ["A", "X_CREDENTIALS", "C"])

    def test_variable_added_concurrently_cannot_skip_classification(self):
        """The environment is read exactly once: a secret that appears
        after the first read (another thread writing os.environ) must
        not reach the result unfiltered."""
        from collections.abc import Mapping

        from python_agent_harness.tools.bash import scrubbed_env

        class GrowingEnv(Mapping):
            """Gains a secret as soon as one full iteration has finished."""

            def __init__(self):
                self.data = {"PLAIN": "x"}
                self.reads = 0

            def __getitem__(self, key):
                return self.data[key]

            def __len__(self):
                return len(self.data)

            def __iter__(self):
                yield from list(self.data)
                self.reads += 1
                self.data["LATE_TOKEN"] = "leak-marker-late"

        live = GrowingEnv()
        env = scrubbed_env(live)
        self.assertEqual(env, {"PLAIN": "x"})
        self.assertEqual(live.reads, 1)

    def test_printenv_does_not_reveal_secrets(self):
        """End to end through the real tool: the spawned shell sees
        neither the secret names nor their values."""
        Bash = _platform_bash()

        with tempfile.TemporaryDirectory() as d:
            sess = FakeSession()
            sess.project_dir = d
            sess.config_path = os.path.join(d, "missing-config.json")
            with mock.patch.dict(os.environ, {**self.SECRETS, "SAFE_VAR": "visible"}):
                out = Bash().run({"command": "env"}, ToolContext(sess)).wait()
        self.assertIn("SAFE_VAR=visible", out)
        # compare names line-wise: a substring check would false-positive
        # on e.g. GITHUB_PATH when GITHUB_PAT is the secret
        names = {line.split("=", 1)[0] for line in out.splitlines() if "=" in line}
        for name, value in self.SECRETS.items():
            self.assertNotIn(name, names)
            self.assertNotIn(value, out)
        # the harness's own environment is untouched
        self.assertNotIn("SAFE_VAR", os.environ)

    def test_config_passthrough_reaches_the_command(self):
        Bash = _platform_bash()

        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "config.json")
            with open(cfg, "w", encoding="utf-8") as f:
                json.dump({"bash": {"env_passthrough": ["GH_TOKEN"]}}, f)
            sess = FakeSession()
            sess.project_dir = d
            sess.config_path = cfg
            with mock.patch.dict(os.environ, {"GH_TOKEN": "gh-token", "NPM_TOKEN": "npm"}):
                out = Bash().run({"command": "env"}, ToolContext(sess)).wait()
        self.assertIn("GH_TOKEN=gh-token", out)
        self.assertNotIn("NPM_TOKEN", out)

    def test_passthrough_config_fails_closed(self):
        """A broken file or malformed section never re-enables secrets."""
        from python_agent_harness.session.config import load_bash_env_passthrough

        with tempfile.TemporaryDirectory() as d:
            cases = {
                "broken.json": "{not json",
                "not-object.json": '{"bash": ["GH_TOKEN"]}',
                "not-list.json": '{"bash": {"env_passthrough": "GH_TOKEN"}}',
            }
            for name, text in cases.items():
                p = os.path.join(d, name)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(load_bash_env_passthrough(p), frozenset(), name)
            p = os.path.join(d, "ok.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write('{"bash": {"env_passthrough": [" gh_token ", 3, ""]}}')
            self.assertEqual(load_bash_env_passthrough(p), frozenset({"GH_TOKEN"}))

    def test_unexpected_config_error_still_runs_and_strips(self):
        """Any failure resolving the passthrough list (here: a bogus
        config_path type) runs the command with secrets stripped."""
        Bash = _platform_bash()

        with tempfile.TemporaryDirectory() as d:
            sess = FakeSession()
            sess.project_dir = d
            sess.config_path = object()  # type: ignore[assignment]
            with mock.patch.dict(os.environ, {"GH_TOKEN": "leak-marker-gh"}):
                out = Bash().run({"command": "env"}, ToolContext(sess)).wait()
        self.assertTrue(out.endswith("Exit code: 0"))
        self.assertNotIn("leak-marker-gh", out)

    def test_suite_never_resolves_the_real_config(self):
        """tests/__init__ points config resolution at a missing file, so
        a session-less Bash call cannot read the developer's config."""
        from python_agent_harness.session import config as cfg

        resolved = cfg._config_path(None)
        self.assertNotEqual(resolved, cfg.CONFIG_FILE)
        self.assertFalse(resolved.exists())


class TestStandaloneToolWithFakeRuntime(unittest.TestCase):
    """A tool can be driven with a minimal ToolRuntime double and NO
    full Session — the payoff of typing ToolContext against ToolRuntime.

    A custom-tool author only has to implement the slice of the runtime
    their tool actually touches (here: ``update_todos``), wrap it in a
    ToolContext, and call ``run`` — no Session, MCP, client, or FSM
    wiring required.
    """

    def test_todowrite_runs_against_minimal_fake_runtime(self):
        class FakeRuntime:
            """Only the members TodoWrite reaches through the context."""

            def __init__(self) -> None:
                self.project_dir = "/tmp"
                self.cancel_event = threading.Event()
                self.captured: list[dict] = []

            def update_todos(self, todos: list[dict]) -> None:
                self.captured = todos

        runtime = FakeRuntime()
        ctx = ToolContext(runtime)  # type: ignore[arg-type]  # partial fake
        todos = [{"content": "write tests", "status": "in_progress"}]

        out = TodoWrite().run({"todos": todos}, ctx)

        # the tool proxied the write straight into our fake runtime ...
        self.assertEqual(runtime.captured, todos)
        # ... and returned its normal structured result
        self.assertEqual(json.loads(out), {"todos": todos, "count": 1})


class TestToolInstructions(unittest.TestCase):
    """Tests for the Tool.instructions attribute and
    Registry.tool_instructions() method."""

    def test_default_tool_has_empty_instructions(self):
        """The base Tool class defaults instructions to empty string."""

        class _Bare(Tool):
            name = "Bare"
            description = "d"
            parameters = {"type": "object", "properties": {}}

            def run(self, args, ctx):
                return ""

        self.assertEqual(_Bare().instructions, "")

    def test_registry_tool_instructions_returns_non_empty(self):
        """The default registry should have at least some tools with
        non-empty instructions."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti = reg.tool_instructions()
        self.assertGreater(len(ti), 0)

    def test_registry_tool_instructions_keys(self):
        """All tools that had <tool> blocks in the original agent.md
        must have non-empty instructions in the default registry."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti = reg.tool_instructions()
        expected = {
            "Agent",
            "TodoWrite",
            "Glob",
            "Grep",
            "Read",
            "Bash",
            "Edit",
            "Write",
            "Skill",
            "Question",
        }
        self.assertEqual(set(ti.keys()), expected)

    def test_registry_tool_instructions_excludes_empty(self):
        """Tools without instructions must not appear in the
        tool_instructions dict."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti = reg.tool_instructions()
        for name, tool in reg._tools.items():
            if not tool.instructions:
                self.assertNotIn(name, ti)

    def test_registry_tool_instructions_names_filter(self):
        """When *names* is given, only those tools are included."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti = reg.tool_instructions(names=["Read", "Bash"])
        self.assertEqual(set(ti.keys()), {"Read", "Bash"})

    def test_registry_tool_instructions_preserves_registration_order(self):
        """The dict should preserve the registration order of the
        default registry (Agent first, then TodoWrite, etc.)."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti = reg.tool_instructions()
        keys = list(ti.keys())
        # Agent is registered first in default_registry()
        self.assertEqual(keys[0], "Agent")
        # TodoWrite is second
        self.assertEqual(keys[1], "TodoWrite")

    def test_skill_tool_instructions_contains_skills_placeholder(self):
        """The Skill tool's instructions must contain {{SKILLS}} so the
        skills listing is resolved after tool instructions are assembled."""
        self.assertIn("{{SKILLS}}", Skill().instructions)

    def test_agent_tool_instructions_has_delegation_guidance(self):
        """The Agent tool's instructions should contain the delegation
        guidance (when to use / when not to use the Agent tool)."""
        self.assertIn("When to use `Agent`", AgentTool().instructions)
        self.assertIn("When NOT to use `Agent`", AgentTool().instructions)

    def test_bash_tool_instructions_has_git_guidance(self):
        """The Bash tool's instructions should contain the Git and
        GitHub guidance."""
        from python_agent_harness.tools.bash import Bash

        self.assertIn("Git and GitHub", Bash().instructions)

    def test_read_tool_instructions_has_edit_warning(self):
        """The Read tool's instructions should mention that Edit requires
        reading first."""
        from python_agent_harness.tools.read import Read

        self.assertIn("Edit", Read().instructions)

    def test_platform_variant_inherits_instructions(self):
        """Platform-specific tool variants (Mac) must inherit
        the instructions from their base class."""
        from python_agent_harness.tools.edit import Edit
        from python_agent_harness.tools.glob import GlobTool
        from python_agent_harness.tools.grep import Grep

        # Check that the instructions attribute is the same class-level
        # value (inherited, not overridden) on at least one platform
        # variant — we can't test Mac variants directly on Linux,
        # but we can verify the base classes have non-empty instructions
        self.assertTrue(Edit.instructions)
        self.assertTrue(GlobTool.instructions)
        self.assertTrue(Grep.instructions)

    def test_tool_instructions_empty_registry(self):
        """An empty registry returns an empty dict."""
        self.assertEqual(Registry().tool_instructions(), {})

    def test_tool_instructions_after_unregister(self):
        """Unregistering a tool removes it from tool_instructions."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti_before = reg.tool_instructions()
        self.assertIn("Read", ti_before)
        reg.unregister("Read")
        ti_after = reg.tool_instructions()
        self.assertNotIn("Read", ti_after)


if __name__ == "__main__":
    unittest.main()
