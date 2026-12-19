"""Session unit tests: dir discovery, plan-mode guards, skills,
auto-save/title/cancel edge cases, compact/summarize failure paths."""

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from python_agent_harness.core.models import Message, Usage
from python_agent_harness.session import config
from python_agent_harness.session.session import (
    Session,
    find_context_dirs,
    find_skill_dirs,
)
from tests.support import (
    plan_cleanup,  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
    session_sandbox,  # noqa: F401,E402  (side-effect: redirect SESSION_DIR)
    symlink_or_skip,
)
from tests.support.agent_test_utils import FakeClient, RecordingSession


class TestFindDirs(unittest.TestCase):
    """find_skill_dirs / find_context_dirs resolution: configured dirs
    win, then the project's own directory, then nothing.  Nothing outside
    the project is discovered implicitly — it must be configured."""

    def test_skill_dirs_configured_wins(self):
        with tempfile.TemporaryDirectory(prefix="pah-skills-") as d:
            self.assertEqual(find_skill_dirs("/proj", d), [d])

    def test_skill_dirs_default_project_fallback(self):
        """A configured-but-missing path falls through to the project's
        skills/ directory."""
        with tempfile.TemporaryDirectory(prefix="pah-proj-") as proj:
            skills = os.path.join(proj, "skills")
            os.makedirs(skills)
            self.assertEqual(find_skill_dirs(proj, "/nonexistent"), [skills])

    def test_skill_dirs_ignores_home_directory(self):
        """``~/.emacs.d/skills`` is NOT discovered implicitly any more."""
        with tempfile.TemporaryDirectory(prefix="pah-home-") as home:
            os.makedirs(os.path.join(home, ".emacs.d", "skills"))
            with mock.patch.dict(os.environ, {"HOME": home}):
                self.assertEqual(find_skill_dirs("/proj", None), [])

    def test_skill_dirs_empty_when_missing(self):
        with tempfile.TemporaryDirectory(prefix="pah-proj-") as proj:
            self.assertEqual(find_skill_dirs(proj, None), [])

    def test_configured_dirs_expand_tilde_and_relative(self):
        """Programmatic callers get the same ~/relative handling as
        agent/command dirs, not only values read from the config file."""
        with tempfile.TemporaryDirectory(prefix="pah-home-") as home:
            os.makedirs(os.path.join(home, "sk"))
            # Windows' expanduser() reads USERPROFILE, POSIX reads HOME
            with mock.patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}):
                expected = [os.path.join(os.path.realpath(home), "sk")]
                got = [os.path.realpath(d) for d in find_skill_dirs("/proj", "~/sk")]
                self.assertEqual(got, expected)
                got = [os.path.realpath(d) for d in find_context_dirs("/proj", ["~/sk"])]
                self.assertEqual(got, expected)
            prev = os.getcwd()
            os.chdir(home)
            try:
                self.assertEqual(find_skill_dirs("/proj", "sk"), [os.path.abspath("sk")])
            finally:
                os.chdir(prev)

    def test_context_dirs_configured_wins(self):
        with tempfile.TemporaryDirectory(prefix="pah-ctx-") as d:
            self.assertEqual(find_context_dirs("/proj", d), [d])

    def test_context_dirs_project_fallback(self):
        with tempfile.TemporaryDirectory(prefix="pah-proj-") as proj:
            ctx = os.path.join(proj, "contexts")
            os.makedirs(ctx)
            self.assertEqual(find_context_dirs(proj, None), [ctx])

    def test_context_dirs_ignores_home_directory(self):
        """``~/.emacs.d/contexts`` is NOT discovered implicitly any more."""
        with tempfile.TemporaryDirectory(prefix="pah-home-") as home:
            os.makedirs(os.path.join(home, ".emacs.d", "contexts"))
            with mock.patch.dict(os.environ, {"HOME": home}):
                self.assertEqual(find_context_dirs("/proj", None), [])

    def test_context_dirs_empty_when_missing(self):
        with tempfile.TemporaryDirectory(prefix="pah-proj-") as proj:
            self.assertEqual(find_context_dirs(proj, None), [])

    def test_multiple_configured_dirs_are_all_returned(self):
        """A list of configured dirs yields every existing one, in order."""
        with (
            tempfile.TemporaryDirectory(prefix="pah-a-") as a,
            tempfile.TemporaryDirectory(prefix="pah-b-") as b,
        ):
            self.assertEqual(find_skill_dirs("/proj", [a, b]), [a, b])
            self.assertEqual(find_context_dirs("/proj", [a, b]), [a, b])

    def test_missing_dirs_in_a_list_are_skipped(self):
        """A nonexistent entry does not hide the ones that do exist."""
        with tempfile.TemporaryDirectory(prefix="pah-a-") as a:
            self.assertEqual(find_skill_dirs("/proj", ["/nonexistent", a]), [a])
            self.assertEqual(find_context_dirs("/proj", ["/nonexistent", a]), [a])

    def test_all_configured_dirs_missing_falls_back_to_project(self):
        with tempfile.TemporaryDirectory(prefix="pah-proj-") as proj:
            skills = os.path.join(proj, "skills")
            os.makedirs(skills)
            self.assertEqual(find_skill_dirs(proj, ["/nonexistent", "/also-missing"]), [skills])


class TestSessionInteractive(unittest.TestCase):
    """confirm / ask_questions without TUI hooks fall back to safe
    defaults (confirm=True, "Unanswered")."""

    def test_confirm_defaults_true_without_hook(self):
        session = RecordingSession()
        self.assertTrue(session.confirm("proceed?"))

    def test_confirm_uses_hook_when_set(self):
        session = RecordingSession()
        session.confirm_fn = lambda prompt: False
        self.assertFalse(session.confirm("proceed?"))

    def test_ask_questions_defaults_unanswered_without_hook(self):
        session = RecordingSession()
        self.assertEqual(session.ask_questions([{"question": "q"}]), "Unanswered")

    def test_ask_questions_uses_hook_when_set(self):
        session = RecordingSession()
        session.ask_fn = lambda questions: "answer"
        self.assertEqual(session.ask_questions([{"question": "q"}]), "answer")


class TestSpoolSweepOnStartup(unittest.TestCase):
    """Session construction must sweep spool files stranded by an earlier
    run that died without unwinding (SIGKILL / OOM / crash).  Without the
    call in __init__ nothing ever collects them: cleanup_spooled_files only
    knows this process's files, and atexit never ran for the dead one."""

    def test_session_init_sweeps_stale_spool_files(self):
        import time

        import python_agent_harness.tools.filesystem as fs

        with tempfile.TemporaryDirectory(prefix="pah-spool-") as d:
            stale = os.path.join(d, fs.SPOOL_PREFIX + "grep-stale.txt")
            with open(stale, "w") as f:
                f.write("x")
            old = time.time() - (fs.SPOOL_MAX_AGE_S + 3600)
            os.utime(stale, (old, old))

            with mock.patch.object(fs, "_spool_dir", lambda: d):
                RecordingSession()

            self.assertFalse(
                os.path.exists(stale),
                "Session.__init__ did not sweep a stale spool file",
            )


class TestPlanModeGuard(unittest.TestCase):
    """Plan-mode tool guard: Bash always blocked, other writes blocked
    unless they target the plan file."""

    def make_plan_session(self):
        session = RecordingSession()
        session.switch_to_plan()
        return session

    def test_bash_blocked_in_plan_mode(self):
        session = self.make_plan_session()
        result = Session.execute_tool(session, "Bash", {"command": "ls"})
        self.assertIn("blocked by plan mode", result)
        self.assertIn("Bash is disabled", result)

    def test_plan_blocked_other_file(self):
        session = self.make_plan_session()
        msg = session._plan_blocked("Edit", {"path": "/tmp/other.py"})
        self.assertIn("blocked by plan mode", msg)

    def test_plan_blocked_plan_file_allowed(self):
        session = self.make_plan_session()
        plan_file = session.plan_mode.plan_file
        self.assertIsNone(session._plan_blocked("Edit", {"path": plan_file}))

    def test_plan_diff_escape_blocked_even_when_path_is_the_plan_file(self):
        """Regression: diff mode used to be allowed whenever `path` was
        the plan file, but the patch applies to the paths INSIDE the
        diff — the Python applier honors absolute `+++`
        targets, so the guard must verify every section."""
        session = self.make_plan_session()
        plan_file = session.plan_mode.plan_file
        # gettempdir()-joined so the path is ABSOLUTE on every platform
        # (a hardcoded "/tmp/..." would let the applier resolve the
        # section to the fallback)
        victim = os.path.join(tempfile.gettempdir(), "pah-escape-victim.txt")
        diff = f"--- a/victim.txt\n+++ {victim}\n@@ -1 +1 @@\n-old\n+HACKED\n"
        msg = session._plan_blocked("Edit", {"path": plan_file, "new_str": diff, "diff": True})
        self.assertIn("blocked by plan mode", msg)

    def test_plan_diff_targeting_only_the_plan_file_allowed(self):
        session = self.make_plan_session()
        plan_file = session.plan_mode.plan_file
        name = os.path.basename(plan_file)
        diff = f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-old\n+new\n"
        self.assertIsNone(
            session._plan_blocked("Edit", {"path": plan_file, "new_str": diff, "diff": True})
        )

    def test_plan_diff_unparseable_content_fails_closed(self):
        session = self.make_plan_session()
        plan_file = session.plan_mode.plan_file
        msg = session._plan_blocked(
            "Edit", {"path": plan_file, "new_str": "not a diff", "diff": True}
        )
        self.assertIn("blocked by plan mode", msg)

    def test_plan_blocked_unknown_tool_no_path(self):
        session = self.make_plan_session()
        self.assertIsNone(session._plan_blocked("Read", {"path": "/x"}))

    def test_tool_path_resolution(self):
        session = RecordingSession()
        result1 = session._tool_path("Edit", {"path": __file__})
        self.assertEqual(result1, os.path.realpath(__file__))

        self.assertIsNone(session._tool_path("Read", {"path": __file__}))


class TestRecordDiffSanitized(unittest.TestCase):
    """A recorded diff must be display-safe: file content read with
    errors="surrogateescape" (non-UTF-8 files) carries lone surrogates
    that the terminal cannot encode."""

    def test_surrogates_replaced_with_replacement_char(self):
        session = RecordingSession()
        session._active_call.call_id = "c1"
        try:
            session.record_diff("-caf\udce9\n+cafe\n")
        finally:
            session._active_call.call_id = None
        self.assertEqual(session.take_diff("c1"), "-caf\ufffd\n+cafe\n")

    def test_plain_diff_unchanged(self):
        session = RecordingSession()
        session._active_call.call_id = "c1"
        try:
            session.record_diff("-a\n+b\n")
        finally:
            session._active_call.call_id = None
        self.assertEqual(session.take_diff("c1"), "-a\n+b\n")


class TestFindSkill(unittest.TestCase):
    """find_skill resolves SKILL.md files by their frontmatter name
    (opencode-style): the directory name is irrelevant, and flat files
    without frontmatter are not skills."""

    def test_no_skill_dir_returns_none(self):
        session = RecordingSession()
        session._skill_dirs = []
        self.assertIsNone(session.find_skill("anything"))

    def test_skill_found_by_frontmatter_name(self):
        session = RecordingSession()
        with tempfile.TemporaryDirectory(prefix="pah-skills-") as d:
            sub = os.path.join(d, "rules")
            os.makedirs(sub)
            with open(os.path.join(sub, "SKILL.md"), "w") as f:
                f.write("---\nname: my-rules\ndescription: rules\n---\n# Rules")
            session._skill_dirs = [d]
            self.assertEqual(
                session.find_skill("my-rules"),
                os.path.realpath(os.path.join(sub, "SKILL.md")),
            )

    def test_frontmatter_name_differs_from_directory_name(self):
        """Regression test: the advertised name (frontmatter) must
        resolve even when the directory name differs (e.g.
        skills/weather-forecaster/SKILL.md with name 天气预报助手)."""
        session = RecordingSession()
        with tempfile.TemporaryDirectory(prefix="pah-skills-") as d:
            sub = os.path.join(d, "weather-forecaster")
            os.makedirs(sub)
            with open(os.path.join(sub, "SKILL.md"), "w", encoding="utf-8") as f:
                f.write("---\nname: 天气预报助手\n---\n# body")
            session._skill_dirs = [d]
            self.assertEqual(
                session.find_skill("天气预报助手"),
                os.path.realpath(os.path.join(sub, "SKILL.md")),
            )

    def test_nested_skill_dir_discovered(self):
        session = RecordingSession()
        with tempfile.TemporaryDirectory(prefix="pah-skills-") as d:
            nested = os.path.join(d, "a", "b", "deep")
            os.makedirs(nested)
            with open(os.path.join(nested, "SKILL.md"), "w") as f:
                f.write("---\nname: deep-skill\n---\nbody")
            session._skill_dirs = [d]
            self.assertEqual(
                session.find_skill("deep-skill"),
                os.path.realpath(os.path.join(nested, "SKILL.md")),
            )

    def test_flat_file_without_frontmatter_returns_none(self):
        """Flat files (skills/style.md) are no longer resolvable: only
        SKILL.md files with a frontmatter name are skills."""
        session = RecordingSession()
        with tempfile.TemporaryDirectory(prefix="pah-skills-") as d:
            with open(os.path.join(d, "style.md"), "w") as f:
                f.write("# Style")
            with open(os.path.join(d, "extra.txt"), "w") as f:
                f.write("txt")
            session._skill_dirs = [d]
            self.assertIsNone(session.find_skill("style"))
            self.assertIsNone(session.find_skill("extra"))

    def test_missing_skill_returns_none(self):
        session = RecordingSession()
        with tempfile.TemporaryDirectory(prefix="pah-skills-") as d:
            session._skill_dirs = [d]
            self.assertIsNone(session.find_skill("nope"))

    def test_symlinked_skill_dir_resolves(self):
        """A skill dir that is a symlink pointing outside the skill root
        must still resolve (the index scans with symlinks enabled)."""
        session = RecordingSession()
        with (
            tempfile.TemporaryDirectory(prefix="pah-skills-") as d,
            tempfile.TemporaryDirectory(prefix="pah-skills-out-") as outside,
        ):
            sub = os.path.join(outside, "linked")
            os.makedirs(sub)
            with open(os.path.join(sub, "SKILL.md"), "w") as f:
                f.write("---\nname: linked-skill\n---\n# Linked")
            symlink_or_skip(self, sub, os.path.join(d, "linked"))
            session._skill_dirs = [d]
            self.assertEqual(
                session.find_skill("linked-skill"),
                os.path.realpath(os.path.join(sub, "SKILL.md")),
            )

    def test_traversal_skill_returns_none(self):
        """Path-traversal inputs are inert: lookup only matches names in
        the scanned index."""
        session = RecordingSession()
        with tempfile.TemporaryDirectory(prefix="pah-skills-") as d:
            session._skill_dirs = [d]
            self.assertIsNone(session.find_skill("../etc"))
            self.assertIsNone(session.find_skill("a/../../etc"))


class TestAutoSaveDisabled(unittest.TestCase):
    def test_auto_save_skipped_when_disabled(self):
        session = RecordingSession()
        with (
            mock.patch.object(config, "AUTO_SAVE_SESSION", False),
            mock.patch.object(session.store, "save") as save,
        ):
            session.auto_save([Message(role="user", content="hi")], None)
        save.assert_not_called()

    def test_flush_skipped_when_disabled(self):
        """flush_auto_save obeys the master switch too: with auto-save
        off, run end / cancel must not start writing sessions."""
        session = RecordingSession()
        with (
            mock.patch.object(config, "AUTO_SAVE_SESSION", False),
            mock.patch.object(session.store, "save") as save,
        ):
            session.flush_auto_save([Message(role="user", content="hi")])
        save.assert_not_called()


class TestAutoSaveDebounce(unittest.TestCase):
    """auto_save rewrites the whole conversation file after every round,
    so it is debounced (min interval AND min growth); flush_auto_save
    bypasses the debounce so run end / cancel / compaction always reach
    disk.  The clock is faked (time.monotonic) — no sleeping in tests."""

    def setUp(self):
        self.session = RecordingSession()
        self.clock = 1000.0
        clock = mock.patch(
            "python_agent_harness.session.session.time.monotonic",
            side_effect=lambda: self.clock,
        )
        clock.start()
        self.addCleanup(clock.stop)

    @staticmethod
    def _msgs(n):
        return [Message(role="user", content=f"m{i}") for i in range(n)]

    def test_first_save_always_writes(self):
        """No debounce state yet (first round): the save must happen."""
        with mock.patch.object(self.session.store, "save") as save:
            self.session.auto_save(self._msgs(2), None)
        self.assertEqual(save.call_count, 1)
        self.assertEqual(self.session._last_save_len, 2)

    def test_same_conversation_inside_interval_skipped(self):
        """Nothing new and no time passed: the rewrite is skipped."""
        msgs = self._msgs(4)
        with mock.patch.object(self.session.store, "save") as save:
            self.session.auto_save(msgs, None)
            self.clock += config.AUTO_SAVE_MIN_INTERVAL / 2
            self.session.auto_save(msgs, None)
        self.assertEqual(save.call_count, 1)

    def test_save_once_interval_elapsed(self):
        """The elapsed interval alone forces a save (time-based refresh)."""
        msgs = self._msgs(4)
        with mock.patch.object(self.session.store, "save") as save:
            self.session.auto_save(msgs, None)
            self.clock += config.AUTO_SAVE_MIN_INTERVAL
            self.session.auto_save(msgs, None)
        self.assertEqual(save.call_count, 2)

    def test_growth_forces_save_inside_interval(self):
        """A big round saves even inside the interval, so a long run
        cannot lose many messages to the debounce."""
        msgs = self._msgs(4)
        with mock.patch.object(self.session.store, "save") as save:
            self.session.auto_save(msgs, None)
            self.clock += 0.1
            self.session.auto_save(msgs + self._msgs(config.AUTO_SAVE_MIN_GROWTH_MSGS), None)
        self.assertEqual(save.call_count, 2)
        self.assertEqual(self.session._last_save_len, 4 + config.AUTO_SAVE_MIN_GROWTH_MSGS)

    def test_growth_below_threshold_skipped(self):
        """Growth just under the threshold does not force a rewrite."""
        msgs = self._msgs(4)
        with mock.patch.object(self.session.store, "save") as save:
            self.session.auto_save(msgs, None)
            self.clock += 0.1
            self.session.auto_save(msgs + self._msgs(config.AUTO_SAVE_MIN_GROWTH_MSGS - 1), None)
        self.assertEqual(save.call_count, 1)

    def test_flush_bypasses_debounce(self):
        """Run end / cancel: the partial turn must reach the file now."""
        msgs = self._msgs(4)
        with mock.patch.object(self.session.store, "save") as save:
            self.session.auto_save(msgs, None)
            self.clock += 0.1  # well inside the interval, no growth
            self.session.flush_auto_save(msgs)
        self.assertEqual(save.call_count, 2)
        self.assertEqual(self.session._last_save_len, len(msgs))

    def test_failed_save_does_not_arm_the_debounce(self):
        """A failed write must not start the interval: the very next
        round retries instead of being skipped for AUTO_SAVE_MIN_INTERVAL
        (which is how a whole run used to end up unsaved)."""
        msgs = self._msgs(4)
        with (
            mock.patch("python_agent_harness.session.session.time.sleep"),
            mock.patch.object(self.session.store, "save", side_effect=OSError("disk full")),
        ):
            self.session.auto_save(msgs, None)
        self.assertIsNone(self.session._last_save_at)
        self.assertEqual(self.session._last_save_len, 0)
        self.assertEqual(self.session._save_error, "disk full")
        # same fake clock, same conversation: the retry still writes
        with mock.patch.object(self.session.store, "save") as save:
            self.session.auto_save(msgs, None)
        self.assertEqual(save.call_count, 1)
        self.assertIsNone(self.session._save_error)
        self.assertEqual(self.session._last_save_at, self.clock)


class TestRememberUserText(unittest.TestCase):
    """The first real user message (title source) must skip harness
    one-liners: the completion nudge and the post-compaction resume
    message."""

    def test_resume_message_not_used_as_title_source(self):
        session = RecordingSession()
        session.remember_user_text(
            [
                Message(role="user", content="real request"),
                Message(role="assistant", content="ok"),
                Message(role="user", content=config.RESUME_MESSAGE, injected=True),
            ]
        )
        self.assertEqual(session.store.first_user_message(), "real request")

    def test_restored_resume_message_not_used_as_title_source(self):
        """A restored session loses the ``injected`` flag: the content
        check must still keep the resume message out of the title."""
        session = RecordingSession()
        session.remember_user_text(
            [
                Message(role="user", content="real request"),
                Message(role="assistant", content="ok"),
                Message(role="user", content=config.RESUME_MESSAGE),
            ]
        )
        self.assertEqual(session.store.first_user_message(), "real request")


class TestTitleGeneration(unittest.TestCase):
    """Session-title generation: reasoning preamble stripped (even when
    it is not a prefix), failures logged and non-fatal."""

    def make_session(self, chat_sync):
        session = RecordingSession()
        session.logs = []
        session.log_fn = session.logs.append
        session.store.remember_first_user_message("Build a todo app please")
        client = FakeClient([])
        client.chat_sync = chat_sync
        session.client = client
        return session

    def test_reasoning_text_inside_title_is_kept(self):
        """Content is answer-only: a title that happens to contain the
        reasoning text must not be mangled (regression: str.replace)."""

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            return Message(role="assistant", content="Fix parser bug", reasoning="bug"), Usage()

        session = self.make_session(chat_sync)
        session.generate_session_title()
        self.assertEqual(session.store.title, "Fix-parser-bug")
        self.assertFalse(session.store.title_pending)

    def test_title_failure_is_logged(self):
        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            raise RuntimeError("api down")

        session = self.make_session(chat_sync)
        session.generate_session_title()
        self.assertIn("title generation failed: api down", session.logs[-1])
        self.assertFalse(session.store.title_pending)

    def test_stale_title_dropped_after_reset(self):
        """A title request still in flight when the session is reset must
        not name the new session after the closed one's first message."""
        started, release = threading.Event(), threading.Event()

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            started.set()
            release.wait(5)
            return Message(role="assistant", content="Old-Session-Title"), Usage()

        session = self.make_session(chat_sync)
        worker = threading.Thread(target=session.generate_session_title, daemon=True)
        worker.start()
        self.assertTrue(started.wait(5))
        generation = session.store.generation()

        session.reset_conversation()
        self.assertNotEqual(session.store.generation(), generation)

        release.set()
        worker.join(5)
        self.assertIsNone(session.store.title)
        self.assertFalse(session.store.title_pending)

    def test_stale_title_dropped_after_conversation_reset(self):
        """``clear_conversation`` (the path /restore takes) keeps the
        session file, so it must still bump the store generation: a title
        request in flight for the cleared conversation would otherwise
        rename the file after content that no longer exists."""
        started, release = threading.Event(), threading.Event()

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            started.set()
            release.wait(5)
            return Message(role="assistant", content="Old-Session-Title"), Usage()

        session = self.make_session(chat_sync)
        session.last_messages = [Message(role="user", content="OLD QUESTION")]
        session.store.remember_first_user_message("OLD QUESTION")
        path = session.store.save("**user**: OLD QUESTION")

        worker = threading.Thread(target=session.generate_session_title, daemon=True)
        worker.start()
        self.assertTrue(started.wait(5))

        session.clear_conversation()
        release.set()
        worker.join(5)

        self.assertIsNone(session.store.title)
        self.assertEqual(session.store.file_path, path)

    def test_stale_title_does_not_rename_new_session_file(self):
        """The worse variant: the new session has already saved, so a
        stale title would rename ITS file to the old session's title."""
        started, release = threading.Event(), threading.Event()

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            started.set()
            release.wait(5)
            return Message(role="assistant", content="Old-Session-Title"), Usage()

        session = self.make_session(chat_sync)
        worker = threading.Thread(target=session.generate_session_title, daemon=True)
        worker.start()
        self.assertTrue(started.wait(5))

        session.reset_conversation()
        new_path = session.store.save("**user**: new session question")
        self.assertTrue(new_path)

        release.set()
        worker.join(5)
        self.assertEqual(session.store.file_path, new_path)
        self.assertIsNone(session.store.title)
        self.assertTrue(os.path.exists(new_path))


class TestCancel(unittest.TestCase):
    def test_cancel_tolerates_abort_failure(self):
        session = RecordingSession()

        class AbortRaisingClient:
            def abort(self):
                raise RuntimeError("abort failed")

        session.client = AbortRaisingClient()
        session.cancel()  # must not raise
        self.assertTrue(session.cancel_event.is_set())
        self.assertEqual(session.cancel_generation, 1)

    def test_cancel_aborts_subagent_client_too(self):
        """A dedicated sub-agent client (separate subagent_llm) streams
        on its own pool — cancel must abort it as well, so a blocked
        sub-agent read is interrupted (and one shared client is not
        aborted twice)."""
        session = RecordingSession()

        class SpyClient:
            def __init__(self):
                self.aborted = 0

            def abort(self):
                self.aborted += 1

        main = SpyClient()
        sub = SpyClient()
        session.client = main
        session.subagent_client = sub
        session.cancel()
        self.assertEqual(main.aborted, 1)
        self.assertEqual(sub.aborted, 1)

        # when the sub-agent shares the main client, abort runs once
        session2 = RecordingSession()
        session2.client = main
        session2.subagent_client = main
        session2.cancel()
        self.assertEqual(main.aborted, 2)


class TestSubagentDedicatedClient(unittest.TestCase):
    """Each Agent invocation runs on a dedicated client clone: the
    session's sub-agent client is a TEMPLATE, never shared by
    concurrent sub-agents.  A shared Client would race — _reset_http/
    abort swap and close the one httpx pool, and _aborted is per-request
    state — so one sub-agent's connection failure (or a Ctrl-C) could
    tear down a sibling's in-flight request."""

    def _run_concurrently(self, session, n=2):
        import threading
        from unittest import mock

        entered = threading.Barrier(n)
        seen = []
        pools_open = []

        def fake_run_subagent(session_, description, prompt, client=None):
            seen.append(client)
            pools_open.append(not client._http.is_closed)
            entered.wait(timeout=5)
            return f"done-{description}"

        with mock.patch(
            "python_agent_harness.session.session.run_subagent", side_effect=fake_run_subagent
        ):
            threads = [
                threading.Thread(target=lambda i=i: session.run_subagent(f"t{i}", "p"))
                for i in range(n)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            self.assertEqual([t.is_alive() for t in threads], [False, False])
        return seen, pools_open

    def test_concurrent_invocations_get_distinct_clients(self):
        """Concurrent sub-agents never share the session client: each
        invocation gets its own clone, distinct from the others and
        from the shared (default) session client."""
        from python_agent_harness.llm.client import Client

        main = Client(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", timeout=1)
        session = RecordingSession()
        session.client = main
        session.subagent_client = main  # no separate subagent LLM: the old shared case
        try:
            seen, pools_open = self._run_concurrently(session)
            self.assertEqual(len(seen), 2)
            for c in seen:
                self.assertIsNot(c, main)
            self.assertIsNot(seen[0], seen[1])
            # every clone is its own open pool while in flight (a
            # shared pool was the race)
            self.assertEqual(pools_open, [True, True])
        finally:
            main.close()

    def test_active_clients_tracked_aborted_on_cancel_and_released(self):
        """While a sub-agent is in flight its dedicated client is
        tracked; session.cancel() aborts every active clone (a blocked
        sub-agent read is interrupted on Ctrl-C); completion releases
        the clone and closes its pool."""
        import threading
        from unittest import mock

        from python_agent_harness.llm.client import Client

        main = Client(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", timeout=1)
        session = RecordingSession()
        session.client = main
        session.subagent_client = main

        entered = threading.Event()
        release = threading.Event()
        seen = []

        def fake_run_subagent(session_, description, prompt, client=None):
            seen.append(client)
            entered.set()
            release.wait(timeout=10)
            return "done"

        try:
            with mock.patch(
                "python_agent_harness.session.session.run_subagent", side_effect=fake_run_subagent
            ):
                t = threading.Thread(target=lambda: session.run_subagent("t0", "p"))
                t.start()
                self.assertTrue(entered.wait(timeout=5))
                clone = seen[0]
                self.assertIn(clone, session._active_subagent_clients)
                session.cancel()
                # abort() swapped the clone's pool and set its flag
                self.assertTrue(clone._aborted)
                release.set()
                t.join(timeout=5)
                self.assertFalse(t.is_alive())
                # released on completion: no stragglers, pool closed
                self.assertNotIn(clone, session._active_subagent_clients)
                self.assertTrue(clone._http.is_closed)
        finally:
            release.set()
            main.close()

    def test_session_close_releases_inflight_clients(self):
        """close() (defensive path) closes clones still tracked from
        workers that have not finished winding down."""
        import threading
        from unittest import mock

        from python_agent_harness.llm.client import Client

        main = Client(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", timeout=1)
        session = RecordingSession()
        session.client = main
        session.subagent_client = main

        entered = threading.Event()
        release = threading.Event()
        seen = []

        def fake_run_subagent(session_, description, prompt, client=None):
            seen.append(client)
            entered.set()
            release.wait(timeout=10)
            return "done"

        try:
            with mock.patch(
                "python_agent_harness.session.session.run_subagent", side_effect=fake_run_subagent
            ):
                t = threading.Thread(target=lambda: session.run_subagent("t0", "p"))
                t.start()
                self.assertTrue(entered.wait(timeout=5))
                clone = seen[0]
                session.close()
                self.assertTrue(clone._http.is_closed)
                self.assertEqual(session._active_subagent_clients, [])
                release.set()
                t.join(timeout=5)
                self.assertFalse(t.is_alive())
        finally:
            release.set()
            main.close()

    def test_non_client_subagent_client_passed_through(self):
        """A non-Client subagent_client (test doubles / custom clients)
        is used as-is: no clone, no tracking, no closing."""
        from unittest import mock

        session = RecordingSession()
        stub = object()
        session.subagent_client = stub
        seen = []

        def fake_run_subagent(session_, description, prompt, client=None):
            seen.append(client)
            return "done"

        with mock.patch(
            "python_agent_harness.session.session.run_subagent", side_effect=fake_run_subagent
        ):
            result = session.run_subagent("t0", "p")
        self.assertEqual(result, "done")
        self.assertIs(seen[0], stub)
        self.assertEqual(session._active_subagent_clients, [])

    def test_clone_inherits_subagent_own_llm_config(self):
        """The per-invocation clone is cloned from the SUB-AGENT client,
        not the main one: when a separate subagent_llm is configured
        (different model/base_url/api_key/timeout), every sub-agent runs
        on the sub-agent's OWN LLM settings — never the main model."""
        from python_agent_harness.llm.client import Client

        main = Client(
            base_url="https://main.example/v1",
            api_key="sk-main",
            model="main-model",
            timeout=600,
        )
        sub = Client(
            base_url="https://sub.example/v1",
            api_key="sk-sub",
            model="cheap-model",
            timeout=300,
        )
        session = RecordingSession()
        session.client = main
        session.subagent_client = sub
        try:
            clone, owned = session._new_subagent_client()
            self.assertTrue(owned)
            self.assertIsNot(clone, sub)
            self.assertIsNot(clone, main)
            # the clone carries the SUB-AGENT's LLM, not the main one
            self.assertEqual(clone.model, "cheap-model")
            self.assertEqual(clone.base_url, "https://sub.example/v1")
            self.assertEqual(clone.api_key, "sk-sub")
            self.assertEqual(clone.timeout, 300)
            clone.close()
        finally:
            main.close()
            sub.close()

    def test_clone_inherits_main_config_when_no_subagent_llm(self):
        """Without a separate subagent_llm the template IS the main
        client, so the clone inherits the main settings — the sub-agent
        path is then identical to the main agent's."""
        from python_agent_harness.llm.client import Client

        main = Client(
            base_url="https://main.example/v1",
            api_key="sk-main",
            model="main-model",
            timeout=600,
        )
        session = RecordingSession()
        session.client = main
        session.subagent_client = main  # unset subagent_llm: shares the main client
        try:
            clone, owned = session._new_subagent_client()
            self.assertTrue(owned)
            self.assertEqual(clone.model, "main-model")
            self.assertEqual(clone.base_url, "https://main.example/v1")
            self.assertEqual(clone.api_key, "sk-main")
            self.assertEqual(clone.timeout, 600)
            clone.close()
        finally:
            main.close()


class TestCompactConversation(unittest.TestCase):
    """Manual /compact failure paths: empty history, concurrent
    compaction, empty summary, client exceptions."""

    def make_session(self, chat_sync):
        session = RecordingSession()
        session.logs = []
        session.log_fn = session.logs.append
        session.client = FakeClient([])
        session.client.chat_sync = chat_sync
        return session

    def test_nothing_to_compact(self):
        session = RecordingSession()
        ok, msg = session.compact_conversation()
        self.assertFalse(ok)
        self.assertEqual(msg, "Nothing to compact.")

    def test_replay_cap_loaded_at_startup(self):
        """The cap is read once at Session construction from the config
        file's ``compaction.keep_prompts``; /compact replays only the
        most recent prompts."""
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"compaction": {"keep_prompts": 2}}, f)
        self.addCleanup(os.unlink, path)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        session = Session(
            project_dir=tmp.name,
            client=FakeClient([]),
            model="gpt-5-mini",
            model_profiles={},
            config_path=path,
        )
        self.addCleanup(session.close)
        self.assertEqual(session.compaction_keep_prompts, 2)
        session.tools_enabled = False
        session.last_messages = [
            Message(role="user", content="first"),
            Message(role="user", content="second"),
            Message(role="user", content="third"),
        ]
        ok, _ = session.compact_conversation()
        self.assertTrue(ok)
        self.assertEqual([m.text() for m in session.last_messages[1:]], ["second", "third"])

    def test_malformed_cap_raises_at_construction(self):
        """A malformed ``compaction`` section must surface at Session
        construction, not mid-run when the auto-compaction fires
        (the WAIT handler calls compact() outside any try/except)."""
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"compaction": {"keep_prompts": "five"}}, f)
        self.addCleanup(os.unlink, path)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with self.assertRaises(ValueError):
            Session(
                project_dir=tmp.name,
                client=FakeClient([]),
                model="gpt-5-mini",
                model_profiles={},
                config_path=path,
            )

    def test_compaction_in_progress(self):
        session = RecordingSession()
        session.last_messages = [Message(role="user", content="hi")]
        session.compacting = True
        ok, msg = session.compact_conversation()
        self.assertFalse(ok)
        self.assertEqual(msg, "Compaction already in progress.")

    def test_rejected_compaction_does_not_discard_the_in_flight_one(self):
        """A second /compact rejected as in-progress must not bump the run
        generation, or the first compaction would discard its own result."""
        started, release = threading.Event(), threading.Event()

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            started.set()
            release.wait(5)
            return Message(role="assistant", content="SUMMARY"), Usage()

        session = self.make_session(chat_sync)
        session.last_messages = [Message(role="user", content="question")]
        result = {}
        worker = threading.Thread(
            target=lambda: result.update(r=session.compact_conversation()), daemon=True
        )
        worker.start()
        self.assertTrue(started.wait(5))
        gen = session.run_generation

        self.assertEqual(session.compact_conversation(), (False, "Compaction already in progress."))
        self.assertEqual(session.run_generation, gen)

        release.set()
        worker.join(5)
        self.assertEqual(result["r"], (True, "Session compacted successfully."))
        self.assertIn("Compacted Summary", session.last_messages[0].text())

    def test_compaction_discarded_when_session_reset_mid_flight(self):
        """A compaction whose summary request is in flight when /new
        resets the session must not commit: it would resurrect
        the closed session's messages into the new one."""
        started, release = threading.Event(), threading.Event()

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            started.set()
            release.wait(5)
            return Message(role="assistant", content="OLD SUMMARY"), Usage()

        session = self.make_session(chat_sync)
        session.last_messages = [Message(role="user", content="OLD Q")]
        result = {}
        worker = threading.Thread(
            target=lambda: result.update(r=session.compact_conversation()), daemon=True
        )
        worker.start()
        self.assertTrue(started.wait(5))

        session.reset_conversation()
        release.set()
        worker.join(5)

        ok, msg = result["r"]
        self.assertFalse(ok)
        self.assertEqual(msg, "Compaction discarded: the session was reset.")
        self.assertEqual(session.last_messages, [])
        self.assertFalse(session.compacting)

    def test_empty_summary_fails(self):
        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            return Message(role="assistant", content=""), Usage()

        session = self.make_session(chat_sync)
        session.last_messages = [Message(role="user", content="hi")]
        ok, msg = session.compact_conversation()
        self.assertFalse(ok)
        self.assertEqual(msg, "Compaction failed: empty summary.")
        self.assertFalse(session.compacting)

    def test_client_failure_logged(self):
        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            raise RuntimeError("boom")

        session = self.make_session(chat_sync)
        session.last_messages = [Message(role="user", content="hi")]
        ok, msg = session.compact_conversation()
        self.assertFalse(ok)
        self.assertIn("compaction failed: boom", session.logs[-1])
        self.assertEqual(msg, "Compaction failed: boom")
        self.assertFalse(session.compacting)

    def test_success_keeps_every_user_prompt(self):
        """A successful manual /compact replaces the history with the
        summary frame followed by every prompt; nudges are excluded but
        harness-injected plan/build reminders are kept (mode context
        must survive compaction)."""
        session = RecordingSession()
        session.tools_enabled = False
        session.last_messages = [
            Message(role="user", content="first"),
            Message(role="assistant", content="ok"),
            Message(role="user", content="second"),
            Message(role="user", content=config.NUDGE_MESSAGE, injected=True),
            Message(
                role="user",
                content="The plan at /tmp/x/PLAN.md has been approved, "
                "you can now edit files. Execute the plan",
                injected=True,
            ),
        ]
        ok, msg = session.compact_conversation()
        self.assertTrue(ok)
        self.assertEqual(msg, "Session compacted successfully.")
        self.assertEqual([m.role for m in session.last_messages], ["user", "user", "user", "user"])
        self.assertTrue(session.last_messages[0].text().startswith("**[Compacted Summary]**"))
        self.assertEqual(
            [m.text() for m in session.last_messages[1:]],
            [
                "first",
                "second",
                "The plan at /tmp/x/PLAN.md has been approved, "
                "you can now edit files. Execute the plan",
            ],
        )

    def test_success_does_not_inject_resume_message(self):
        """The manual command waits for the next user message: injecting
        the automatic path's resume message would make the model start
        working again on its own.  A resume message left by an earlier
        automatic compaction is dropped, never carried over."""
        session = RecordingSession()
        session.tools_enabled = False
        session.last_messages = [
            Message(role="user", content="first"),
            Message(role="assistant", content="ok"),
            Message(role="user", content=config.RESUME_MESSAGE, injected=True),
        ]
        ok, _ = session.compact_conversation()
        self.assertTrue(ok)
        self.assertNotIn(config.RESUME_MESSAGE, [m.text() for m in session.last_messages])
        self.assertEqual([m.text() for m in session.last_messages[1:]], ["first"])

    def test_success_flushes_past_the_debounce(self):
        """Compaction rewrites the whole conversation, so the save must
        bypass the auto_save debounce — otherwise the compacted history
        stays only in memory until the interval elapses."""
        session = RecordingSession()
        session.tools_enabled = False
        session.last_messages = [Message(role="user", content="first")]
        session.store.title = "T"
        with mock.patch("python_agent_harness.session.session.time.monotonic", return_value=1000.0):
            # arm the debounce: a save at t=1000, then no time passes
            session.auto_save(session.last_messages, None)
            ok, _ = session.compact_conversation()
            self.assertTrue(ok)
        self.assertTrue(session.last_messages[0].text().startswith("**[Compacted Summary]**"))
        with open(session.store.file_path, encoding="utf-8") as f:
            saved = f.read()
        self.assertIn("Compacted Summary", saved)


class TestSummarizeConversation(unittest.TestCase):
    """Manual /summary failure paths: empty history, client exceptions,
    empty responses."""

    def test_nothing_to_summarize(self):
        session = RecordingSession()
        self.assertEqual(session.summarize_conversation(), "Nothing to summarize.")

    def test_client_failure(self):
        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            raise RuntimeError("boom")

        session = RecordingSession()
        session.client = FakeClient([])
        session.client.chat_sync = chat_sync
        session.last_messages = [Message(role="user", content="hi")]
        self.assertEqual(session.summarize_conversation(), "Summary failed: boom")

    def test_empty_response(self):
        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            return Message(role="assistant", content=""), Usage()

        session = RecordingSession()
        session.client = FakeClient([])
        session.client.chat_sync = chat_sync
        session.last_messages = [Message(role="user", content="hi")]
        self.assertEqual(session.summarize_conversation(), "Summary failed: empty response.")

    def test_summary_discarded_when_session_reset_mid_flight(self):
        """A summary whose request is in flight when /new resets the
        session must not be appended: it would resurrect the closed
        session's content into the new one."""
        started, release = threading.Event(), threading.Event()

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            started.set()
            release.wait(5)
            return Message(role="assistant", content="OLD SUMMARY"), Usage()

        session = RecordingSession()
        session.client = FakeClient([])
        session.client.chat_sync = chat_sync
        session.last_messages = [Message(role="user", content="OLD Q")]
        result = {}
        worker = threading.Thread(
            target=lambda: result.update(r=session.summarize_conversation()), daemon=True
        )
        worker.start()
        self.assertTrue(started.wait(5))

        session.reset_conversation()
        release.set()
        worker.join(5)

        self.assertEqual(result["r"], "Summary discarded: the session was reset.")
        self.assertEqual(session.last_messages, [])

    def test_success_flushes_past_the_debounce(self):
        """The appended summary must reach the session file now, not on
        the next debounce window: /summary is an explicit user request
        and the run may end right after it."""

        def chat_sync(
            messages, system=None, temperature=None, max_tokens=None, reasoning_effort=None
        ):
            return Message(role="assistant", content="a concise summary"), Usage()

        session = RecordingSession()
        session.client = FakeClient([])
        session.client.chat_sync = chat_sync
        session.last_messages = [Message(role="user", content="hi")]
        session.store.title = "T"
        with mock.patch("python_agent_harness.session.session.time.monotonic", return_value=1000.0):
            session.auto_save(session.last_messages, None)  # arm the debounce
            self.assertEqual(session.summarize_conversation(), "Summary appended.")
        with open(session.store.file_path, encoding="utf-8") as f:
            self.assertIn("a concise summary", f.read())


class TestTodos(unittest.TestCase):
    """update_todos / clear_todos mirror the current list into the
    session and notify the TUI panel."""

    def test_update_todos_stores_and_notifies(self):
        session = RecordingSession()
        notified = []
        session.notify_fn = lambda kind, data=None: notified.append(kind)
        session.update_todos([{"task": "a"}, {"task": "b"}])
        self.assertEqual(session.todos, [{"task": "a"}, {"task": "b"}])
        self.assertEqual(notified, ["todos"])

    def test_clear_todos_drops_and_notifies(self):
        session = RecordingSession()
        notified = []
        session.notify_fn = lambda kind, data=None: notified.append(kind)
        session.todos = [{"task": "a"}]
        session.clear_todos()
        self.assertEqual(session.todos, [])
        self.assertEqual(notified, ["todos"])

    def test_update_todos_normalizes_non_dict_items(self):
        """Non-dict items (model schema violation) become deterministic
        string rows instead of crashing the render thread's todo.get."""
        session = RecordingSession()
        session.update_todos(["junk", 42, ["nested"], {"content": "real", "status": "pending"}])
        self.assertEqual(
            session.todos,
            [
                {"content": "'junk'", "status": ""},
                {"content": "42", "status": ""},
                {"content": "['nested']", "status": ""},
                {"content": "real", "status": "pending"},
            ],
        )

    def test_update_todos_normalizes_bad_content_and_status(self):
        """Dicts with non-str content or non-str status are coerced in
        place; str fields pass through untouched."""
        session = RecordingSession()
        session.update_todos([{"content": 7, "status": "x"}, {"content": "ok", "status": 3}])
        self.assertEqual(
            session.todos,
            [{"content": "7", "status": "x"}, {"content": "ok", "status": "3"}],
        )

    def test_update_todos_rejects_non_sequence(self):
        """A model sending todos as a bare string/list-like junk stores
        an empty list instead of blowing up the render loop."""
        session = RecordingSession()
        session.update_todos("abc")  # type: ignore[arg-type]
        self.assertEqual(session.todos, [])
        session.update_todos(None)  # type: ignore[arg-type]
        self.assertEqual(session.todos, [])


class TestPlanExit(unittest.TestCase):
    """PlanExit: approved switches to build and queues the approved
    message; rejected stays in plan; no-op outside plan mode."""

    def test_plan_exit_approved_switches_to_build(self):
        session = RecordingSession()
        session.switch_to_plan()
        session.confirm_fn = lambda prompt: True
        result = session.plan_exit()
        self.assertIn("approved switching to build", result)
        self.assertFalse(session.plan_mode.is_plan)
        self.assertGreater(len(session.pending_user_prompts), 0)
        names = [spec.name for spec in session.registry.specs()]
        self.assertNotIn("PlanExit", names)  # unregistered on the switch


class TestSwitchModes(unittest.TestCase):
    def test_switch_to_build_unregisters_plan_exit(self):
        session = RecordingSession()
        session.switch_to_plan()
        session.switch_to_build()
        self.assertFalse(session.plan_mode.is_plan)
        names = [spec.name for spec in session.registry.specs()]
        self.assertNotIn("PlanExit", names)

    def test_switch_to_plan_registers_plan_exit(self):
        session = RecordingSession()
        session.switch_to_plan()
        self.assertTrue(session.plan_mode.is_plan)
        self.assertIsNotNone(session.plan_mode.plan_file)
        names = [spec.name for spec in session.registry.specs()]
        self.assertIn("PlanExit", names)


class TestClose(unittest.TestCase):
    """close() cancels the run, marks the session dead and closes the
    client; the plan file is kept (one per session) for later
    reference."""

    def test_close_cancels_and_keeps_plan_file(self):
        session = RecordingSession()
        session.switch_to_plan()  # creates a real plan file
        plan_file = session.plan_mode.plan_file
        self.assertTrue(os.path.exists(plan_file))

        class ClosableClient:
            closed = False

            def close(self):
                ClosableClient.closed = True

        session.client = ClosableClient()
        session.close()
        self.assertFalse(session.alive)
        self.assertTrue(session.cancel_event.is_set())
        self.assertTrue(os.path.exists(plan_file))
        self.assertTrue(ClosableClient.closed)

    def test_close_closes_subagent_client_too(self):
        """A dedicated sub-agent client must be closed with the session."""
        session = RecordingSession()

        class ClosableClient:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        main = ClosableClient()
        sub = ClosableClient()
        session.client = main
        session.subagent_client = sub
        session.close()
        self.assertTrue(main.closed)
        self.assertTrue(sub.closed)


class TestModelSwitching(unittest.TestCase):
    """Test /model command functionality for switching between LLM profiles."""

    def test_switch_model_success(self):
        """Switching to a configured model profile updates client and session."""
        session = RecordingSession(
            model_profiles={
                "deepseek": {
                    "base_url": "https://api.deepseek.com/v1",
                    "api_key": "sk-deepseek",
                    "model": "deepseek-v4-flash",
                    "temperature": 0.0,
                },
                "glm": {
                    "base_url": "https://api-inference.modelscope.cn/v1",
                    "api_key": "ms-key",
                    "model": "ZhipuAI/GLM-5.2",
                    "temperature": 0.0,
                },
            }
        )
        success, msg = session.switch_model("deepseek")
        self.assertTrue(success)
        self.assertIn("switched to deepseek", msg)
        self.assertEqual(session.model, "deepseek-v4-flash")
        self.assertEqual(session.client.model, "deepseek-v4-flash")
        self.assertEqual(session.client.base_url, "https://api.deepseek.com/v1")
        self.assertEqual(session.client.api_key, "sk-deepseek")

    def test_switch_model_applies_reasoning_replay(self):
        """A profile's reasoning_replay overrides the main value; unset inherits it."""
        session = RecordingSession(
            model_profiles={
                "deepseek": {"model": "deepseek-chat", "reasoning_replay": True},
                "glm": {"model": "glm-model"},
            },
            llm_settings={"reasoning_replay": False},
        )
        self.assertIs(session.reasoning_replay, False)
        success, _ = session.switch_model("deepseek")
        self.assertTrue(success)
        self.assertIs(session.reasoning_replay, True)
        success, _ = session.switch_model("glm")
        self.assertTrue(success)
        self.assertIs(session.reasoning_replay, False)
        success, _ = session.switch_model("default")
        self.assertTrue(success)
        self.assertIs(session.reasoning_replay, False)

    def test_switch_model_drops_earlier_reasoning(self):
        """A switch to another model family drops earlier reasoning; a
        failed switch keeps it."""
        session = RecordingSession(model_profiles={"glm": {"model": "glm-4.7"}})
        msg = Message(role="assistant", content="answer", reasoning="old thinking")
        session.last_messages = [Message(role="user", content="q"), msg]
        self.assertFalse(session.switch_model("nope")[0])
        self.assertEqual(msg.reasoning, "old thinking")
        self.assertTrue(session.switch_model("glm")[0])
        self.assertIsNone(msg.reasoning)
        self.assertEqual(msg.content, "answer")

    def test_switch_within_model_family_keeps_reasoning(self):
        """Re-selecting the model or moving within its family is not a
        family switch: nothing dropped."""
        session = RecordingSession(
            model_profiles={
                "glm": {"model": "glm-4.7"},
                "glm-alt": {"model": "glm-4.7"},
                "glm-new": {"model": "zai-org/GLM-5.2-FP8"},
            }
        )
        self.assertTrue(session.switch_model("glm")[0])
        msg = Message(role="assistant", content="answer", reasoning="thinking")
        session.last_messages = [Message(role="user", content="q"), msg]
        for name in ("glm", "glm-alt", "glm-new"):
            self.assertTrue(session.switch_model(name)[0])
            self.assertEqual(msg.reasoning, "thinking", name)

    def test_switch_model_unknown_name_fails(self):
        """Switching to an unknown model name returns error message."""
        session = RecordingSession(
            model_profiles={
                "deepseek": {"model": "deepseek-chat"},
                "glm": {"model": "glm-model"},
            }
        )
        success, msg = session.switch_model("unknown")
        self.assertFalse(success)
        self.assertIn("unknown model", msg)
        self.assertIn("deepseek", msg)
        self.assertIn("glm", msg)

    def test_switch_model_re_resolves_context_window(self):
        """Switching models must make the next context-window access
        resolve for the NEW model: the ratio computation divides by
        the new model's window, not the old one."""
        from python_agent_harness.llm.client import Client

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "config.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write('{"context_windows": {"deepseek-v4": 1000000}}')
            client = Client(base_url="http://x/v1", api_key="k", model="gpt-5-mini", config_path=p)
            self.addCleanup(client.close)
            session = RecordingSession(model_profiles={"deepseek": {"model": "deepseek-v4-flash"}})
            session.client = client
            self.assertEqual(client.context_window, 128_000)
            success, _ = session.switch_model("deepseek")
            self.assertTrue(success)
            self.assertEqual(client.context_window, 1_000_000)

    def test_switch_model_resets_calibrator(self):
        """Switching models must drop the token-calibration factor: it
        was tuned to the previous model's tokenizer and would skew the
        first context estimates for the new model."""
        session = RecordingSession(model_profiles={"deepseek": {"model": "deepseek-v4-flash"}})
        session.calibrator.factor = 2.5
        session.calibrator.last_raw_estimate = 1234
        success, _ = session.switch_model("deepseek")
        self.assertTrue(success)
        self.assertEqual(session.calibrator.factor, 1.0)
        self.assertIsNone(session.calibrator.last_raw_estimate)

    def test_switch_model_reinherits_subagent_options(self):
        """A /model switch must re-derive the sub-agent options that
        inherit the main ones: a stale inherited reasoning_effort (the
        previous model's) is rejected by the new backend."""
        session = RecordingSession(
            model_profiles={
                "deepseek": {
                    "model": "deepseek-v4-flash",
                    "reasoning_effort": "high",
                    "reasoning_replay": True,
                }
            }
        )
        session.reasoning_effort = "medium"
        session._apply_subagent_inheritance()
        self.assertEqual(session.subagent_reasoning_effort, "medium")
        self.assertIs(session.subagent_reasoning_replay, False)
        success, _ = session.switch_model("deepseek")
        self.assertTrue(success)
        self.assertEqual(session.reasoning_effort, "high")
        self.assertEqual(session.subagent_reasoning_effort, "high")
        self.assertIs(session.subagent_reasoning_replay, True)

    def test_switch_model_keeps_explicit_subagent_options(self):
        """An explicit subagent_llm option must survive a /model switch
        instead of being overwritten by the new main value."""
        session = RecordingSession(
            model_profiles={
                "deepseek": {
                    "model": "deepseek-v4-flash",
                    "reasoning_effort": "high",
                    "reasoning_replay": True,
                }
            }
        )
        session._subagent_overrides["reasoning_effort"] = "low"
        session._subagent_overrides["reasoning_replay"] = False
        session._apply_subagent_inheritance()
        success, _ = session.switch_model("deepseek")
        self.assertTrue(success)
        self.assertEqual(session.reasoning_effort, "high")
        self.assertEqual(session.subagent_reasoning_effort, "low")
        self.assertIs(session.reasoning_replay, True)
        self.assertIs(session.subagent_reasoning_replay, False)

    def test_switch_model_preserves_conversation_history(self):
        """Switching models does not clear conversation history."""
        from python_agent_harness.core.models import Message

        session = RecordingSession(
            model_profiles={
                "deepseek": {"model": "deepseek-chat"},
                "glm": {"model": "glm-model"},
            }
        )
        session.last_messages = [
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi there!"),
        ]

        success, _ = session.switch_model("deepseek")
        self.assertTrue(success)

        # Conversation history should be preserved
        self.assertEqual(len(session.last_messages), 2)
        self.assertEqual(session.last_messages[0].role, "user")
        self.assertEqual(session.last_messages[1].role, "assistant")

    def test_switch_model_updates_temperature(self):
        """Switching model updates temperature setting."""
        session = RecordingSession(
            model_profiles={
                "high_temp": {"model": "test", "temperature": 0.8},
            }
        )
        self.assertEqual(session.temperature, 0.0)  # default

        success, _ = session.switch_model("high_temp")
        self.assertTrue(success)
        self.assertEqual(session.temperature, 0.8)

    def test_no_model_profiles_returns_error(self):
        """When no model profiles are configured, switch_model fails
        (``default`` is still advertised)."""
        session = RecordingSession(model_profiles={})
        success, msg = session.switch_model("any")
        self.assertFalse(success)
        self.assertIn("default", msg)

    def test_switch_model_default_restores_original_settings(self):
        """``switch_model("default")`` restores the session-start main
        llm settings after switching to profiles, so the original model
        stays reachable."""
        session = RecordingSession(
            model_profiles={
                "deepseek": {
                    "base_url": "https://api.deepseek.com/v1",
                    "api_key": "sk-deepseek",
                    "model": "deepseek-v4-flash",
                    "temperature": 0.0,
                },
            },
            llm_settings={
                "base_url": "https://llm.example.com/v1",
                "api_key": "llm-key",
                "model": "base-model",
                "temperature": 0.2,
                "max_tokens": None,
                "timeout": 600.0,
                "reasoning_effort": None,
                "stream": True,
            },
        )
        self.assertEqual(session.model, "gpt-5-mini")  # RecordingSession's hardcoded model
        success, msg = session.switch_model("deepseek")
        self.assertTrue(success)
        self.assertEqual(session.model, "deepseek-v4-flash")
        self.assertEqual(session.temperature, 0.0)
        success, msg = session.switch_model("default")
        self.assertTrue(success)
        self.assertIn("switched to default", msg)
        # default restores the main llm settings (base-model), not the
        # hardcoded construction default
        self.assertEqual(session.model, "base-model")
        self.assertEqual(session.client.model, "base-model")
        self.assertEqual(session.client.base_url, "https://llm.example.com/v1")
        self.assertEqual(session.client.api_key, "llm-key")
        self.assertEqual(session.temperature, 0.2)

    def test_profile_settings_override_llm_settings(self):
        """Profile settings take precedence over the main llm settings."""
        session = RecordingSession(
            model_profiles={
                "fast": {
                    "model": "fast-model",
                    "temperature": 0.5,
                    "base_url": "https://fast.example/v1",
                },
            },
            llm_settings={
                "base_url": "https://llm.example.com/v1",
                "api_key": "llm-key",
                "model": "base-model",
                "temperature": 0.0,
                "max_tokens": None,
                "timeout": 600.0,
                "reasoning_effort": None,
                "stream": True,
            },
        )
        success, _ = session.switch_model("fast")
        self.assertTrue(success)
        self.assertEqual(session.model, "fast-model")
        self.assertEqual(session.client.model, "fast-model")
        self.assertEqual(session.temperature, 0.5)
        self.assertEqual(session.client.base_url, "https://fast.example/v1")
        # Unset keys inherit the main llm settings, not the defaults
        self.assertEqual(session.client.api_key, "llm-key")

    def test_switch_model_unset_keys_fall_back_to_llm_settings(self):
        """After switching, unset profile keys revert to llm settings (no drift)."""
        session = RecordingSession(
            model_profiles={
                "deepseek": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
                "glm": {"model": "glm-5.2"},
            },
            llm_settings={
                "base_url": "https://llm.example.com/v1",
                "api_key": "llm-key",
                "model": "base-model",
                "temperature": 0.0,
                "max_tokens": None,
                "timeout": 600.0,
                "reasoning_effort": None,
                "stream": True,
            },
        )
        session.switch_model("deepseek")
        self.assertEqual(session.client.base_url, "https://api.deepseek.com/v1")
        # glm sets no base_url -> falls back to llm settings, not deepseek's
        success, _ = session.switch_model("glm")
        self.assertTrue(success)
        self.assertEqual(session.client.base_url, "https://llm.example.com/v1")
        self.assertEqual(session.model, "glm-5.2")
        self.assertEqual(session.client.api_key, "llm-key")

    def test_switch_model_none_values_do_not_override(self):
        """Profile keys explicitly set to None inherit llm settings."""
        session = RecordingSession(
            model_profiles={
                "partial": {
                    "model": "partial-model",
                    "temperature": None,
                    "stream": None,
                    "reasoning_effort": None,
                },
            },
            llm_settings={
                "base_url": "https://llm.example.com/v1",
                "api_key": "llm-key",
                "model": "base-model",
                "temperature": 0.7,
                "max_tokens": 4096,
                "timeout": 600.0,
                "reasoning_effort": "high",
                "stream": False,
            },
        )
        success, _ = session.switch_model("partial")
        self.assertTrue(success)
        self.assertEqual(session.model, "partial-model")
        # None values in the profile must inherit from llm settings
        self.assertEqual(session.temperature, 0.7)
        self.assertEqual(session.stream, False)
        self.assertEqual(session.reasoning_effort, "high")
        self.assertEqual(session.max_tokens, 4096)
        self.assertEqual(session.client.api_key, "llm-key")

    def test_switch_model_round_trip_restores_llm_settings(self):
        """Switching profile A -> profile B restores llm settings for keys B omits."""
        session = RecordingSession(
            model_profiles={
                "a": {"model": "a-model", "temperature": 0.9, "stream": False},
                "b": {"model": "b-model"},
            },
            llm_settings={
                "base_url": "https://llm.example.com/v1",
                "api_key": "llm-key",
                "model": "base-model",
                "temperature": 0.7,
                "max_tokens": None,
                "timeout": 600.0,
                "reasoning_effort": None,
                "stream": True,
            },
        )
        session.switch_model("a")
        self.assertEqual(session.temperature, 0.9)
        self.assertEqual(session.stream, False)
        # b omits temperature/stream -> reverts to llm settings, not a's
        session.switch_model("b")
        self.assertEqual(session.model, "b-model")
        self.assertEqual(session.temperature, 0.7)
        self.assertEqual(session.stream, True)
        # switch back to a: a's values apply again
        session.switch_model("a")
        self.assertEqual(session.temperature, 0.9)
        self.assertEqual(session.stream, False)

    def test_switch_model_updates_timeout(self):
        """Switching to a profile with a different timeout applies it to
        the client's HTTP pool, not just the attribute."""
        session = RecordingSession(
            model_profiles={
                "slow": {"model": "slow-model", "timeout": 120.0},
            },
            llm_settings={
                "base_url": "https://llm.example.com/v1",
                "api_key": "llm-key",
                "model": "base-model",
                "temperature": 0.0,
                "max_tokens": None,
                "timeout": 600.0,
                "reasoning_effort": None,
                "stream": True,
            },
        )
        self.assertEqual(session.client.timeout, 600.0)
        success, _ = session.switch_model("slow")
        self.assertTrue(success)
        self.assertEqual(session.client.timeout, 120.0)


class TestEmissionFencing(unittest.TestCase):
    """Events from a superseded run must never reach the live view.

    A top-level run's work can outlive it — most sharply a detached
    sub-agent thread (``AgentTool`` spawns one per call).  A host that
    swaps views per run (``serve``) repoints ``notify_fn`` at each
    run's view, and ``notify`` resolves it at call time, so a straggler
    from run N would otherwise be emitted into run N+1's stream
    wearing run N+1's correlation id.  Threads tag themselves via
    ``mark_emit_generation`` (done by ``AgentLoop``); a tag that no
    longer matches ``run_generation`` means superseded.
    """

    def _recording_session(self):
        session = RecordingSession()
        seen: list = []
        session.notify_fn = lambda kind, data=None: seen.append(("notify", kind, data))
        session.log_fn = lambda msg: seen.append(("log", msg))
        session.confirm_fn = lambda prompt: seen.append(("confirm", prompt)) or False
        session.ask_fn = lambda questions: seen.append(("ask", questions)) or "real answer"
        return session, seen

    def _emit_on_thread(self, session, tag_generation, fn):
        """Run *fn* on a fresh thread tagged for *tag_generation*."""
        result = {}

        def body() -> None:
            session.mark_emit_generation(tag_generation)
            result["value"] = fn()

        thread = threading.Thread(target=body)
        thread.start()
        thread.join(5)
        return result.get("value")

    def test_current_generation_emits(self):
        session, seen = self._recording_session()
        session.run_generation = 1
        self._emit_on_thread(session, 1, lambda: session.notify("tool", "live"))
        self.assertEqual(seen, [("notify", "tool", "live")])

    def test_superseded_generation_is_dropped(self):
        """The mid-run window: run 1's straggler while run 2 streams."""
        session, seen = self._recording_session()
        session.run_generation = 1
        # A newer top-level run takes over the session.
        session.run_generation = 2
        self._emit_on_thread(session, 1, lambda: session.notify("tool", "STRAGGLER"))
        self._emit_on_thread(session, 1, lambda: session.log("STRAGGLER-LOG"))
        self.assertEqual(seen, [], "a superseded run must not emit into the live view")

    def test_untagged_thread_always_emits(self):
        """The TUI, slash commands and tests are never fenced."""
        session, seen = self._recording_session()
        session.run_generation = 7  # no tag on this thread
        session.notify("tool", "from-untagged")
        session.log("log-from-untagged")
        self.assertEqual(
            seen,
            [("notify", "tool", "from-untagged"), ("log", "log-from-untagged")],
        )

    def test_superseded_interactive_prompts_do_not_block(self):
        """A superseded run must not wait on a human.

        Its prompt would surface inside the next run's stream, and the
        answer the host delivers belongs to that other run.  confirm()
        answers "no": a dead run must never act as if the user consented.
        """
        session, seen = self._recording_session()
        session.run_generation = 2
        confirmed = self._emit_on_thread(session, 1, lambda: session.confirm("proceed?"))
        answer = self._emit_on_thread(session, 1, lambda: session.ask_questions([{"q": "?"}]))
        self.assertFalse(confirmed)  # auto-reject, handler never consulted
        self.assertEqual(answer, "Unanswered")
        self.assertEqual(seen, [], "superseded run must not reach the host's ask/confirm")

    def test_superseded_plan_exit_does_not_switch_mode(self):
        """Regression: a superseded run's PlanExit must be a no-op."""
        from python_agent_harness.tools import default_registry

        s = Session(
            project_dir="/tmp/proj",
            client=FakeClient([]),
            model="m",
            registry=default_registry(),
        )
        s.switch_to_plan()
        s.run_generation = 2
        s.mark_emit_generation(1)  # this thread now represents a dead run
        try:
            result = s.plan_exit()
            self.assertIn("rejected", result)
            self.assertTrue(s.plan_mode.is_plan, "superseded run must not switch to build")
            self.assertEqual(s.pending_user_prompts, [])
        finally:
            s.close()

    def test_current_interactive_prompts_reach_the_handler(self):
        session, seen = self._recording_session()
        session.run_generation = 3
        answer = self._emit_on_thread(session, 3, lambda: session.ask_questions([{"q": "?"}]))
        self.assertEqual(answer, "real answer")
        self.assertEqual([entry[0] for entry in seen], ["ask"])

    def test_agent_loop_tags_its_own_thread(self):
        """AgentLoop is what supplies the identity the fence needs.

        It is constructed on the thread that will drive it (the run
        worker, or a sub-agent's own thread), so each thread records
        the generation of the run it belongs to.
        """
        from python_agent_harness.core.agent import AgentLoop

        session = RecordingSession()
        session.run_generation = 4
        tagged = {}

        def body() -> None:
            AgentLoop(session, messages=[Message(role="user", content="hi")])
            tagged["gen"] = session._emit_local.run_gen

        thread = threading.Thread(target=body)
        thread.start()
        thread.join(5)
        self.assertEqual(tagged["gen"], 4)

    def test_agent_loop_tolerates_session_without_the_hook(self):
        """Session doubles predating ``mark_emit_generation`` still work.

        The tag is best-effort: a session that lacks the hook (older
        double, a stub) must not break loop construction.
        """
        from python_agent_harness.core.agent import AgentLoop

        session = RecordingSession()
        # Shadow the hook with a non-callable so the guard takes its
        # False branch.
        session.mark_emit_generation = "not callable"  # type: ignore[assignment]
        loop = AgentLoop(session, messages=[Message(role="user", content="hi")])
        self.assertEqual(loop._run_gen, session.run_generation)

    def test_dispatch_tolerates_unwired_callbacks(self):
        """Detached callbacks simply produce no emission."""
        session = RecordingSession()
        session.notify_fn = None
        session.log_fn = None
        session.on_delta = None
        session.ask_fn = None
        session.confirm_fn = None
        session.notify("tool", "x")  # no raise
        session.log("x")
        self.assertTrue(session.confirm("?"))
        self.assertEqual(session.ask_questions([{"q": "?"}]), "Unanswered")

    def test_cancelled_sink_makes_emits_noop(self):
        """A cancelled sink no-ops every emit (detach safety)."""
        session = RecordingSession()
        seen: list = []
        session.notify_fn = lambda kind, data=None: seen.append(("notify", kind, data))
        session.log_fn = lambda msg: seen.append(("log", msg))
        session.on_delta = lambda text: seen.append(("delta", text))
        session._event_sink.cancelled = True
        session.notify("tool", "x")
        session.log("x")
        session.delta("x")
        self.assertFalse(session.confirm("?"))
        self.assertEqual(session.ask_questions([{"q": "?"}]), "Unanswered")
        self.assertEqual(seen, [], "a cancelled sink must emit nothing")

    def test_event_sink_covers_all_view_methods(self):
        """Every View callback (except run) must be wired in from_view."""
        from python_agent_harness.entry.view import View
        from python_agent_harness.session.eventsink import EventSink

        view_methods = {m for m in dir(View) if not m.startswith("_") and m != "run"}
        # View uses on_notify/on_log; EventSink uses notify/log.
        sink_names = {m.removeprefix("on_") for m in view_methods}
        sink_methods = {m for m in dir(EventSink) if not m.startswith("_")}
        missing = sink_names - sink_methods
        self.assertFalse(missing, f"EventSink missing: {missing}")

    def test_from_view_wires_every_view_callback(self):
        """from_view must actually wire each View method, not just name it."""
        from python_agent_harness.session.eventsink import EventSink

        seen: list = []

        class _View:
            def on_delta(self, text: str) -> None:
                seen.append(("delta", text))

            def on_reasoning_delta(self, text: str) -> None:
                seen.append(("reasoning", text))

            def on_notify(self, kind: str, data=None) -> None:
                seen.append(("notify", kind, data))

            def on_log(self, msg: str) -> None:
                seen.append(("log", msg))

            def confirm(self, prompt: str) -> bool:
                seen.append(("confirm", prompt))
                return True

            def ask(self, questions: list[dict]) -> str:
                seen.append(("ask", questions))
                return "answer"

            def run(self) -> None:
                pass

        sink = EventSink.from_view(_View())
        sink.delta("d")
        sink.reasoning_delta("r")
        sink.notify("k", "v")
        sink.log("l")
        self.assertTrue(sink.confirm("c"))
        self.assertEqual(sink.ask([{"q": "?"}]), "answer")
        self.assertEqual(
            seen,
            [
                ("delta", "d"),
                ("reasoning", "r"),
                ("notify", "k", "v"),
                ("log", "l"),
                ("confirm", "c"),
                ("ask", [{"q": "?"}]),
            ],
        )

    def test_fence_tolerates_missing_emit_local(self):
        """Dispatch must not depend on __init__ having completed.

        ``_emit_local`` is assigned in ``Session.__init__``; a
        dispatcher reached before that (a subclass emitting during its
        own construction) must degrade to "not fenced" rather than
        raising AttributeError.
        """
        session = RecordingSession()
        seen = []
        session.notify_fn = lambda kind, data=None: seen.append((kind, data))
        del session._emit_local
        session.notify("tool", "no-local")
        self.assertEqual(seen, [("tool", "no-local")])


class TestConfiguredAgentAndCommandPaths(unittest.TestCase):
    """paths.agent_paths / paths.command_paths reach the Session and drive
    agent switching, without displacing the bundled profiles."""

    def _session(self, **kwargs):
        from tests.support.agent_test_utils import FakeClient

        return Session(project_dir="/tmp/proj", client=FakeClient([]), model="m", **kwargs)

    def test_paths_are_stored(self):
        with tempfile.TemporaryDirectory(prefix="pah-paths-") as d:
            s = self._session(agent_paths=d, command_paths=[d, Path(d)])
            try:
                self.assertEqual(s._configured_agent_paths, (d,))
                self.assertEqual(s._configured_command_paths, (d, d))
                self.assertEqual(s._configured_context_paths, ())
            finally:
                s.close()

    def test_one_shot_iterable_paths_survive_repeated_use(self):
        """A generator is materialized at construction, so the second
        /agent discovery still sees the configured directory."""
        with tempfile.TemporaryDirectory(prefix="pah-agents-") as d:
            (Path(d) / "writer.md").write_text("You are a writer.", encoding="utf-8")
            s = self._session(agent_paths=(p for p in [d]))
            try:
                for _ in range(2):
                    ok, msg = s.switch_agent("writer")
                    self.assertTrue(ok, msg)
            finally:
                s.close()

    def test_switch_agent_resolves_configured_and_bundled(self):
        with tempfile.TemporaryDirectory(prefix="pah-agents-") as d:
            (Path(d) / "writer.md").write_text("You are a writer.", encoding="utf-8")
            s = self._session(agent_paths=d)
            try:
                ok, msg = s.switch_agent("writer")
                self.assertTrue(ok, msg)
                self.assertIn("You are a writer.", s.system_prompt)
                # a bundled profile is still selectable alongside it
                ok, msg = s.switch_agent("reviewer")
                self.assertTrue(ok, msg)
                ok, msg = s.switch_agent("default")
                self.assertTrue(ok, msg)
            finally:
                s.close()


if __name__ == "__main__":
    unittest.main()
