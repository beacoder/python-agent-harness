import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.io.persistence import (
    SessionPersistence,
    escape_role_headers,
    sanitize_title,
    split_role_header,
    title_from_filename,
    unescape_role_header,
)


class TestSession(unittest.TestCase):
    def test_sanitize_title(self):
        self.assertEqual(sanitize_title('  "Fix bug"  '), "Fix-bug")
        self.assertEqual(sanitize_title('a/b\\c:d*e?f"g<h>i|j'), "a-b-c-d-e-f-g-h-i-j")
        self.assertEqual(sanitize_title("  spaced   title  "), "spaced-title")
        self.assertEqual(sanitize_title("x" * 60), "x" * 50)
        self.assertEqual(sanitize_title("multi\nline\rtitle"), "multi-line-title")

    def test_title_from_filename(self):
        self.assertEqual(title_from_filename("/sessions/fix-bug_260805120000.md"), "fix bug")
        self.assertEqual(title_from_filename("/sessions/fix-bug_260805120000-1.md"), "fix bug")
        self.assertIsNone(title_from_filename("/sessions/singleword_260805120000.md"))
        self.assertIsNone(title_from_filename("/sessions/plain.md"))

    def test_metadata_roundtrip(self):
        store = SessionPersistence(
            project_dir="/tmp/proj",
            model="deepseek-v4",
            system_prompt="be helpful",
            temperature=0.7,
            max_tokens=8192,
            tool_names=["glob", "grep"],
        )
        meta = store.metadata_block()
        text = "conversation...\n\n" + meta + "\n"
        parsed = SessionPersistence.parse_metadata(text)
        self.assertEqual(parsed["python-agent-harness--project-dir"], "/tmp/proj")
        self.assertEqual(parsed["python-agent-harness--model"], "deepseek-v4")
        stripped = SessionPersistence.strip_metadata(text)
        self.assertEqual(stripped.strip(), "conversation...")

    def test_round_times_persisted_in_metadata(self):
        store = SessionPersistence(
            project_dir="/tmp/proj",
            model="deepseek-v4",
            round_times=[1700000000.0, 1700000100.5],
        )
        meta = store.metadata_block()
        self.assertIn("python-agent-harness--round-times: 1700000000.0 1700000100.5", meta)
        text = "conversation...\n\n" + meta + "\n"
        parsed = SessionPersistence.parse_metadata(text)
        raw = parsed["python-agent-harness--round-times"]
        times = [float(x) for x in raw.split()]
        self.assertEqual(times, [1700000000.0, 1700000100.5])

    def test_round_times_absent_when_empty(self):
        store = SessionPersistence(project_dir="/tmp/proj", model="m")
        self.assertNotIn("round-times", store.metadata_block())

    def test_agent_persisted_in_metadata(self):
        """A session with an active custom agent records it in the
        metadata block so /restore can reapply it."""
        store = SessionPersistence(project_dir="/tmp/proj", model="m", agent="reviewer")
        meta = store.metadata_block()
        self.assertIn("python-agent-harness--agent", meta)
        text = "conversation...\n\n" + meta + "\n"
        parsed = SessionPersistence.parse_metadata(text)
        self.assertEqual(parsed["python-agent-harness--agent"], "reviewer")

    def test_default_agent_recorded_explicitly(self):
        """A session saved on the built-in default agent records
        ``default`` explicitly: without it, "saved on default" would be
        indistinguishable from a pre-agent-era file (no key at all), and
        /restore would keep whatever custom agent happens to be active
        in the current session instead of switching back to default."""
        store = SessionPersistence(project_dir="/tmp/proj", model="m", agent=None)
        meta = store.metadata_block()
        self.assertIn("python-agent-harness--agent: 'default'", meta)
        text = "conversation...\n\n" + meta + "\n"
        parsed = SessionPersistence.parse_metadata(text)
        self.assertEqual(parsed["python-agent-harness--agent"], "default")

    def test_save_and_restore_flow(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.session import config

            old_dir = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                store = SessionPersistence(
                    project_dir=d,
                    model="m",
                )
                path = store.save("hello world")
                self.assertTrue(path)
                self.assertTrue(os.path.exists(path))
                latest = SessionPersistence.latest_session()
                self.assertEqual(latest, path)
            finally:
                config.SESSION_DIR = old_dir

    def test_save_survives_lone_surrogate(self):
        """A conversation carrying a lone surrogate (the tools read
        non-UTF-8 files with surrogateescape) must still save: a strict
        write raised UnicodeEncodeError, which is not an OSError, so it
        escaped auto_save's handler and lost the turn — leaving a stray
        .tmp behind too."""
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.session import config

            old_dir = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                store = SessionPersistence(project_dir=d, model="m")
                path = store.save("user: caf\udce9 byte\n")
                self.assertTrue(path)
                self.assertTrue(os.path.exists(path))
                self.assertEqual([f for f in os.listdir(d) if f.endswith(".tmp")], [])
                with open(path, encoding="utf-8", errors="surrogateescape") as f:
                    self.assertIn("\udce9", f.read())
            finally:
                config.SESSION_DIR = old_dir

    def test_auto_save_never_raises_on_encode_error(self):
        """auto_save is on the post-response path: any failure must be
        reported, never propagated into the agent loop."""

        class BoomStore:
            def save(self, text):
                raise UnicodeEncodeError("utf-8", "x", 0, 1, "boom")

        from python_agent_harness.session.session import Session

        saved = {}
        sess = Session.__new__(Session)
        sess.store = BoomStore()
        sess._save_error = None
        sess._conversation_text = lambda messages: "text"
        sess.log = lambda msg: saved.setdefault("log", msg)
        sess.notify = lambda kind, data=None: saved.setdefault("notify", kind)
        sess.auto_save([], None)  # must not raise
        self.assertEqual(saved["notify"], "save-error")
        self.assertIn("boom", saved["log"])

    def test_apply_title_renames(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.session import config

            old_dir = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                store = SessionPersistence(project_dir="/tmp/proj", model="m")
                store.save("x")
                store.apply_title("My Great Session")
                self.assertTrue(os.path.exists(store.file_path))
                self.assertEqual(
                    os.path.basename(store.file_path).startswith("My-Great-Session_"), True
                )
            finally:
                config.SESSION_DIR = old_dir

    def test_same_second_save_collision_keeps_both(self):
        """Two sessions with the same project saved in the same second
        must not overwrite each other (numeric suffix instead)."""
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.session import config

            old_dir = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                s1 = SessionPersistence(project_dir="/tmp/proj", model="m")
                p1 = s1.save("one")
                s2 = SessionPersistence(project_dir="/tmp/proj", model="m")
                p2 = s2.save("two")
                self.assertNotEqual(p1, p2)
                self.assertTrue(os.path.exists(p1))
                self.assertTrue(os.path.exists(p2))
                with open(p1) as f:
                    self.assertIn("one", f.read())
                with open(p2) as f:
                    self.assertIn("two", f.read())
            finally:
                config.SESSION_DIR = old_dir

    def test_title_collision_keeps_both_files(self):
        """Two sessions given the same title in the same second must not
        overwrite each other."""
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.session import config

            old_dir = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                s1 = SessionPersistence(project_dir="/tmp/proj", model="m")
                s1.save("one")
                s1.apply_title("Same Title")
                t1 = s1.file_path
                s2 = SessionPersistence(project_dir="/tmp/proj", model="m")
                s2.save("two")
                s2.apply_title("Same Title")
                t2 = s2.file_path
                self.assertNotEqual(t1, t2)
                self.assertTrue(os.path.exists(t1))
                self.assertTrue(os.path.exists(t2))
            finally:
                config.SESSION_DIR = old_dir

    def test_save_returns_none_without_file_path(self):
        """Defensive path: if session_file() cannot produce a path, save
        must return None instead of writing anywhere."""
        import unittest.mock as mock

        store = SessionPersistence(project_dir="/tmp/proj", model="m")
        with mock.patch.object(SessionPersistence, "session_file", return_value=None):
            self.assertIsNone(store.save("hello"))

    def test_apply_title_requires_nonempty_sanitized_title(self):
        """A title that sanitizes to '' must not rename anything and must
        not be recorded."""
        store = SessionPersistence(project_dir="/tmp/proj", model="m")
        store.apply_title("   ---   ")  # sanitizes to ""
        self.assertIsNone(store.title)
        self.assertIsNone(store.file_path)

    def test_apply_title_oserror_keeps_original_file(self):
        """A failed rename (OSError) must keep the original file and not
        record the title (the pending title retries on the next save)."""
        import os
        import tempfile
        import unittest.mock as mock

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.session import config

            old_dir = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                store = SessionPersistence(project_dir="/tmp/proj", model="m")
                store.save("x")
                before = store.file_path
                with mock.patch(
                    "python_agent_harness.io.persistence.os.replace",
                    side_effect=OSError("permission denied"),
                ):
                    store.apply_title("New Title")
                self.assertEqual(store.file_path, before)
                self.assertIsNone(store.title)
                self.assertTrue(os.path.exists(before))
            finally:
                config.SESSION_DIR = old_dir

    def test_reset_under_lock_blocks_stale_apply_title(self):
        """reset() must be atomic against apply_title: a title request that
        already passed its generation check must not assign the closed
        session's file_path/title after the reset, or the new session
        would inherit (and overwrite) the old session's file."""
        import tempfile
        import threading
        import unittest.mock as mock

        from python_agent_harness.session import config

        with tempfile.TemporaryDirectory() as d:
            old_dir = config.SESSION_DIR
            config.SESSION_DIR = Path(d)
            try:
                store = SessionPersistence(project_dir="/tmp/proj", model="m")
                store.save("**user**: old")
                generation = store.generation()

                # Start a concurrent /new from INSIDE apply_title's
                # critical section (os.replace is called under the IO
                # lock): it must block until apply_title finishes, then
                # win.  Not joined here — that would deadlock on the
                # lock the main thread still holds.
                reset_thread = threading.Thread(target=store.reset)
                started = threading.Event()

                def replace_and_start_reset(src, dst):
                    reset_thread.start()
                    started.set()
                    return real_replace(src, dst)

                import os as os_mod

                real_replace = os_mod.replace
                with mock.patch(
                    "python_agent_harness.io.persistence.os.replace",
                    side_effect=replace_and_start_reset,
                ):
                    store.apply_title("Old Title", generation)
                self.assertTrue(started.is_set())
                reset_thread.join(5)
                self.assertFalse(reset_thread.is_alive())

                self.assertIsNone(store.file_path)
                self.assertIsNone(store.title)
                self.assertNotEqual(store.generation(), generation)
            finally:
                config.SESSION_DIR = old_dir

    def test_begin_title_request_is_one_shot_per_generation(self):
        """The claim sets title_pending atomically; a reset releases it so
        the new session can claim its own request."""
        store = SessionPersistence(project_dir="/tmp/proj", model="m")
        self.assertIsNone(store.begin_title_request())  # no first message yet
        store.remember_first_user_message("old question")
        claim = store.begin_title_request()
        self.assertEqual(claim, (store.generation(), "old question"))
        self.assertIsNone(store.begin_title_request())  # already pending

        store.reset()
        store.clear_title_pending(claim[0])  # the stale request finishing
        store.remember_first_user_message("new question")
        self.assertEqual(store.begin_title_request(), (store.generation(), "new question"))

    def test_clear_title_pending_ignores_stale_generation(self):
        """A finished title request must not clear the flag of a session
        that was reset (or restarted) while it was in flight."""
        store = SessionPersistence(project_dir="/tmp/proj", model="m")
        stale = store.generation()
        store.reset()
        store.title_pending = True  # the NEW session's own request
        store.clear_title_pending(stale)
        self.assertTrue(store.title_pending)
        store.clear_title_pending(store.generation())
        self.assertFalse(store.title_pending)

    def test_concurrent_save_and_apply_title_do_not_split(self):
        """A save racing a title rename must not split the conversation
        across two files: save and apply_title are serialized, so the
        rename can never land between a save's tmp write and its
        os.replace."""
        import os
        import tempfile
        import threading
        import time
        import unittest.mock as mock

        from python_agent_harness.session import config

        with tempfile.TemporaryDirectory() as d:
            old_dir = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                store = SessionPersistence(project_dir="/tmp/proj", model="m")
                store.save("old content")
                before = store.file_path

                real_replace = os.replace

                def slow_replace(src, dst):
                    time.sleep(0.3)
                    real_replace(src, dst)

                with mock.patch(
                    "python_agent_harness.io.persistence.os.replace",
                    side_effect=slow_replace,
                ):
                    t = threading.Thread(target=lambda: store.apply_title("My Great Session"))
                    t.start()
                    time.sleep(0.05)  # land mid-rename: the split window
                    store.save("new content")
                    t.join(10)
                self.assertFalse(t.is_alive())

                from python_agent_harness.io.persistence import session_dir

                files = sorted(session_dir().glob("*.md"))
                self.assertEqual(len(files), 1, files)
                self.assertEqual(store.file_path, str(files[0]))
                self.assertEqual(store.title, "My-Great-Session")
                with open(store.file_path) as f:
                    self.assertIn("new content", f.read())
                self.assertFalse(os.path.exists(before))
            finally:
                config.SESSION_DIR = old_dir

    def test_parse_metadata_without_block(self):
        self.assertEqual(SessionPersistence.parse_metadata("just a conversation"), {})

    def test_parse_metadata_skips_foreign_lines_and_unparsable_values(self):
        text = (
            "conversation\n"
            ";; Local Variables:\n"
            "plain line without marker\n"
            ";; no-colon-here\n"
            ";; python-agent-harness--project-dir: '/tmp/proj'\n"
            ";; python-agent-harness--model: 'deepseek-v4'\n"
            ";; End:\n"
        )
        parsed = SessionPersistence.parse_metadata(text)
        self.assertEqual(parsed["python-agent-harness--project-dir"], "/tmp/proj")
        self.assertEqual(parsed["python-agent-harness--model"], "deepseek-v4")
        self.assertNotIn("plain line without marker", parsed)

    def test_strip_metadata_without_block(self):
        self.assertEqual(SessionPersistence.strip_metadata("plain"), "plain")

    def test_strip_metadata_without_end_marker(self):
        text = "conversation\n;; Local Variables:\n;; python-agent-harness--model: 'm'\n"
        self.assertEqual(SessionPersistence.strip_metadata(text), "conversation")

    def test_latest_session_missing_dir(self):
        import tempfile
        from pathlib import Path

        from python_agent_harness.session import config

        with tempfile.TemporaryDirectory() as d:
            old_dir = config.SESSION_DIR
            config.SESSION_DIR = Path(d) / "does-not-exist"
            try:
                self.assertIsNone(SessionPersistence.latest_session())
            finally:
                config.SESSION_DIR = old_dir

    def test_list_sessions_newest_first(self):
        import os
        import tempfile
        from pathlib import Path

        from python_agent_harness.session import config

        with tempfile.TemporaryDirectory() as d:
            old_dir = config.SESSION_DIR
            config.SESSION_DIR = Path(d)
            try:
                s1 = SessionPersistence(project_dir="/tmp/proj", model="m")
                p1 = s1.save("one")
                s2 = SessionPersistence(project_dir="/tmp/proj", model="m")
                p2 = s2.save("two")
                os.utime(p1, (1_000_000, 1_000_000))  # make p1 the older file
                sessions = SessionPersistence.list_sessions()
                self.assertEqual(sessions, [p2, p1])
            finally:
                config.SESSION_DIR = old_dir

    def test_list_sessions_missing_dir(self):
        import tempfile
        from pathlib import Path

        from python_agent_harness.session import config

        with tempfile.TemporaryDirectory() as d:
            old_dir = config.SESSION_DIR
            config.SESSION_DIR = Path(d) / "nope"
            try:
                self.assertEqual(SessionPersistence.list_sessions(), [])
            finally:
                config.SESSION_DIR = old_dir


class TestRoleHeaderEscaping(unittest.TestCase):
    def test_split_role_header_only_accepts_known_roles(self):
        self.assertEqual(split_role_header("**user**: hi"), ("user", "hi"))
        # bold labels that are not roles are ordinary text
        self.assertIsNone(split_role_header("**Note**: hi"))
        self.assertIsNone(split_role_header("plain line"))
        # an escaped header is text, not a header
        self.assertIsNone(split_role_header("\\**user**: hi"))

    def test_escape_only_touches_header_shaped_lines(self):
        body = "**Note**: keep\n**user**: escape\nplain"
        self.assertEqual(escape_role_headers(body), "**Note**: keep\n\\**user**: escape\nplain")

    def test_escape_unescape_round_trips_at_any_depth(self):
        for body in ("**user**: hi", "\\**user**: hi", "\\\\**tool**: hi"):
            escaped = escape_role_headers(body)
            self.assertIsNone(split_role_header(escaped))  # no longer a header
            self.assertEqual(unescape_role_header(escaped), body)


if __name__ == "__main__":
    unittest.main()
