"""Tests for the default agent-prompt loader (prompts.load_agent_prompt)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.core.models import ImagePart, Message, TextPart
from python_agent_harness.prompts import (
    _SKILLS_FALLBACK,
    _parse_skill_frontmatter,
    agent_exclude_tools,
    assemble_mcp_instructions,
    assemble_tool_instructions,
    compacted_messages,
    discover_agents,
    discover_skills,
    index_skills,
    inject_tool_guidance,
    load_agent_prompt,
    load_context_files,
    load_task_completion_rules,
    strip_frontmatter,
    user_prompt_texts,
)
from python_agent_harness.session import config
from tests.support import symlink_or_skip


class TestStripFrontmatter(unittest.TestCase):
    def test_strips_leading_yaml_block(self):
        text = "---\nname: foo\ndescription: bar\n---\n# Role\nYou are foo.\n"
        self.assertEqual(strip_frontmatter(text), "# Role\nYou are foo.\n")

    def test_no_frontmatter_unchanged(self):
        text = "# Role\nYou are foo.\n"
        self.assertEqual(strip_frontmatter(text), text)

    def test_only_leading_frontmatter_stripped(self):
        """A '---' later in the body (not at the very start) must survive."""
        text = "---\nname: foo\n---\nSee the --- separator below.\n---\nmore\n"
        out = strip_frontmatter(text)
        self.assertNotIn("name: foo", out)
        self.assertIn("--- separator", out)


class TestLoadAgentPrompt(unittest.TestCase):
    def test_missing_file_returns_none(self):
        self.assertIsNone(load_agent_prompt("/nonexistent/path/agent.md"))

    def test_none_path_returns_none(self):
        self.assertIsNone(load_agent_prompt(None))

    def test_strips_frontmatter_and_substitutes_skills_placeholder(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "agent.md"
            path.write_text(
                "---\nname: x\ntools:\n  - Read\n---\n# Role\nUse skills: {{SKILLS}}\n",
                encoding="utf-8",
            )
            text = load_agent_prompt(path)
            self.assertIsNotNone(text)
            self.assertNotIn("---", text)
            self.assertNotIn("{{SKILLS}}", text)
            self.assertIn("# Role", text)

    def test_empty_file_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "empty.md"
            path.write_text("---\nname: x\n---\n\n  \n", encoding="utf-8")
            self.assertIsNone(load_agent_prompt(path))

    def test_bundled_agent_files_present(self):
        """The package-bundled prompts (prompts/agent.md, prompts/subagent.md)
        must load cleanly and differ from each other."""
        main = load_agent_prompt(config.DEFAULT_AGENT_PROMPT_FILE)
        sub = load_agent_prompt(config.DEFAULT_SUBAGENT_PROMPT_FILE)
        self.assertIsNotNone(main)
        self.assertIsNotNone(sub)
        self.assertNotIn("{{SKILLS}}", main)
        self.assertNotIn("{{SKILLS}}", sub)
        self.assertFalse(main.startswith("---"))
        self.assertFalse(sub.startswith("---"))
        self.assertNotEqual(main, sub)


class TestParseSkillFrontmatter(unittest.TestCase):
    def test_unreadable_skill_file_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            skill = Path(d) / "SKILL.md"
            skill.mkdir()  # a directory: read_text raises OSError
            self.assertIsNone(_parse_skill_frontmatter(skill))

    def test_no_frontmatter_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            skill = Path(d) / "SKILL.md"
            skill.write_text("# Just a heading\n", encoding="utf-8")
            self.assertIsNone(_parse_skill_frontmatter(skill))

    def test_frontmatter_without_name_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            skill = Path(d) / "SKILL.md"
            skill.write_text(
                "---\ndescription: only a description\n---\nbody",
                encoding="utf-8",
            )
            self.assertIsNone(_parse_skill_frontmatter(skill))

    def test_valid_frontmatter_returns_name_and_description(self):
        with tempfile.TemporaryDirectory() as d:
            skill = Path(d) / "SKILL.md"
            skill.write_text(
                "---\nname: my-skill\ndescription: does things\n---\nbody",
                encoding="utf-8",
            )
            self.assertEqual(_parse_skill_frontmatter(skill), ("my-skill", "does things"))


class TestDiscoverSkills(unittest.TestCase):
    def test_none_dir_returns_fallback(self):
        self.assertEqual(discover_skills(None), _SKILLS_FALLBACK)

    def test_missing_dir_returns_fallback(self):
        self.assertEqual(discover_skills("/nonexistent/skills"), _SKILLS_FALLBACK)

    def test_plain_files_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "notes.md").write_text("not a skill dir", encoding="utf-8")
            self.assertEqual(discover_skills(d), _SKILLS_FALLBACK)

    def test_dir_without_valid_skills_returns_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            sub = Path(d) / "sub"
            sub.mkdir()
            (sub / "SKILL.md").write_text("no frontmatter here", encoding="utf-8")
            self.assertEqual(discover_skills(d), _SKILLS_FALLBACK)

    def test_valid_skills_formatted_listing(self):
        with tempfile.TemporaryDirectory() as d:
            alpha = Path(d) / "alpha"
            alpha.mkdir()
            (alpha / "SKILL.md").write_text(
                "---\nname: alpha-skill\ndescription: does alpha\n---\nbody",
                encoding="utf-8",
            )
            beta = Path(d) / "beta"
            beta.mkdir()
            (beta / "SKILL.md").write_text(
                "---\nname: beta-skill\ndescription: does beta\n---\nbody",
                encoding="utf-8",
            )
            listing = discover_skills(d)
        self.assertIn("<available-skills>", listing)
        self.assertIn("<name>alpha-skill</name>", listing)
        self.assertIn("<description>does alpha</description>", listing)
        self.assertIn("<name>beta-skill</name>", listing)
        self.assertIn("</available-skills>", listing)

    def test_nested_skill_discovered(self):
        """SKILL.md files at any depth are discovered (opencode-style)."""
        with tempfile.TemporaryDirectory() as d:
            nested = Path(d) / "a" / "b" / "deep"
            nested.mkdir(parents=True)
            (nested / "SKILL.md").write_text(
                "---\nname: deep-skill\ndescription: nested\n---\nbody",
                encoding="utf-8",
            )
            listing = discover_skills(d)
        self.assertIn("<name>deep-skill</name>", listing)
        self.assertIn("<description>nested</description>", listing)

    def test_duplicate_names_last_in_sorted_path_wins(self):
        """Duplicate frontmatter names keep the last file in sorted-path
        order (deterministic, mirroring opencode's overwrite)."""
        with tempfile.TemporaryDirectory() as d:
            for sub in ("a-first", "z-last"):
                p = Path(d) / sub
                p.mkdir()
                (p / "SKILL.md").write_text(
                    f"---\nname: dup-skill\ndescription: {sub}\n---\nbody",
                    encoding="utf-8",
                )
            index = index_skills(d)
            self.assertEqual(len(index), 1)
            self.assertEqual(index["dup-skill"][1], "z-last")

    def test_multiple_skill_dirs_merged(self):
        """A list of skill dirs contributes every skill."""
        with (
            tempfile.TemporaryDirectory() as a,
            tempfile.TemporaryDirectory() as b,
        ):
            for root, name in ((a, "from-a"), (b, "from-b")):
                sub = Path(root) / name
                sub.mkdir()
                (sub / "SKILL.md").write_text(
                    f"---\nname: {name}\ndescription: d\n---\nbody", encoding="utf-8"
                )
            index = index_skills([a, b])
        self.assertEqual(sorted(index), ["from-a", "from-b"])

    def test_earlier_skill_dir_wins_on_duplicate_name(self):
        """Across dirs the earlier one wins, so a configured dir shadows a
        later one (the reverse of the within-dir rule)."""
        with (
            tempfile.TemporaryDirectory() as a,
            tempfile.TemporaryDirectory() as b,
        ):
            for root, desc in ((a, "from-a"), (b, "from-b")):
                sub = Path(root) / "dup"
                sub.mkdir()
                (sub / "SKILL.md").write_text(
                    f"---\nname: dup-skill\ndescription: {desc}\n---\nbody",
                    encoding="utf-8",
                )
            self.assertEqual(index_skills([a, b])["dup-skill"][1], "from-a")
            self.assertEqual(index_skills([b, a])["dup-skill"][1], "from-b")


class TestIndexSkills(unittest.TestCase):
    def test_none_dir_returns_empty(self):
        self.assertEqual(index_skills(None), {})

    def test_missing_dir_returns_empty(self):
        self.assertEqual(index_skills("/nonexistent/skills"), {})

    def test_index_keyed_by_frontmatter_name(self):
        """Directory names are irrelevant: the key is the frontmatter
        name (the mismatched-dir-name bug)."""
        with tempfile.TemporaryDirectory() as d:
            sub = Path(d) / "weather-forecaster"
            sub.mkdir()
            skill = sub / "SKILL.md"
            skill.write_text(
                "---\nname: 天气预报助手\ndescription: does things\n---\nbody",
                encoding="utf-8",
            )
            index = index_skills(d)
            self.assertEqual(index, {"天气预报助手": (os.path.realpath(skill), "does things")})

    def test_no_frontmatter_name_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            sub = Path(d) / "sub"
            sub.mkdir()
            (sub / "SKILL.md").write_text("# no frontmatter", encoding="utf-8")
            self.assertEqual(index_skills(d), {})

    def test_symlinked_skill_dir_indexed(self):
        with (
            tempfile.TemporaryDirectory() as d,
            tempfile.TemporaryDirectory(prefix="pah-skills-out-") as outside,
        ):
            sub = Path(outside) / "linked"
            sub.mkdir()
            skill = sub / "SKILL.md"
            skill.write_text("---\nname: linked-skill\n---\nbody", encoding="utf-8")
            symlink_or_skip(self, str(sub), str(Path(d) / "linked"))
            self.assertEqual(index_skills(d)["linked-skill"][0], os.path.realpath(skill))


class TestLoadContextFiles(unittest.TestCase):
    def test_none_dir_returns_none(self):
        self.assertIsNone(load_context_files(None))

    def test_missing_dir_returns_none(self):
        self.assertIsNone(load_context_files("/nonexistent/contexts"))

    def test_skips_unreadable_files(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.md"
            bad.write_text("secret", encoding="utf-8")
            good = Path(d) / "good.md"
            good.write_text("visible", encoding="utf-8")
            orig = Path.read_text

            def fake_read(self, *a, **k):
                if str(self) == str(bad):
                    raise OSError("permission denied")
                return orig(self, *a, **k)

            with mock.patch.object(Path, "read_text", fake_read):
                block = load_context_files(d)
        self.assertIn("visible", block)
        self.assertNotIn("secret", block)

    def test_skips_subdirectories(self):
        """Subdirectories inside the context dir are not files and must
        be skipped."""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "sub").mkdir()
            (Path(d) / "real.md").write_text("real content", encoding="utf-8")
            block = load_context_files(d)
        self.assertIn("real content", block)
        self.assertEqual(block.count("In file `"), 1)

    def test_skips_empty_files(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "empty.md").write_text("   \n\n", encoding="utf-8")
            (Path(d) / "real.md").write_text("real content", encoding="utf-8")
            block = load_context_files(d)
        self.assertIn("real content", block)
        self.assertNotIn("empty.md", block)

    def test_all_files_empty_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.md").write_text("  ", encoding="utf-8")
            (Path(d) / "b.md").write_text("", encoding="utf-8")
            self.assertIsNone(load_context_files(d))

    def test_returns_blocks_for_files(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "README.md"
            f.write_text("# Notes\n", encoding="utf-8")
            block = load_context_files(d)
        self.assertTrue(block.startswith("Request context:"))
        self.assertIn("In file `", block)
        self.assertIn("# Notes", block)

    def test_multiple_context_dirs_all_rendered_in_order(self):
        """A list of context dirs contributes every file, dir by dir."""
        with (
            tempfile.TemporaryDirectory() as a,
            tempfile.TemporaryDirectory() as b,
        ):
            (Path(a) / "one.md").write_text("FROM A", encoding="utf-8")
            (Path(b) / "two.md").write_text("FROM B", encoding="utf-8")
            block = load_context_files([a, b])
        self.assertIn("FROM A", block)
        self.assertIn("FROM B", block)
        self.assertLess(block.index("FROM A"), block.index("FROM B"))

    def test_same_file_in_two_context_dirs_rendered_once(self):
        """A file reachable through two dirs is not duplicated."""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.md").write_text("ONCE", encoding="utf-8")
            block = load_context_files([d, d])
        self.assertEqual(block.count("ONCE"), 1)

    def test_content_not_fenced(self):
        """Context file contents are injected verbatim, without a fence."""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.md").write_text("Run:\n\n```sh\nmake\n```\n\nDone.\n", encoding="utf-8")
            block = load_context_files(d)
        self.assertTrue(block.endswith("Done."))
        self.assertIn("```sh", block)
        self.assertEqual(block.count("```"), 2)

    def test_extra_files_come_first(self):
        """*extra_files* are rendered ahead of the context directory's own."""
        with tempfile.TemporaryDirectory() as d:
            ctx = Path(d) / "contexts"
            ctx.mkdir()
            (ctx / "a.md").write_text("DIR FILE", encoding="utf-8")
            extra = Path(d) / "AGENTS.md"
            extra.write_text("EXTRA FILE", encoding="utf-8")
            block = load_context_files(ctx, extra_files=[str(extra)])
        self.assertEqual(block.count("Request context:"), 1)
        self.assertLess(block.index("EXTRA FILE"), block.index("DIR FILE"))

    def test_extra_files_without_context_dir(self):
        with tempfile.TemporaryDirectory() as d:
            extra = Path(d) / "AGENTS.md"
            extra.write_text("EXTRA FILE", encoding="utf-8")
            block = load_context_files(None, extra_files=[str(extra)])
        self.assertIn("EXTRA FILE", block)

    def test_missing_extra_file_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            block = load_context_files(None, extra_files=[str(Path(d) / "nope.md")])
        self.assertIsNone(block)

    def test_file_reachable_both_ways_rendered_once(self):
        """A context dir that also holds an extra file must not duplicate it."""
        with tempfile.TemporaryDirectory() as d:
            agents = Path(d) / "AGENTS.md"
            agents.write_text("ROOT RULES", encoding="utf-8")
            block = load_context_files(d, extra_files=[str(agents)])
        self.assertEqual(block.count("ROOT RULES"), 1)
        self.assertEqual(block.count("In file `"), 1)


class TestLoadTaskCompletionRules(unittest.TestCase):
    def test_missing_rules_file_returns_none(self):
        with mock.patch.object(Path, "read_text", side_effect=OSError("missing")):
            self.assertIsNone(load_task_completion_rules())


class TestUserPromptTexts(unittest.TestCase):
    def test_tool_media_and_eviction_note_not_replayed(self):
        """The injected tool-media message (incl. its eviction note) is not a
        user request, and its data-URL images must never become text."""
        url = "data:image/png;base64," + "A" * 64
        media = Message(
            role="user",
            injected=True,
            content=[
                TextPart(text="[2 images from earlier tool results removed]"),
                ImagePart(url=url),
            ],
        )
        self.assertEqual(
            user_prompt_texts([Message(role="user", content="do it"), media]), ["do it"]
        )

    def test_returns_every_user_prompt_oldest_first(self):
        msgs = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second"},
        ]
        self.assertEqual(user_prompt_texts(msgs), ["first", "second"])

    def test_excludes_nudge(self):
        msgs = [
            {"role": "user", "content": "real question"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": config.NUDGE_MESSAGE},
        ]
        self.assertEqual(user_prompt_texts(msgs), ["real question"])

    def test_keeps_latest_plan_build_reminder_batch(self):
        """Harness-injected plan/build reminders are KEPT, but only the
        most recent batch: after /plan -> /build the old read-only plan
        reminders would contradict the build switch, so earlier batches
        must not survive compaction."""
        msgs = [
            {
                "role": "user",
                "content": "<system-reminder>\nPlan mode ACTIVE — READ-ONLY.",
                "injected": True,
            },
            {"role": "user", "content": "plan the feature", "injected": False},
            {
                "role": "user",
                "content": "<system-reminder>\nMode changed to build.",
                "injected": True,
            },
            {"role": "user", "content": "then implement it", "injected": False},
        ]
        self.assertEqual(
            user_prompt_texts(msgs),
            [
                "plan the feature",
                "<system-reminder>\nMode changed to build.",
                "then implement it",
            ],
        )

    def test_keeps_whole_latest_batch(self):
        """A single /plan injects plan + plan-mode reminders as one
        contiguous batch; the whole batch survives."""
        msgs = [
            {"role": "user", "content": "<system-reminder>\nPlan mode ACTIVE."},
            {"role": "user", "content": "<system-reminder>\nPlan file: /tmp/x/PLAN.md"},
            {"role": "user", "content": "plan the feature"},
        ]
        self.assertEqual(user_prompt_texts(msgs), [m["content"] for m in msgs])

    def test_plan_exit_notice_is_latest_reminder(self):
        """The plan-exit approval notice is a mode reminder: it carries
        the plan->build handoff and supersedes the earlier plan-mode
        batch (which is no longer the current mode state)."""
        notice = (
            "The plan at /tmp/x/PLAN.md has been approved, you can now edit files. Execute the plan"
        )
        msgs = [
            {"role": "user", "content": "<system-reminder>\nPlan mode ACTIVE."},
            {"role": "user", "content": "<system-reminder>\nPlan file: /tmp/x/PLAN.md"},
            {"role": "user", "content": "approve the plan"},
            {"role": "user", "content": notice, "injected": True},
        ]
        self.assertEqual(user_prompt_texts(msgs), ["approve the plan", notice])

    def test_excludes_resume_message(self):
        """The resume message appended by the automatic compaction is
        harness-injected: replaying it as a prompt would stack one copy
        per compaction and never carry task content."""
        msgs = [
            Message(role="user", content="real question"),
            Message(role="assistant", content="ok"),
            Message(role="user", content=config.RESUME_MESSAGE, injected=True),
        ]
        self.assertEqual(user_prompt_texts(msgs), ["real question"])

    def test_excludes_previous_summary_frames(self):
        frame = config.COMPACT_HEADER + "old summary" + config.COMPACT_SEPARATOR
        msgs = [
            {"role": "user", "content": frame},
            {"role": "user", "content": "still here"},
        ]
        self.assertEqual(user_prompt_texts(msgs), ["still here"])

    def test_empty_and_non_text_content_skipped(self):
        msgs = [
            {"role": "user", "content": None},
            {"role": "user", "content": 42},
            {"role": "assistant", "content": "hi"},
        ]
        self.assertEqual(user_prompt_texts(msgs), [])

    def test_no_user_messages_returns_empty(self):
        self.assertEqual(user_prompt_texts([]), [])
        self.assertEqual(user_prompt_texts([{"role": "assistant", "content": "hi"}]), [])

    def test_accepts_message_objects(self):
        msgs = [
            Message(role="user", content="first"),
            Message(role="user", content=config.NUDGE_MESSAGE, injected=True),
            Message(role="user", content="second"),
        ]
        self.assertEqual(user_prompt_texts(msgs), ["first", "second"])

    def test_list_content_joined(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello "},
                    {"type": "text", "text": "world"},
                ],
            }
        ]
        self.assertEqual(user_prompt_texts(msgs), ["hello world"])

    def test_keep_none_falls_back_to_config_default(self):
        """keep=None reads config.COMPACTION_KEEP_PROMPTS at call time
        (so a config-file cap applies without touching every caller);
        the config default is 5."""
        msgs = [{"role": "user", "content": f"q{i}"} for i in range(8)]
        with mock.patch.object(config, "COMPACTION_KEEP_PROMPTS", 5):
            self.assertEqual(user_prompt_texts(msgs), [f"q{i}" for i in range(3, 8)])
        with mock.patch.object(config, "COMPACTION_KEEP_PROMPTS", 0):
            self.assertEqual(user_prompt_texts(msgs), [f"q{i}" for i in range(8)])

    def test_keep_zero_or_negative_disables_cap(self):
        """0 and negative mean "no cap" (and must not index past the end
        of the reminder-flag list)."""
        msgs = [{"role": "user", "content": f"q{i}"} for i in range(8)]
        self.assertEqual(user_prompt_texts(msgs, keep=0), [f"q{i}" for i in range(8)])
        self.assertEqual(user_prompt_texts(msgs, keep=-1), [f"q{i}" for i in range(8)])

    def test_keep_keeps_most_recent(self):
        """The cap replays only the KEEP most recent prompts, oldest
        dropped first; with fewer prompts than the cap nothing changes."""
        msgs = [{"role": "user", "content": f"q{i}"} for i in range(8)]
        self.assertEqual(user_prompt_texts(msgs, keep=5), [f"q{i}" for i in range(3, 8)])
        self.assertEqual(user_prompt_texts(msgs, keep=10), [f"q{i}" for i in range(8)])

    def test_keep_counts_only_surviving_prompts(self):
        """The cap applies AFTER the filters: dropped nudges/summary
        frames do not consume budget, and the newest mode reminders stay
        in the kept batch even when a cap would cut them."""
        frame = config.COMPACT_HEADER + "old" + config.COMPACT_SEPARATOR
        msgs = [
            {"role": "user", "content": frame},
            {"role": "user", "content": config.NUDGE_MESSAGE},
            {"role": "user", "content": "old request"},
            {"role": "user", "content": "newer request"},
            {"role": "user", "content": "<system-reminder>\nPlan mode ACTIVE."},
        ]
        self.assertEqual(
            user_prompt_texts(msgs, keep=2),
            ["newer request", "<system-reminder>\nPlan mode ACTIVE."],
        )

    def test_keep_never_splits_reminder_batch(self):
        """A real prompt can follow the mode-reminder batch (plan approval,
        then the user's next request); the cut must not land inside the
        batch and leave partial mode context."""
        msgs = [
            {"role": "user", "content": "early request"},
            {"role": "user", "content": "<system-reminder>\nPlan mode ACTIVE."},
            {"role": "user", "content": "<system-reminder>\nPlan file: /tmp/x/PLAN.md"},
            {"role": "user", "content": "do it now"},
        ]
        self.assertEqual(
            user_prompt_texts(msgs, keep=2),
            [
                "<system-reminder>\nPlan mode ACTIVE.",
                "<system-reminder>\nPlan file: /tmp/x/PLAN.md",
                "do it now",
            ],
        )


class TestCompactedMessages(unittest.TestCase):
    """The post-compaction history: summary frame, preserved prompts and
    (automatic path only) a trailing resume message."""

    def test_frame_then_prompts(self):
        msgs = compacted_messages("sum", ["one", "two"])
        self.assertEqual([m.role for m in msgs], ["user", "user", "user"])
        self.assertTrue(msgs[0].text().startswith(config.COMPACT_HEADER))
        self.assertIn("sum", msgs[0].text())
        self.assertTrue(msgs[0].text().endswith(config.COMPACT_SEPARATOR.strip()))
        self.assertEqual([m.text() for m in msgs[1:]], ["one", "two"])
        self.assertFalse(any(m.injected for m in msgs))

    def test_resume_message_appended_last(self):
        """Without the resume message the history ends on a bare user
        request, which invites redoing work the summary records."""
        msgs = compacted_messages("sum", ["one"], resume=True)
        self.assertEqual([m.text() for m in msgs[1:]], ["one", config.RESUME_MESSAGE])
        self.assertTrue(msgs[-1].injected)
        self.assertTrue(msgs[-1].role == "user")

    def test_resume_message_dropped_by_prompt_filter(self):
        """A second compaction must not carry the resume message over as
        a user prompt."""
        msgs = compacted_messages("sum", ["one"], resume=True)
        self.assertEqual(user_prompt_texts(msgs), ["one"])


class TestAssembleToolInstructions(unittest.TestCase):
    """Tests for assemble_tool_instructions and load_agent_prompt's
    tool-guidance injection (the shared policy + tool blocks are always
    appended via the tool-usage fragment)."""

    def test_none_dict_returns_empty(self):
        self.assertEqual(assemble_tool_instructions(None), "")

    def test_empty_dict_returns_empty(self):
        self.assertEqual(assemble_tool_instructions({}), "")

    def test_single_tool_rendered_as_block(self):
        result = assemble_tool_instructions({"Read": "Use Read to read files."})
        self.assertIn('<tool name="Read">', result)
        self.assertIn("Use Read to read files.", result)
        self.assertIn("</tool>", result)

    def test_multiple_tools_separated_by_blank_lines(self):
        result = assemble_tool_instructions(
            {
                "Read": "Read instructions.",
                "Bash": "Bash instructions.",
            }
        )
        self.assertEqual(result.count('<tool name="'), 2)
        self.assertIn('<tool name="Read">', result)
        self.assertIn('<tool name="Bash">', result)
        # blocks are separated by a blank line
        self.assertIn("</tool>\n\n<tool name=", result)

    def test_preserves_insertion_order(self):
        result = assemble_tool_instructions(
            {
                "Zebra": "z",
                "Alpha": "a",
                "Mid": "m",
            }
        )
        idx_zebra = result.index("Zebra")
        idx_alpha = result.index("Alpha")
        idx_mid = result.index("Mid")
        self.assertLess(idx_zebra, idx_alpha)
        self.assertLess(idx_alpha, idx_mid)

    def test_excluded_tools_dropped(self):
        result = assemble_tool_instructions(
            {"Read": "read", "Bash": "bash", "Agent": "agent"},
            excluded=("Agent", "Bash"),
        )
        self.assertNotIn('<tool name="Agent">', result)
        self.assertNotIn('<tool name="Bash">', result)
        self.assertIn('<tool name="Read">', result)


class TestAssembleMCPInstructions(unittest.TestCase):
    """Tests for assemble_mcp_instructions (one <mcp_server> block per
    server, spliced at the END of the system prompt by the session)."""

    def test_empty_dict_returns_empty(self):
        self.assertEqual(assemble_mcp_instructions({}), "")

    def test_single_server_rendered_as_block(self):
        result = assemble_mcp_instructions({"demo": "Use echo wisely."})
        self.assertEqual(result, '<mcp_server name="demo">\nUse echo wisely.\n</mcp_server>')

    def test_servers_sorted_by_name(self):
        result = assemble_mcp_instructions({"zeta": "z", "alpha": "a"})
        self.assertLess(result.index("alpha"), result.index("zeta"))

    def test_blocks_separated_by_blank_lines(self):
        result = assemble_mcp_instructions({"a": "A", "b": "B"})
        self.assertIn("</mcp_server>\n\n<mcp_server name=", result)


class TestInjectToolGuidanceMCP(unittest.TestCase):
    """MCP server instructions ride the same {{TOOL_INSTRUCTIONS}}
    channel as the built-in tools' blocks: right after them."""

    def test_mcp_blocks_resolve_after_tool_blocks(self):
        out = inject_tool_guidance(
            "Body.\n\n{{TOOL_INSTRUCTIONS}}",
            tool_instructions={"Read": "Read stuff."},
            mcp_instructions={"demo": "Use echo wisely."},
        )
        self.assertIn('<tool name="Read">', out)
        self.assertIn('<mcp_server name="demo">\nUse echo wisely.\n</mcp_server>', out)
        # the MCP blocks come after the built-in tools' blocks
        self.assertLess(out.index("</tool>"), out.index("<mcp_server"))

    def test_no_mcp_instructions_no_mcp_block(self):
        out = inject_tool_guidance("Body {{TOOL_INSTRUCTIONS}}", tool_instructions=None)
        self.assertNotIn("mcp_server", out)

    def test_excluded_glob_pattern_drops_matching_tools(self):
        """Glob patterns like ``mcp__git__*`` must exclude matching tools,
        mirroring ``session._tool_excluded``."""
        result = assemble_tool_instructions(
            {
                "Read": "read",
                "mcp__git__list": "git list",
                "mcp__git__search": "git search",
                "mcp__fs__read": "fs read",
            },
            excluded=("mcp__git__*",),
        )
        self.assertNotIn('<tool name="mcp__git__list">', result)
        self.assertNotIn('<tool name="mcp__git__search">', result)
        self.assertIn('<tool name="mcp__fs__read">', result)
        self.assertIn('<tool name="Read">', result)

    def test_excluded_prefix_drops_matching_tools(self):
        """``__``-delimited prefix exclusion (``mcp__git`` hides
        ``mcp__git__list``) must work, mirroring ``session._tool_excluded``."""
        result = assemble_tool_instructions(
            {
                "Read": "read",
                "mcp__git__list": "git list",
                "mcp__git__search": "git search",
                "mcp__fs__read": "fs read",
            },
            excluded=("mcp__git",),
        )
        self.assertNotIn('<tool name="mcp__git__list">', result)
        self.assertNotIn('<tool name="mcp__git__search">', result)
        self.assertIn('<tool name="mcp__fs__read">', result)

    def test_excluded_exact_name_does_not_match_prefix(self):
        """Excluding ``Write`` must NOT exclude ``TodoWrite`` — the
        ``__``-delimited prefix rule prevents this false match."""
        result = assemble_tool_instructions(
            {"Write": "w", "TodoWrite": "tw"},
            excluded=("Write",),
        )
        self.assertNotIn('<tool name="Write">', result)
        self.assertIn('<tool name="TodoWrite">', result)

    def test_backslashes_in_instructions_preserved(self):
        """re.sub must not interpret backslashes in tool instruction text
        as escape sequences (e.g. regex examples like \\s, \\w)."""
        result = assemble_tool_instructions({"Grep": r"Use \s+ and \w+ patterns."})
        self.assertIn(r"\s+", result)
        self.assertIn(r"\w+", result)

    def test_excluded_tools_passed_to_load_agent_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "agent.md"
            path.write_text("You are a test agent.", encoding="utf-8")
            result = load_agent_prompt(
                path,
                tool_instructions={"Read": "read", "Agent": "agent"},
                excluded_tools=("Agent",),
            )
        self.assertIsNotNone(result)
        self.assertIn('<tool name="Read">', result)
        self.assertNotIn('<tool name="Agent">', result)

    def test_tool_blocks_resolved_before_skills(self):
        """Tool blocks are assembled before {{SKILLS}} is resolved so that
        a tool whose instructions contain {{SKILLS}} (the Skill tool)
        has the placeholder resolved correctly."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "agent.md"
            path.write_text("You are a test agent.", encoding="utf-8")
            result = load_agent_prompt(
                path,
                skill_dirs=None,
                tool_instructions={"Skill": "Skills: {{SKILLS}}"},
            )
        self.assertIsNotNone(result)
        self.assertNotIn("{{SKILLS}}", result)
        self.assertIn("Skills:", result)
        self.assertIn(_SKILLS_FALLBACK, result)

    def test_custom_agent_gets_policy_and_tool_blocks_appended(self):
        """A custom agent file must receive the shared tool-usage policy
        and the assembled tool instruction blocks (incl. the Skill
        listing) — switching agents must not silently drop tool guidance
        or skills."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "custom.md"
            path.write_text("# Role\nYou are a custom agent.\n", encoding="utf-8")
            result = load_agent_prompt(
                path,
                tool_instructions={"Read": "Read files.", "Skill": "Skills: {{SKILLS}}"},
            )
        self.assertIsNotNone(result)
        self.assertIn("# Tool usage policy", result)
        self.assertIn("# Tool usage instructions", result)
        self.assertIn('<tool name="Read">', result)
        self.assertIn('<tool name="Skill">', result)
        self.assertIn(_SKILLS_FALLBACK, result)
        self.assertLess(
            result.index("You are a custom agent."), result.index("# Tool usage policy")
        )

    def test_appended_tool_blocks_honor_excluded_tools(self):
        """The auto-appended tool blocks honor *excluded_tools*."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "custom.md"
            path.write_text("You are a custom agent.\n", encoding="utf-8")
            result = load_agent_prompt(
                path,
                tool_instructions={"Read": "Read files.", "Bash": "Run commands."},
                excluded_tools=("Bash",),
            )
        self.assertIsNotNone(result)
        self.assertIn('<tool name="Read">', result)
        self.assertNotIn('<tool name="Bash">', result)

    def test_fragment_appended_without_tool_instructions(self):
        """Without tool instructions the shared fragment is still appended
        (both headers present); the placeholder resolves to empty so no
        <tool name=...> blocks appear.  In practice callers always pass a
        non-empty registry, so the empty-instructions case is a test-only
        edge."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "custom.md"
            path.write_text("You are a custom agent.\n", encoding="utf-8")
            result = load_agent_prompt(path)
        self.assertIsNotNone(result)
        self.assertIn("# Tool usage policy", result)
        self.assertIn("# Tool usage instructions", result)
        self.assertNotIn("{{TOOL_INSTRUCTIONS}}", result)
        self.assertNotIn("<tool name=", result)

    def test_bundled_tool_usage_policy_file_present(self):
        """The shared policy fragment must exist and be non-empty — it is
        the source of truth for the tool guidance every agent gets."""
        from python_agent_harness.prompts import _TOOL_USAGE_POLICY_FILE

        self.assertTrue(_TOOL_USAGE_POLICY_FILE.is_file())
        self.assertIn("# Tool usage policy", _TOOL_USAGE_POLICY_FILE.read_text(encoding="utf-8"))

    def test_bundled_agent_md_has_no_tool_section(self):
        """The bundled agent.md must NOT hardcode a tool-usage section or
        the {{TOOL_INSTRUCTIONS}} placeholder — it relies on the shared
        auto-injection, same as custom agents."""
        text = config.DEFAULT_AGENT_PROMPT_FILE.read_text(encoding="utf-8")
        self.assertNotIn("{{TOOL_INSTRUCTIONS}}", text)
        self.assertNotIn("# Tool usage policy", text)
        self.assertNotIn("# Tool usage instructions", text)

    def test_bundled_subagent_md_has_no_tool_section(self):
        """The bundled subagent.md must NOT hardcode a tool-usage section
        or the {{TOOL_INSTRUCTIONS}} placeholder — it relies on the shared
        auto-injection, same as custom agents."""
        text = config.DEFAULT_SUBAGENT_PROMPT_FILE.read_text(encoding="utf-8")
        self.assertNotIn("{{TOOL_INSTRUCTIONS}}", text)
        self.assertNotIn("# Tool usage policy", text)
        self.assertNotIn("# Tool usage instructions", text)

    def test_bundled_agents_get_shared_policy_on_load(self):
        """Loading the bundled agent.md / subagent.md must yield the shared
        tool-usage policy and the assembled tool blocks (auto-injected),
        so both use the same guidance as custom agents."""
        from python_agent_harness.tools import default_registry

        ti = default_registry().tool_instructions()
        for prompt_file in (
            config.DEFAULT_AGENT_PROMPT_FILE,
            config.DEFAULT_SUBAGENT_PROMPT_FILE,
        ):
            result = load_agent_prompt(prompt_file, tool_instructions=ti)
            self.assertIsNotNone(result)
            self.assertIn("# Tool usage policy", result)
            self.assertIn("# Tool usage instructions", result)
            self.assertIn('<tool name="Read">', result)

    def test_bundled_prompts_no_hardcoded_tool_blocks(self):
        """Neither bundled prompt should contain hardcoded <tool name=...>
        blocks — those are now assembled dynamically."""
        for prompt_file in (
            config.DEFAULT_AGENT_PROMPT_FILE,
            config.DEFAULT_SUBAGENT_PROMPT_FILE,
        ):
            text = prompt_file.read_text(encoding="utf-8")
            self.assertNotIn('<tool name="', text)

    def test_bundled_prompts_load_with_tool_instructions(self):
        """Loading the bundled prompts with realool instructions from
        the default registry must produce a fully resolved prompt with
        all tool blocks and no leftover placeholders."""
        from python_agent_harness.tools import default_registry

        ti = default_registry().tool_instructions()
        for prompt_file in (
            config.DEFAULT_AGENT_PROMPT_FILE,
            config.DEFAULT_SUBAGENT_PROMPT_FILE,
        ):
            result = load_agent_prompt(prompt_file, tool_instructions=ti)
            self.assertIsNotNone(result)
            self.assertNotIn("{{TOOL_INSTRUCTIONS}}", result)
            self.assertNotIn("{{SKILLS}}", result)
            # at least some tool blocks should be present
            self.assertIn('<tool name="', result)

    def test_subagent_prompt_excludes_subagent_tools(self):
        """Loading subagent.md with SUBAGENT_EXCLUDED_TOOLS must not
        include instructions for Agent, TodoWrite, Question, PlanExit."""
        from python_agent_harness.tools import default_registry

        ti = default_registry().tool_instructions()
        result = load_agent_prompt(
            config.DEFAULT_SUBAGENT_PROMPT_FILE,
            tool_instructions=ti,
            excluded_tools=config.SUBAGENT_EXCLUDED_TOOLS,
        )
        self.assertIsNotNone(result)
        for excluded in config.SUBAGENT_EXCLUDED_TOOLS:
            self.assertNotIn(f'<tool name="{excluded}">', result)
        # but Read and Bash should still be present
        self.assertIn('<tool name="Read">', result)
        self.assertIn('<tool name="Bash">', result)

    def test_tool_instructions_consistent_with_tool_specs_main_agent(self):
        """Every tool with instructions in the main agent prompt must
        also have a tool spec in the default registry (no instructions
        for non-existent or excluded tools)."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti = reg.tool_instructions()
        prompt = load_agent_prompt(
            config.DEFAULT_AGENT_PROMPT_FILE,
            tool_instructions=ti,
        )
        spec_names = {s.name for s in reg.specs()}
        for name in ti:
            if f'<tool name="{name}">' in prompt:
                self.assertIn(
                    name,
                    spec_names,
                    f"Tool {name} has instructions in prompt but no spec",
                )

    def test_tool_instructions_consistent_with_tool_specs_subagent(self):
        """Every tool with instructions in the subagent prompt must NOT
        be in SUBAGENT_EXCLUDED_TOOLS, and every non-excluded tool with
        instructions must appear in the prompt."""
        from python_agent_harness.tools import default_registry

        reg = default_registry()
        ti = reg.tool_instructions()
        excluded = set(config.SUBAGENT_EXCLUDED_TOOLS)
        prompt = load_agent_prompt(
            config.DEFAULT_SUBAGENT_PROMPT_FILE,
            tool_instructions=ti,
            excluded_tools=config.SUBAGENT_EXCLUDED_TOOLS,
        )
        for name in ti:
            has_block = f'<tool name="{name}">' in prompt
            if name in excluded:
                self.assertFalse(
                    has_block,
                    f"Excluded tool {name} should not have instructions in subagent prompt",
                )
            else:
                self.assertTrue(
                    has_block,
                    f"Non-excluded tool {name} should have instructions in subagent prompt",
                )

    def test_tool_instructions_consistent_with_reviewer_exclusions(self):
        """The reviewer agent profile's ``exclude_tools`` must be honored:
        excluded tools must not appear in the assembled prompt, and every
        other tool with instructions must.  Exclusions are read from the
        real ``reviewer.md`` (via ``agent_exclude_tools``) so this test
        tracks the agent file instead of a hardcoded copy."""
        from python_agent_harness.tools import default_registry

        agents = discover_agents()
        self.assertIn("reviewer", agents, "reviewer agent profile not found")
        reviewer_exclusions = agent_exclude_tools(agents["reviewer"])
        self.assertTrue(
            reviewer_exclusions,
            "reviewer.md declares no exclude_tools; test would be vacuous",
        )

        reg = default_registry()
        ti = reg.tool_instructions()
        prompt = load_agent_prompt(
            config.DEFAULT_AGENT_PROMPT_FILE,
            tool_instructions=ti,
            excluded_tools=reviewer_exclusions,
        )
        for name in reviewer_exclusions:
            self.assertNotIn(
                f'<tool name="{name}">',
                prompt,
                f"Excluded tool {name} should not have instructions in reviewer prompt",
            )
        # non-excluded tools with instructions should still be present
        for name in ti:
            if name not in reviewer_exclusions:
                self.assertIn(
                    f'<tool name="{name}">',
                    prompt,
                    f"Non-excluded tool {name} should have instructions in reviewer prompt",
                )


if __name__ == "__main__":
    unittest.main()
