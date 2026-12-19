"""Configuration-file tests (LLM settings via TOML, no env vars required)."""

import contextlib
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.io.paths import msys_to_native
from python_agent_harness.session import config

ENV_KEYS = [
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "PYTHON_AGENT_HARNESS_CONFIG",
    "OPENAI_SUBAGENT_BASE_URL",
    "OPENAI_SUBAGENT_API_KEY",
    "OPENAI_SUBAGENT_MODEL",
]


class TestConfigFile(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_missing_file_uses_defaults(self):
        settings = config.load_llm_config("/no/such/file.json")
        self.assertEqual(settings["base_url"], config.DEFAULT_LLM["base_url"])
        self.assertEqual(settings["model"], config.DEFAULT_LLM["model"])
        self.assertIsNone(settings["api_key"])
        self.assertIsNone(settings["reasoning_effort"])
        self.assertIs(settings["stream"], True)  # streaming is the default

    def test_file_overrides_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"llm": {'
                '"base_url": "https://api.example.com/v1", '
                '"api_key": "sk-test", '
                '"model": "custom-model", '
                '"temperature": 0.2, '
                '"max_tokens": 2048, '
                '"timeout": 30.0, '
                '"reasoning_effort": "high"}}',
                encoding="utf-8",
            )
            settings = config.load_llm_config(p)
            self.assertEqual(settings["base_url"], "https://api.example.com/v1")
            self.assertEqual(settings["api_key"], "sk-test")
            self.assertEqual(settings["model"], "custom-model")
            self.assertEqual(settings["temperature"], 0.2)
            self.assertEqual(settings["max_tokens"], 2048)
            self.assertEqual(settings["timeout"], 30.0)
            self.assertEqual(settings["reasoning_effort"], "high")

    def test_reasoning_effort_unset_omitted_from_payload(self):
        from python_agent_harness.llm.client import Client

        c = Client(base_url="http://x/v1", api_key="k", model="m")
        payload = c._payload([], stream=False)
        self.assertNotIn("reasoning_effort", payload)
        c2 = Client(base_url="http://x/v1", api_key="k", model="m")
        payload2 = c2._payload([], stream=False, reasoning_effort="medium")
        self.assertEqual(payload2["reasoning_effort"], "medium")

    def test_partial_file_keeps_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"model": "only-model"}}', encoding="utf-8")
            settings = config.load_llm_config(p)
            self.assertEqual(settings["model"], "only-model")
            self.assertEqual(settings["base_url"], config.DEFAULT_LLM["base_url"])
            self.assertIsNone(settings["api_key"])
            self.assertIs(settings["stream"], True)

    def test_file_can_disable_streaming(self):
        """stream: false in the config file switches to non-streaming."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"stream": false}}', encoding="utf-8")
            settings = config.load_llm_config(p)
            self.assertIs(settings["stream"], False)
            self.assertEqual(settings["model"], config.DEFAULT_LLM["model"])

    def test_reasoning_replay_default_and_override(self):
        """reasoning_replay defaults to False; the config file can enable it."""
        self.assertIs(config.DEFAULT_LLM["reasoning_replay"], False)
        settings = config.load_llm_config("/no/such/file.json")
        self.assertIs(settings["reasoning_replay"], False)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"reasoning_replay": true}}', encoding="utf-8")
            self.assertIs(config.load_llm_config(p)["reasoning_replay"], True)

    def test_env_still_wins(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"model": "file-model"}}', encoding="utf-8")
            os.environ["OPENAI_MODEL"] = "env-model"
            settings = config.load_llm_config(p)
            self.assertEqual(settings["model"], "env-model")

    def test_bad_json_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text("not {valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_llm_config(p)

    def test_env_path_env_var(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "custom.json"
            p.write_text('{"llm": {"model": "via-env-path"}}', encoding="utf-8")
            os.environ["PYTHON_AGENT_HARNESS_CONFIG"] = str(p)
            settings = config.load_llm_config()
            self.assertEqual(settings["model"], "via-env-path")

    def test_mask_secret(self):
        self.assertEqual(config.mask_secret("sk-123"), "****")
        self.assertEqual(config.mask_secret(None), "(unset)")
        self.assertEqual(config.mask_secret(""), "(unset)")

    def test_config_path_defaults_to_global(self):
        """No explicit path and no env var -> the default config file."""
        self.assertEqual(config._config_path(), config.CONFIG_FILE)

    def test_config_path_expands_user(self):
        self.assertEqual(
            config._config_path("~/custom.json"),
            Path("~/custom.json").expanduser(),
        )

    def test_llm_must_be_object(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": "not-an-object"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_llm_config(p)

    def test_paths_bad_json_returns_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text("not {valid json", encoding="utf-8")
            self.assertEqual(config.load_paths_config(p), config.DEFAULT_PATHS)

    def test_paths_not_object_returns_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"paths": "nope"}', encoding="utf-8")
            self.assertEqual(config.load_paths_config(p), config.DEFAULT_PATHS)

    def test_paths_expanded_to_absolute(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"paths": {"context_paths": "~/ctx", "skill_paths": "rel/skills"}}',
                encoding="utf-8",
            )
            settings = config.load_paths_config(p)
            self.assertEqual(
                settings["context_paths"],
                (os.path.abspath(os.path.expanduser("~/ctx")),),
            )
            self.assertEqual(settings["skill_paths"], (os.path.abspath("rel/skills"),))

    def test_paths_settings_include_agent_and_command_dirs(self):
        """paths.agent_paths / paths.command_paths are expanded like the other
        path settings and default to empty (bundled dirs only)."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"paths": {"agent_paths": "~/agents", "command_paths": "rel/cmds"}}',
                encoding="utf-8",
            )
            settings = config.load_paths_config(p)
            self.assertEqual(
                settings["agent_paths"],
                (os.path.abspath(os.path.expanduser("~/agents")),),
            )
            self.assertEqual(settings["command_paths"], (os.path.abspath("rel/cmds"),))
            self.assertEqual(config.DEFAULT_PATHS["agent_paths"], ())
            self.assertEqual(config.DEFAULT_PATHS["command_paths"], ())

    def test_paths_accepts_a_list_of_dirs(self):
        """A list value yields every directory, in order, expanded."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"paths": {"skill_paths": ["~/a", "rel/b", "  ", 7, null]}}',
                encoding="utf-8",
            )
            settings = config.load_paths_config(p)
            self.assertEqual(
                settings["skill_paths"],
                (os.path.abspath(os.path.expanduser("~/a")), os.path.abspath("rel/b")),
            )

    def test_paths_empty_values_stay_unset(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"paths": {"context_paths": "   ", "skill_paths": null, "agent_paths": []}}',
                encoding="utf-8",
            )
            settings = config.load_paths_config(p)
            self.assertEqual(settings["context_paths"], ())
            self.assertEqual(settings["skill_paths"], ())
            self.assertEqual(settings["agent_paths"], ())

    def test_legacy_paths_keys_ignored_and_warned(self):
        """Pre-list key names are not read, but every non-null one is reported."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"paths": {"context_path": "~/ctx", "skill_path": null,'
                ' "command_path": ["a"], "command_paths": "b"}}',
                encoding="utf-8",
            )
            self.assertEqual(config.load_paths_config(p)["context_paths"], ())
            warnings = config.legacy_paths_warnings(p)
        self.assertEqual(len(warnings), 2)
        self.assertIn("paths.context_path is no longer supported", warnings[0])
        self.assertIn("rename it to paths.context_paths", warnings[0])
        self.assertIn("paths.command_path ", warnings[1])

    def test_legacy_paths_warnings_tolerate_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            self.assertEqual(config.legacy_paths_warnings(p), [])  # missing
            p.write_text("{not json", encoding="utf-8")
            self.assertEqual(config.legacy_paths_warnings(p), [])
            p.write_text('{"paths": ["x"]}', encoding="utf-8")
            self.assertEqual(config.legacy_paths_warnings(p), [])

    def test_resolve_dirs_expands_and_absolutizes(self):
        self.assertEqual(
            config.resolve_dirs(["~/a", Path("rel/b")]),
            [os.path.abspath(os.path.expanduser("~/a")), os.path.abspath("rel/b")],
        )
        self.assertEqual(config.resolve_dirs(None), [])

    def test_path_settings_accept_msys_drive_paths(self):
        """Git Bash users write /c/Users/x; it must reach the filesystem as native."""
        msys = "/c/Users/example/skills"
        native = msys_to_native(msys)
        self.assertEqual(config.resolve_dirs([msys]), [os.path.abspath(native)])
        self.assertEqual(config.expand_paths(msys), (os.path.abspath(native),))

    def test_config_path_accepts_msys_drive_path(self):
        msys = "/c/Users/example/config.json"
        self.assertEqual(config._config_path(msys), Path(msys_to_native(msys)))

    def test_env_config_path_accepts_msys_drive_path(self):
        msys = "/c/Users/example/config.json"
        with mock.patch.dict(os.environ, {"PYTHON_AGENT_HARNESS_CONFIG": msys}):
            self.assertEqual(config._config_path(), Path(msys_to_native(msys)))

    def test_template_contains_llm(self):
        self.assertIn('"llm"', config.render_config_template("/tmp/x.json"))
        self.assertIn("base_url", config.render_config_template("/tmp/x.json"))
        self.assertIn("reasoning_effort", config.render_config_template("/tmp/x.json"))
        self.assertIn('"stream"', config.render_config_template("/tmp/x.json"))
        self.assertIn('"subagent_llm"', config.render_config_template("/tmp/x.json"))
        self.assertIn('"context_windows"', config.render_config_template("/tmp/x.json"))

    def test_template_renders_to_valid_json(self):
        """`config --init` must emit a parseable file.

        Adding a section with a stray brace would still pass the
        substring assertions above while producing a config file nobody
        can load — so parse it, and check the sections are objects with
        the shape the loaders expect.
        """
        rendered = config.render_config_template("/tmp/x.json")
        data = json.loads(rendered)
        self.assertIsInstance(data, dict)
        for section in ("llm", "headless", "serve", "mcp", "paths"):
            self.assertIn(section, data, f"template lost the {section!r} section")
            self.assertIsInstance(data[section], dict)
        # Budget sections ship disabled, so a fresh template changes
        # nothing about how runs behave.
        for section in ("headless", "serve"):
            self.assertIsNone(data[section]["max_rounds"])
            self.assertIsNone(data[section]["timeout"])

    def test_template_paths_examples_are_inert(self):
        """The paths samples live under _examples: a fresh template keeps
        default discovery and raises no legacy-key warnings, while each
        sample stays a valid value once copied over."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(config.render_config_template(p), encoding="utf-8")
            self.assertEqual(config.load_paths_config(p), config.DEFAULT_PATHS)
            self.assertEqual(config.legacy_paths_warnings(p), [])
            examples = json.loads(p.read_text(encoding="utf-8"))["paths"]["_examples"]
        self.assertEqual(set(examples), set(config.DEFAULT_PATHS))
        for value in examples.values():
            self.assertTrue(config.expand_paths(value))

    def test_template_path_is_json_escaped(self):
        """A Windows-style path must not break the emitted JSON."""
        data = json.loads(config.render_config_template(r"C:\Users\x\config.json"))
        self.assertIn(r"C:\Users\x\config.json", data["_comment"])

    def test_missing_template_file_does_not_break_import(self):
        """The template is read on demand: a missing data file must only
        break `config --init`, not every import of the package."""
        with (
            mock.patch.object(config, "CONFIG_TEMPLATE_FILE", Path("/nonexistent/tpl.json")),
            self.assertRaises(OSError),
        ):
            config.render_config_template("/tmp/x.json")


class TestContextWindowsConfig(unittest.TestCase):
    """Config-file context-window overrides: loaded from the
    ``context_windows`` object, matched before the built-in table."""

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_missing_file_returns_empty(self):
        self.assertEqual(config.load_context_windows_config("/no/such/file.json"), [])

    def test_empty_section_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"model": "m"}}', encoding="utf-8")
            self.assertEqual(config.load_context_windows_config(p), [])

    def test_bad_json_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text("not {valid json", encoding="utf-8")
            self.assertEqual(config.load_context_windows_config(p), [])

    def test_overrides_loaded_in_order(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"context_windows": {"deepseek-v4": 1000000, "gpt-5": 400000}}',
                encoding="utf-8",
            )
            self.assertEqual(
                config.load_context_windows_config(p),
                [("deepseek-v4", 1000000), ("gpt-5", 400000)],
            )

    def test_comment_keys_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"context_windows": {"_comment": "hi", "kimi": 256000}}',
                encoding="utf-8",
            )
            self.assertEqual(config.load_context_windows_config(p), [("kimi", 256000)])

    def test_section_must_be_object(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": "nope"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_context_windows_config(p)

    def test_size_must_be_integer(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"m": "big"}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_context_windows_config(p)

    def test_bool_size_rejected(self):
        """True is an int subclass but not a valid token count."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"m": true}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_context_windows_config(p)

    def test_context_windows_zero_rejected(self):
        """A zero context window would cause a division-by-zero at runtime."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"m": 0}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_context_windows_config(p)

    def test_context_windows_negative_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"m": -1}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_context_windows_config(p)

    def test_get_context_window_precedence(self):
        """Config-file override -> CONTEXT_WINDOWS -> default."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"context_windows": {"deepseek-v4": 1000000, "gpt-4-turbo": 300000}}',
                encoding="utf-8",
            )
            self.assertEqual(config.get_context_window_for_model("deepseek-v4-flash", p), 1000000)
            # config-file match beats the built-in table
            self.assertEqual(config.get_context_window_for_model("gpt-4-turbo", p), 300000)
            # built-in table still applies when no override matches
            self.assertEqual(config.get_context_window_for_model("gpt-5-mini", p), 128000)
            self.assertEqual(config.get_context_window_for_model("kimi-k2.7-0613", p), 256000)
            # unknown model -> default
            self.assertEqual(
                config.get_context_window_for_model("unknown-model", p),
                config.DEFAULT_CONTEXT_WINDOW,
            )

    def test_get_context_window_case_insensitive(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"DeepSeek-V4": 1000000}}', encoding="utf-8")
            self.assertEqual(config.get_context_window_for_model("deepseek-v4-flash", p), 1000000)

    def test_get_context_window_provider_prefixed_name(self):
        """Provider-prefixed model names (e.g. "ZhipuAI/GLM-5.2") match
        their table entry via case-insensitive substring match."""
        # provider prefix + uppercase org, model name in the middle
        self.assertEqual(
            config.get_context_window_for_model("ZhipuAI/GLM-5.2", "/no/such/config.json"),
            1_000_000,
        )
        # lowercased provider prefix matches too
        self.assertEqual(
            config.get_context_window_for_model("zhipuai/glm-5.2", "/no/such/config.json"),
            1_000_000,
        )
        # plain model name still matches
        self.assertEqual(
            config.get_context_window_for_model("glm-5.2", "/no/such/config.json"),
            1_000_000,
        )
        # a different minor version must NOT hit the glm-5.2 entry
        self.assertEqual(
            config.get_context_window_for_model("ZhipuAI/GLM-5.3", "/no/such/config.json"),
            config.DEFAULT_CONTEXT_WINDOW,
        )
        # provider prefix must not break other families either
        self.assertEqual(
            config.get_context_window_for_model(
                "DeepSeek/deepseek-v4-flash", "/no/such/config.json"
            ),
            1_000_000,
        )

    def test_get_context_window_no_file(self):
        self.assertEqual(
            config.get_context_window_for_model("deepseek-v4", "/no/such/file.json"),
            1_000_000,
        )
        self.assertEqual(
            config.get_context_window_for_model("totally-unknown", "/no/such/file.json"),
            config.DEFAULT_CONTEXT_WINDOW,
        )


class TestSubagentLlmConfig(unittest.TestCase):
    """Sub-agent LLM settings: unset keys inherit the main settings
    (mirrors gptel-agent-harness-subagent-model)."""

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    MAIN = {
        "base_url": "https://api.main.example/v1",
        "api_key": "sk-main",
        "model": "big-model",
        "temperature": 0.0,
        "max_tokens": None,
        "timeout": 600.0,
        "reasoning_effort": "high",
        "stream": True,
        "reasoning_replay": True,
    }

    def test_inherits_main_when_unset(self):
        """No subagent_llm in the file: the resolved settings are
        exactly the main ones."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"model": "file-model"}}', encoding="utf-8")
            main = config.load_llm_config(p)
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertEqual(sub, main)

    def test_file_override_inherits_rest(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"llm": {"model": "main-model", "base_url": "https://a/v1",'
                ' "timeout": 30.0},'
                ' "subagent_llm": {"model": "cheap-model",'
                ' "base_url": "https://b/v1", "api_key": "sk-sub"}}',
                encoding="utf-8",
            )
            main = config.load_llm_config(p)
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertEqual(sub["model"], "cheap-model")
        self.assertEqual(sub["base_url"], "https://b/v1")
        self.assertEqual(sub["api_key"], "sk-sub")
        # unset keys inherit the main settings
        self.assertEqual(sub["timeout"], 30.0)
        self.assertEqual(sub["temperature"], main["temperature"])
        self.assertEqual(sub["stream"], main["stream"])

    def test_reasoning_replay_override_and_inheritance(self):
        """subagent_llm.reasoning_replay overrides the main value; when
        unset it inherits the main setting."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"llm": {"reasoning_replay": true}, "subagent_llm": {"reasoning_replay": false}}',
                encoding="utf-8",
            )
            main = config.load_llm_config(p)
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertIs(main["reasoning_replay"], True)
        self.assertIs(sub["reasoning_replay"], False)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"reasoning_replay": true}}', encoding="utf-8")
            main = config.load_llm_config(p)
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertIs(sub["reasoning_replay"], True)
        # a referenced models profile wins over explicit subagent_llm keys
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"llm": {"reasoning_replay": false},'
                ' "models": {"glm": {"model": "glm-4.7", "reasoning_replay": true}},'
                ' "subagent_llm": {"profile": "glm", "reasoning_replay": false}}',
                encoding="utf-8",
            )
            main = config.load_llm_config(p)
            sub = config.load_subagent_llm_config(p, main=main)
            overrides = config.load_subagent_overrides(p)
        self.assertIs(sub["reasoning_replay"], True)
        self.assertIs(overrides["reasoning_replay"], True)

    def test_env_wins_over_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"subagent_llm": {"model": "file-sub-model", "base_url": "https://file/v1"}}',
                encoding="utf-8",
            )
            main = config.load_llm_config(p)
            os.environ["OPENAI_SUBAGENT_MODEL"] = "env-sub-model"
            os.environ["OPENAI_SUBAGENT_BASE_URL"] = "https://env/v1"
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertEqual(sub["model"], "env-sub-model")
        self.assertEqual(sub["base_url"], "https://env/v1")

    def test_no_main_uses_code_defaults(self):
        """Without explicit main settings, the sub-agent resolution
        starts from the code defaults (like load_llm_config)."""
        sub = config.load_subagent_llm_config("/no/such/file.json")
        self.assertEqual(sub["model"], config.DEFAULT_LLM["model"])
        self.assertEqual(sub["base_url"], config.DEFAULT_LLM["base_url"])

    def test_bad_json_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text("not {valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_subagent_llm_config(p, main=dict(self.MAIN))

    def test_subagent_llm_must_be_object(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"subagent_llm": "nope"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_subagent_llm_config(p, main=dict(self.MAIN))

    def test_null_values_inherit(self):
        """Explicit null values in the file mean 'inherit', not 'reset'."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"subagent_llm": {"model": null, "api_key": null}}',
                encoding="utf-8",
            )
            sub = config.load_subagent_llm_config(p, main=dict(self.MAIN))
        self.assertEqual(sub["model"], self.MAIN["model"])
        self.assertEqual(sub["api_key"], self.MAIN["api_key"])

    def test_profile_applies_settings_from_models(self):
        """subagent_llm.profile reuses a named models profile: its
        settings override the main ones (and explicit subagent_llm
        keys); keys it leaves unset still inherit main."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"llm": {"model": "big-model", "base_url": "https://main/v1",'
                ' "reasoning_effort": "high", "temperature": 0.0},'
                ' "models": {"cheap": {"model": "cheap-model",'
                ' "base_url": "https://cheap/v1", "temperature": 0.7}},'
                ' "subagent_llm": {"profile": "cheap"}}',
                encoding="utf-8",
            )
            main = config.load_llm_config(p)
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertEqual(sub["model"], "cheap-model")
        self.assertEqual(sub["base_url"], "https://cheap/v1")
        self.assertEqual(sub["temperature"], 0.7)
        # keys the profile does not set inherit main
        self.assertEqual(sub["reasoning_effort"], "high")

    def test_profile_wins_over_explicit_subagent_keys(self):
        """A referenced profile's settings take precedence over explicit
        subagent_llm keys (same precedence as llm vs models)."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"llm": {"model": "big-model", "base_url": "https://main/v1"},'
                ' "models": {"cheap": {"model": "cheap-model",'
                ' "base_url": "https://cheap/v1", "temperature": 0.7}},'
                ' "subagent_llm": {"profile": "cheap", "model": "explicit-model",'
                ' "temperature": 0.2}}',
                encoding="utf-8",
            )
            main = config.load_llm_config(p)
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertEqual(sub["model"], "cheap-model")
        self.assertEqual(sub["base_url"], "https://cheap/v1")
        self.assertEqual(sub["temperature"], 0.7)

    def test_profile_unknown_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"models": {"a": {"model": "m"}}, "subagent_llm": {"profile": "nope"}}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                config.load_subagent_llm_config(p, main=dict(self.MAIN))

    def test_profile_env_still_wins(self):
        """OPENAI_SUBAGENT_* env vars beat a referenced profile."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"models": {"cheap": {"model": "cheap-model",'
                ' "base_url": "https://cheap/v1"}},'
                ' "subagent_llm": {"profile": "cheap"}}',
                encoding="utf-8",
            )
            main = config.load_llm_config(p)
            os.environ["OPENAI_SUBAGENT_MODEL"] = "env-sub-model"
            sub = config.load_subagent_llm_config(p, main=main)
        self.assertEqual(sub["model"], "env-sub-model")
        self.assertEqual(sub["base_url"], "https://cheap/v1")


class TestConfigCli(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_config_init_and_show(self):
        from python_agent_harness.entry.cli import main

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            rc = main(["config", "--init", "--path", str(p)])
            self.assertEqual(rc, 0)
            self.assertTrue(p.exists())
            rc = main(["config", "--path", str(p)])
            self.assertEqual(rc, 0)

    def test_config_show_subagent_llm_line(self):
        """config output reports the effective sub-agent LLM: a summary
        line when it differs from the main LLM, an inherit note when it
        matches."""
        import io
        from contextlib import redirect_stdout

        from python_agent_harness.entry.cli import main

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"llm": {"model": "main-model"},'
                ' "subagent_llm": {"model": "cheap-model",'
                ' "api_key": "sk-sub"}}',
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["config", "--path", str(p)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("subagent_llm: model=cheap-model", out)
            self.assertIn("subagent_llm:", out)
            self.assertIn("api_key=****", out)

            # unset subagent_llm -> "(inherits main)"
            p.write_text('{"llm": {"model": "main-model"}}', encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["config", "--path", str(p)])
            self.assertEqual(rc, 0)
            self.assertIn("subagent_llm: (inherits main)", buf.getvalue())

    def test_config_init_refuses_overwrite(self):
        import io
        from contextlib import redirect_stdout

        from python_agent_harness.entry.cli import main

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {}}', encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["config", "--init", "--path", str(p)])
            self.assertEqual(rc, 1)
            self.assertIn("delete it first", buf.getvalue())

    @unittest.skipIf(os.name == "nt", "POSIX permission bits")
    def test_config_init_is_private(self):
        """The template holds the API key: file 0o600, new dir 0o700,
        regardless of a permissive umask."""
        import io
        import stat
        from contextlib import redirect_stdout

        from python_agent_harness.entry.cli import main

        old_umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "newdir" / "config.json"
                with redirect_stdout(io.StringIO()):
                    rc = main(["config", "--init", "--path", str(p)])
                self.assertEqual(rc, 0)
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(p.parent.stat().st_mode), 0o700)
                self.assertIn('"api_key"', p.read_text(encoding="utf-8"))
        finally:
            os.umask(old_umask)

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_config_init_refuses_symlink(self):
        """A (dangling) symlink at the config path is refused, never
        followed: the template must not land in the link's target."""
        import io
        from contextlib import redirect_stdout

        from python_agent_harness.entry.cli import main

        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "elsewhere.json"
            p = Path(d) / "config.json"
            p.symlink_to(target)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["config", "--init", "--path", str(p)])
            self.assertEqual(rc, 1)
            self.assertIn("delete it first", buf.getvalue())
            self.assertFalse(target.exists())

    def test_config_show_missing_file_message(self):
        """config with a nonexistent path prints a hint, falls back to
        defaults, and still exits 0."""
        import io
        from contextlib import redirect_stdout

        from python_agent_harness.entry.cli import main

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "missing.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["config", "--path", str(p)])
            self.assertEqual(rc, 0)
            self.assertIn("file does not exist yet", buf.getvalue())
            self.assertIn("gpt-5-mini", buf.getvalue())  # default model shown

    def test_config_flag_both_positions(self):
        """--config must work both before and after the subcommand."""
        from python_agent_harness.entry.cli import build_parser

        parser = build_parser()
        before = parser.parse_args(["--config", "/x.json", "run", "--project", "/tmp"])
        self.assertEqual(before.config, "/x.json")
        after = parser.parse_args(["run", "--project", "/tmp", "--config", "/x.json"])
        self.assertEqual(after.config, "/x.json")
        plain = parser.parse_args(["config"])
        self.assertIsNone(plain.config)

    def test_no_stream_flag(self):
        """--no-stream must be accepted on run and default to off."""
        from python_agent_harness.entry.cli import build_parser

        parser = build_parser()
        off = parser.parse_args(["run", "--project", "/tmp", "--no-stream"])
        self.assertTrue(off.no_stream)
        on = parser.parse_args(["run", "--project", "/tmp"])
        self.assertFalse(on.no_stream)


class TestHeadlessLimitsConfig(unittest.TestCase):
    """Config-file unattended-run limits: the ``headless`` object with
    ``max_rounds``/``timeout`` (server-side defaults for headless runs)."""

    def _write(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        self.addCleanup(os.unlink, path)
        return path

    def test_missing_section_yields_none(self):
        self.assertEqual(config.load_headless_limits(self._write("{}")), (None, None))

    def test_rounds_and_timeout_loaded(self):
        path = self._write('{"headless": {"max_rounds": 25, "timeout": 300.5}}')
        self.assertEqual(config.load_headless_limits(path), (25, 300.5))

    def test_zero_and_negative_disable(self):
        path = self._write('{"headless": {"max_rounds": 0, "timeout": -5}}')
        self.assertEqual(config.load_headless_limits(path), (None, None))

    def test_null_values_disable(self):
        path = self._write('{"headless": {"max_rounds": null, "timeout": null}}')
        self.assertEqual(config.load_headless_limits(path), (None, None))

    def test_missing_file_yields_none(self):
        self.assertEqual(config.load_headless_limits("/no/such/config.json"), (None, None))

    def test_bool_rejected(self):
        path = self._write('{"headless": {"max_rounds": true}}')
        with self.assertRaises(ValueError):
            config.load_headless_limits(path)

    def test_string_rejected(self):
        path = self._write('{"headless": {"timeout": "soon"}}')
        with self.assertRaises(ValueError):
            config.load_headless_limits(path)

    def test_non_object_section_rejected(self):
        path = self._write('{"headless": [1]}')
        with self.assertRaises(ValueError):
            config.load_headless_limits(path)

    def test_template_documents_section(self):
        self.assertIn('"headless"', config.render_config_template("/tmp/x.json"))


class TestCompactionKeepPromptsConfig(unittest.TestCase):
    """The ``compaction.keep_prompts`` cap: how many of the most recent
    user prompts survive compaction (0 keeps every prompt).

    Mirrors ``load_max_nudges`` semantics: missing file/section or
    unreadable JSON falls back to the code default; a malformed section,
    non-integer, or negative value raises ValueError.
    """

    def _write(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        self.addCleanup(os.unlink, path)
        return path

    def test_missing_section_yields_default(self):
        self.assertEqual(
            config.load_compaction_keep_prompts(self._write("{}")),
            config.COMPACTION_KEEP_PROMPTS,
        )

    def test_cap_loaded(self):
        path = self._write('{"compaction": {"keep_prompts": 10}}')
        self.assertEqual(config.load_compaction_keep_prompts(path), 10)

    def test_null_yields_default(self):
        path = self._write('{"compaction": {"keep_prompts": null}}')
        self.assertEqual(
            config.load_compaction_keep_prompts(path),
            config.COMPACTION_KEEP_PROMPTS,
        )

    def test_missing_file_yields_default(self):
        self.assertEqual(
            config.load_compaction_keep_prompts("/no/such/config.json"),
            config.COMPACTION_KEEP_PROMPTS,
        )

    def test_zero_disables_cap(self):
        path = self._write('{"compaction": {"keep_prompts": 0}}')
        self.assertEqual(config.load_compaction_keep_prompts(path), 0)

    def test_bool_rejected(self):
        path = self._write('{"compaction": {"keep_prompts": true}}')
        with self.assertRaises(ValueError):
            config.load_compaction_keep_prompts(path)

    def test_string_rejected(self):
        path = self._write('{"compaction": {"keep_prompts": "5"}}')
        with self.assertRaises(ValueError):
            config.load_compaction_keep_prompts(path)

    def test_negative_rejected(self):
        path = self._write('{"compaction": {"keep_prompts": -1}}')
        with self.assertRaises(ValueError):
            config.load_compaction_keep_prompts(path)

    def test_non_object_section_rejected(self):
        path = self._write('{"compaction": [1]}')
        with self.assertRaises(ValueError):
            config.load_compaction_keep_prompts(path)

    def test_template_documents_section(self):
        self.assertIn('"compaction"', config.render_config_template("/tmp/x.json"))


class TestServeLimitsConfig(unittest.TestCase):
    """The ``serve`` section: per-run budgets for the resident server.

    Same keys and semantics as ``headless`` (both delegate to
    ``_load_limits``), but scoped to each ``submit`` rather than to a
    one-shot process.
    """

    def _write(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        self.addCleanup(os.unlink, path)
        return path

    def test_missing_section_yields_none(self):
        self.assertEqual(config.load_serve_limits(self._write("{}")), (None, None))

    def test_rounds_and_timeout_loaded(self):
        path = self._write('{"serve": {"max_rounds": 40, "timeout": 900.0}}')
        self.assertEqual(config.load_serve_limits(path), (40, 900.0))

    def test_zero_and_negative_disable(self):
        path = self._write('{"serve": {"max_rounds": 0, "timeout": -5}}')
        self.assertEqual(config.load_serve_limits(path), (None, None))

    def test_null_values_disable(self):
        path = self._write('{"serve": {"max_rounds": null, "timeout": null}}')
        self.assertEqual(config.load_serve_limits(path), (None, None))

    def test_missing_file_yields_none(self):
        self.assertEqual(config.load_serve_limits("/no/such/config.json"), (None, None))

    def test_bool_rejected(self):
        path = self._write('{"serve": {"max_rounds": true}}')
        with self.assertRaises(ValueError):
            config.load_serve_limits(path)

    def test_string_rejected(self):
        path = self._write('{"serve": {"timeout": "soon"}}')
        with self.assertRaises(ValueError):
            config.load_serve_limits(path)

    def test_non_object_section_rejected(self):
        path = self._write('{"serve": [1]}')
        with self.assertRaises(ValueError):
            config.load_serve_limits(path)

    def test_error_message_names_the_right_section(self):
        """The shared loader must not blame the wrong section."""
        path = self._write('{"serve": {"max_rounds": "x"}}')
        with self.assertRaises(ValueError) as ctx:
            config.load_serve_limits(path)
        self.assertIn("serve.max_rounds", str(ctx.exception))
        self.assertNotIn("headless", str(ctx.exception))

    def test_sections_are_independent(self):
        path = self._write('{"headless": {"max_rounds": 3}, "serve": {"max_rounds": 40}}')
        self.assertEqual(config.load_headless_limits(path), (3, None))
        self.assertEqual(config.load_serve_limits(path), (40, None))

    def test_unreadable_json_yields_none(self):
        """A broken config file must not block startup for limits.

        ``_read_config`` raises ValueError on malformed JSON; the
        shared loader swallows it and reports "no budget" so the real
        config error surfaces from the LLM-settings loader instead.
        """
        path = self._write("{not json")
        self.assertEqual(config.load_serve_limits(path), (None, None))
        self.assertEqual(config.load_headless_limits(path), (None, None))

    def test_template_documents_section(self):
        self.assertIn('"serve"', config.render_config_template("/tmp/x.json"))


class TestNonObjectSections(unittest.TestCase):
    """A section that is present but not an object is an error, not "unset".

    Falsy values are the trap: ``"llm": []`` used to be read as "no llm
    section", which dropped the configured endpoint and key and
    re-resolved both from the defaults and the environment — silently
    sending traffic (and a real key) to api.openai.com.
    """

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _write(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        self.addCleanup(os.unlink, path)
        return path

    def test_falsy_llm_section_rejected(self):
        for value in ("[]", '""', "0", "false"):
            with self.subTest(value=value):
                path = self._write(f'{{"llm": {value}}}')
                with self.assertRaises(ValueError) as ctx:
                    config.load_llm_config(path)
                self.assertIn("llm must be an object", str(ctx.exception))

    def test_truthy_non_object_llm_section_rejected(self):
        for value in ("[1]", '"x"', "1"):
            with self.subTest(value=value):
                path = self._write(f'{{"llm": {value}}}')
                with self.assertRaises(ValueError) as ctx:
                    config.load_llm_config(path)
                self.assertIn("llm must be an object", str(ctx.exception))

    def test_falsy_llm_section_does_not_fall_back_to_public_endpoint(self):
        """The reported worst case: a dropped section plus an env key."""
        os.environ["OPENAI_API_KEY"] = "sk-test"
        path = self._write('{"llm": []}')
        with self.assertRaises(ValueError):
            config.load_llm_config(path)

    def test_falsy_subagent_section_rejected(self):
        for value in ("[]", '""', "0", "false"):
            with self.subTest(value=value):
                path = self._write(f'{{"subagent_llm": {value}}}')
                for loader in (
                    config.load_subagent_overrides,
                    config.load_subagent_llm_config,
                ):
                    with self.assertRaises(ValueError) as ctx:
                        loader(path)
                    self.assertIn("subagent_llm must be an object", str(ctx.exception))

    def test_falsy_headless_section_rejected(self):
        for value in ("[]", '""', "0", "false"):
            with self.subTest(value=value):
                path = self._write(f'{{"headless": {value}}}')
                with self.assertRaises(ValueError) as ctx:
                    config.load_headless_limits(path)
                self.assertIn("headless must be an object", str(ctx.exception))

    def test_falsy_serve_section_rejected(self):
        path = self._write('{"serve": []}')
        with self.assertRaises(ValueError) as ctx:
            config.load_serve_limits(path)
        self.assertIn("serve must be an object", str(ctx.exception))

    def test_null_sections_still_mean_unset(self):
        path = self._write('{"llm": null, "subagent_llm": null, "headless": null}')
        self.assertEqual(config.load_llm_config(path)["base_url"], config.DEFAULT_LLM["base_url"])
        self.assertEqual(config.load_subagent_overrides(path), {})
        self.assertEqual(config.load_headless_limits(path), (None, None))


#: Environment that steers the platform default directory.
_LOCATION_ENV = (
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "HOME",
    "USERPROFILE",
    "PYTHON_AGENT_HARNESS_CONFIG",
    "LLM_LOG_ENABLED",
)


@contextlib.contextmanager
def _platform(platform: str, env: dict[str, str], home: str):
    """Reload ``config`` as if running on PLATFORM with ENV and HOME.

    The default locations are module constants computed once at import, so
    they can only be exercised by reloading under a patched environment.
    The previous module state is restored on exit.
    """
    saved = {k: os.environ.get(k) for k in _LOCATION_ENV}
    saved_session_dir = config.SESSION_DIR  # reload() resets it
    for key in _LOCATION_ENV:
        os.environ.pop(key, None)
    os.environ.update(env)
    patches = [
        mock.patch.object(sys, "platform", platform),
        mock.patch.object(Path, "home", classmethod(lambda cls: Path(home))),
    ]
    try:
        for patch in patches:
            patch.start()
        importlib.reload(config)
        yield config
    finally:
        for patch in reversed(patches):
            patch.stop()
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        importlib.reload(config)
        config.SESSION_DIR = saved_session_dir  # keep the test sandbox


class TestDefaultConfigLocation(unittest.TestCase):
    """The OS decides where the default config file lives.

    A regression here is silent: the tool starts, loads code defaults, and
    the user's real file is never read.
    """

    def test_windows_uses_appdata_roaming(self):
        env = {"APPDATA": r"D:\roaming", "LOCALAPPDATA": r"D:\local"}
        with _platform("win32", env, r"D:\home") as cfg:
            self.assertEqual(cfg.CONFIG_DIR, Path(r"D:\roaming") / "python-agent-harness")
            self.assertEqual(
                cfg.CONFIG_FILE, Path(r"D:\roaming") / "python-agent-harness" / "config.json"
            )

    def test_windows_sessions_use_localappdata(self):
        env = {"APPDATA": r"D:\roaming", "LOCALAPPDATA": r"D:\local"}
        with _platform("win32", env, r"D:\home") as cfg:
            self.assertEqual(
                cfg.SESSION_DIR / cfg.SESSION_SUBDIR,
                Path(r"D:\local") / "python-agent-harness" / "sessions",
            )

    def test_windows_prefers_xdg_config_home(self):
        env = {"APPDATA": r"D:\roaming", "XDG_CONFIG_HOME": r"D:\xdg"}
        with _platform("win32", env, r"D:\home") as cfg:
            self.assertEqual(cfg.CONFIG_DIR, Path(r"D:\xdg") / "python-agent-harness")

    def test_windows_prefers_xdg_data_home_for_sessions(self):
        env = {"LOCALAPPDATA": r"D:\local", "XDG_DATA_HOME": r"D:\xdgdata"}
        with _platform("win32", env, r"D:\home") as cfg:
            self.assertEqual(
                cfg.SESSION_DIR / cfg.SESSION_SUBDIR,
                Path(r"D:\xdgdata") / "python-agent-harness" / "sessions",
            )

    def test_windows_falls_back_to_home_when_appdata_missing(self):
        with _platform("win32", {}, r"D:\home") as cfg:
            self.assertEqual(
                cfg.CONFIG_FILE,
                Path(r"D:\home") / "AppData" / "Roaming" / "python-agent-harness" / "config.json",
            )

    def test_posix_uses_dot_config(self):
        with _platform("linux", {}, "/home/me") as cfg:
            self.assertEqual(cfg.CONFIG_DIR, Path("/home/me/.config/python-agent-harness"))
            self.assertEqual(
                cfg.CONFIG_FILE, Path("/home/me/.config/python-agent-harness/config.json")
            )

    def test_posix_sessions_use_local_share(self):
        with _platform("linux", {}, "/home/me") as cfg:
            self.assertEqual(
                cfg.SESSION_DIR / cfg.SESSION_SUBDIR,
                Path("/home/me/.local/share/python-agent-harness/sessions"),
            )

    def test_posix_prefers_xdg_dirs(self):
        env = {"XDG_CONFIG_HOME": "/xdg/cfg", "XDG_DATA_HOME": "/xdg/data"}
        with _platform("linux", env, "/home/me") as cfg:
            self.assertEqual(cfg.CONFIG_FILE, Path("/xdg/cfg/python-agent-harness/config.json"))
            self.assertEqual(
                cfg.SESSION_DIR / cfg.SESSION_SUBDIR,
                Path("/xdg/data/python-agent-harness/sessions"),
            )

    def test_macos_matches_posix_layout(self):
        with _platform("darwin", {}, "/Users/me") as cfg:
            self.assertEqual(
                cfg.CONFIG_FILE, Path("/Users/me/.config/python-agent-harness/config.json")
            )

    def test_windows_and_posix_disagree(self):
        """Guard against collapsing to one branch: the two platforms must differ."""
        with _platform("win32", {"APPDATA": r"C:\r"}, r"C:\home") as cfg:
            windows = cfg.CONFIG_FILE
        with _platform("linux", {}, "/home/me") as cfg:
            posix = cfg.CONFIG_FILE
        self.assertNotEqual(windows, posix)
        self.assertNotIn("AppData", str(posix))
        self.assertNotIn(".config", str(windows))


class TestDefaultConfigFileIsLoaded(unittest.TestCase):
    """A config file sitting at the default location must be the one applied.

    Regression: a stale file at the default path won over the user's real
    config held elsewhere, so the CLI silently ran with code defaults.
    """

    def _write(self, path: Path, model: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"llm": {"base_url": "https://example.test/v1", "model": model}}),
            encoding="utf-8",
        )

    def test_default_file_is_read_without_explicit_path(self):
        with (
            tempfile.TemporaryDirectory() as d,
            _platform("linux", {"XDG_CONFIG_HOME": d}, "/home/me") as cfg,
        ):
            self._write(cfg.CONFIG_FILE, "from-default-file")
            self.assertEqual(cfg._config_path(), cfg.CONFIG_FILE)
            self.assertEqual(cfg.load_llm_config()["model"], "from-default-file")

    def test_windows_default_file_is_read_without_explicit_path(self):
        with (
            tempfile.TemporaryDirectory() as d,
            _platform("win32", {"APPDATA": d}, r"D:\home") as cfg,
        ):
            self._write(cfg.CONFIG_FILE, "from-appdata")
            self.assertEqual(cfg.load_llm_config()["model"], "from-appdata")

    def test_missing_default_file_falls_back_to_code_defaults(self):
        with (
            tempfile.TemporaryDirectory() as d,
            _platform("linux", {"XDG_CONFIG_HOME": d}, "/home/me") as cfg,
        ):
            self.assertFalse(cfg.CONFIG_FILE.exists())
            self.assertEqual(cfg.load_llm_config()["base_url"], "https://api.openai.com/v1")

    def test_explicit_config_wins_over_default_file(self):
        """What bit the user: --config pointed at an old copy and silently won."""
        with (
            tempfile.TemporaryDirectory() as d,
            _platform("linux", {"XDG_CONFIG_HOME": d}, "/home/me") as cfg,
        ):
            self._write(cfg.CONFIG_FILE, "default-model")
            other = Path(d) / "old-copy.json"
            self._write(other, "stale-model")
            self.assertEqual(cfg.load_llm_config()["model"], "default-model")
            self.assertEqual(cfg.load_llm_config(other)["model"], "stale-model")

    def test_env_var_wins_over_default_file(self):
        with (
            tempfile.TemporaryDirectory() as d,
            _platform("linux", {"XDG_CONFIG_HOME": d}, "/home/me") as cfg,
        ):
            self._write(cfg.CONFIG_FILE, "default-model")
            other = Path(d) / "env.json"
            self._write(other, "env-model")
            with mock.patch.dict(os.environ, {"PYTHON_AGENT_HARNESS_CONFIG": str(other)}):
                self.assertEqual(cfg.load_llm_config()["model"], "env-model")


class TestPlatformReloadKeepsSessionDir(unittest.TestCase):
    """_platform() reloads ``config``; SESSION_DIR must survive it.

    Otherwise every later module's auto-save lands in the real
    session dir instead of the tests/support/session_sandbox.py one.
    """

    def test_session_dir_survives_reload(self):
        """A sandbox redirect set before the context must still hold after."""
        with tempfile.TemporaryDirectory() as d:
            before = config.SESSION_DIR
            config.SESSION_DIR = Path(d)
            try:
                with _platform("linux", {"XDG_DATA_HOME": "/data"}, "/home/me"):
                    pass
                self.assertEqual(config.SESSION_DIR, Path(d))
            finally:
                config.SESSION_DIR = before


class TestLlmLogEnvToggle(unittest.TestCase):
    """LLM_LOG_ENABLED env var enables the interaction log at import time.

    LLM_LOG_ENABLED is a module constant read from the environment once,
    so it is exercised by reloading ``config`` under a patched env — the
    same pattern as the platform-location tests.
    """

    def _reload(self, env: dict[str, str]) -> bool:
        """Return LLM_LOG_ENABLED as seen under ENV.

        The value must be read inside the try: the finally block restores
        the environment and reloads again, so the module state is already
        reset by the time the caller would observe it.
        """
        saved = os.environ.get("LLM_LOG_ENABLED")
        saved_session_dir = config.SESSION_DIR  # reload() resets it
        if "LLM_LOG_ENABLED" in env:
            os.environ["LLM_LOG_ENABLED"] = env["LLM_LOG_ENABLED"]
        else:
            os.environ.pop("LLM_LOG_ENABLED", None)
        try:
            importlib.reload(config)
            return config.LLM_LOG_ENABLED
        finally:
            if saved is None:
                os.environ.pop("LLM_LOG_ENABLED", None)
            else:
                os.environ["LLM_LOG_ENABLED"] = saved
            importlib.reload(config)
            config.SESSION_DIR = saved_session_dir  # keep the test sandbox

    def test_unset_is_disabled(self):
        self.assertIs(self._reload({}), False)

    def test_truthy_values_enable(self):
        for value in ("1", "true", "TRUE", "yes", "on", " True "):
            with self.subTest(value=value):
                self.assertIs(self._reload({"LLM_LOG_ENABLED": value}), True)

    def test_falsy_values_disable(self):
        for value in ("0", "false", "no", "off", ""):
            with self.subTest(value=value):
                self.assertIs(self._reload({"LLM_LOG_ENABLED": value}), False)


if __name__ == "__main__":
    unittest.main()
