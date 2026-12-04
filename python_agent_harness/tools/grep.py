"""Grep tool: git grep, then rg, then plain grep.

Grep mirrors `gptel-agent-harness-tools--grep`: git grep (passing the
regex via `-e`), then rg, then plain grep.  Oversized results are
spilled to a temp file (see `filesystem._spool`), so no matches are
ever silently lost.
"""

from __future__ import annotations

import os
import shutil
import subprocess

from .base import Tool, ToolContext, resolve_path
from .filesystem import _git_root, _spool


class Grep(Tool):
    name = "Grep"
    is_readonly = True
    instructions = """\
**When to use `Grep`:**
- Fast content search tool that works with any codebase size
- Searches file contents using regular expressions
- Supports full regex syntax (eg. "log.*Error", "function\\s+\\w+", etc.)
- Filter files by pattern with the include parameter (eg. "*.js", "*.{ts,tsx}")
- Returns file paths and line numbers with matching lines
- Quick, focused searches with expected results <20 matches

**When NOT to use `Grep`:**
- Searching for files by name → use `Glob`
- Reading known file contents → use `Read`
- open-ended search that may require multiple rounds of globbing and grepping → use `Agent`

**How to use `Grep`:**
- Supports full regex syntax (ripgrep-based)
- Can specify directory path and glob to narrow scope
- Use `context_lines` parameter to see surrounding lines
- Can perform multiple focused grep searches in parallel
"""
    description = (
        "Search file contents with a regular expression. "
        "Use this for content search; use Glob for filename search. "
        "Oversized results are spilled to a temp file (see the 'Stored in:' "
        "path); use Read to view the full output."
    )
    parameters = {
        "type": "object",
        "properties": {
            "regex": {"type": "string", "description": "Regular expression to search for"},
            "path": {"type": "string", "description": "File or directory to search in"},
            "glob": {"type": "string", "description": "Optional file pattern filter (e.g. *.py)"},
            "context_lines": {
                "type": "integer",
                "description": "Lines of context (0-15)",
                "maximum": 15,
            },
        },
        "required": ["regex", "path"],
    }

    # git grep regex dialect: PCRE here (also Git for Windows); GrepMac
    # overrides both hooks (Apple's git is built without PCRE).
    git_regex_flag = "-P"

    def _git_regex(self, regex: str) -> str:
        """REGEX as passed to ``git grep`` (translated for its dialect)."""
        return regex

    def run(self, args: dict, ctx: ToolContext) -> str:
        regex = args["regex"]
        path = resolve_path(args["path"], ctx.cwd)
        if not os.path.isdir(path) and not os.path.isfile(path):
            return f"Error: path {args['path']} is not readable"
        glob = args.get("glob")
        context = args.get("context_lines")
        if context is not None:
            context = max(0, min(15, int(context)))

        git_root = _git_root(path)
        if git_root:
            rel = os.path.relpath(path, git_root)
            pathspec = rel.replace(os.sep, "/")
            if glob and os.path.isdir(path):
                pathspec = os.path.join(rel, glob).replace(os.sep, "/")
            cmd = [
                "git",
                "grep",
                "--line-number",
                "--no-color",
                "--max-count=1000",
                "--untracked",
                self.git_regex_flag,
                "-e",
                self._git_regex(regex),
                "--",
                pathspec,
            ]
            if context:
                cmd = cmd[:3] + [f"-C{context}"] + cmd[3:]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=git_root,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired):
                proc = None
            if proc is not None and proc.returncode in (0, 1):
                return _grep_out(proc, "git")
        # git grep unavailable or failed: rg, then plain grep, with the
        # ORIGINAL regex (rg speaks PCRE-like syntax natively)
        return self._fallback_rg_grep(regex, path, glob, context)

    def _fallback_rg_grep(
        self, regex: str, path: str, glob: str | None, context: int | None
    ) -> str:
        """rg → grep fallback chain (no git grep).

        Runs after the git grep attempt fails or when PATH is not in a
        git repository (both platforms).
        """
        if shutil.which("rg"):
            cmd = [
                "rg",
                "--sort=modified",
                "--max-count=1000",
                "--heading",
                "--line-number",
                "-e",
                regex,
                path,
            ]
            if context:
                cmd = cmd[:1] + [f"--context={context}"] + cmd[1:]
            if glob:
                cmd = cmd[:1] + [f"--glob={glob}"] + cmd[1:]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired):
                proc = None
            if proc is not None and proc.returncode in (0, 1):
                return _grep_out(proc, "rg")
        if shutil.which("grep"):
            # -E: without it grep uses POSIX *basic* regex, where | + ? ( )
            # are literals -- "foo|bar" would silently match nothing, while
            # git grep -P and rg treat it as alternation.  -E is portable
            # (GNU and BSD/macOS grep).
            cmd = [
                "grep",
                "--recursive",
                "-E",
                "--max-count=1000",
                "--line-number",
                "--regexp",
                regex,
                path,
            ]
            if context:
                cmd = cmd[:1] + [f"--context={context}"] + cmd[1:]
            if glob:
                cmd = cmd[:1] + [f"--include={glob}"] + cmd[1:]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired):
                proc = None
            if proc is not None:
                return _grep_out(proc, "grep")
        return "Error: ripgrep/grep/git-grep not available, this tool cannot be used"


def _grep_out(proc: subprocess.CompletedProcess, backend: str) -> str:
    text = proc.stdout
    if proc.returncode >= 2:
        text = f"Error: search failed with exit-code {proc.returncode}.  Tool output:\n\n{text}"
    return _spool(text, "grep")
