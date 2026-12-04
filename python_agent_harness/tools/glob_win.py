"""Windows Glob tool: ``git ls-files`` inside git repos, pure-Python walk
outside (Windows has neither ``tree`` nor a compatible ``find``)."""

from __future__ import annotations

import fnmatch
import os
import time

from .base import ToolContext, resolve_path
from .filesystem import _git_root, _natnump, _spool
from .glob import GlobTool

_TIME_LIMIT = 60.0  # seconds, as the CLI fallbacks' subprocess timeout


class GlobWin(GlobTool):
    def _walk_fallback(self, pattern: str, base: str, depth: object) -> str:
        """Same results as the ``find``/``tree`` fallbacks: hidden entries
        skipped, case-insensitive, newest first; each real directory is
        visited once so symlink loops terminate."""
        max_depth = depth if _natnump(depth) else None
        matches: list[tuple[float, str]] = []
        seen: set[str] = set()
        deadline = time.monotonic() + _TIME_LIMIT
        timed_out = False
        pattern = pattern.lower()

        for dirpath, dirnames, filenames in os.walk(base, followlinks=True):
            if time.monotonic() >= deadline:
                timed_out = True
                break
            real = os.path.realpath(dirpath)
            if real in seen:
                dirnames.clear()
                continue
            seen.add(real)
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]

            # files at exactly max_depth are excluded, like the git path and `tree -L`
            if max_depth is not None:
                rel = os.path.relpath(dirpath, base)
                cur_depth = 0 if rel == "." else 1 + rel.count(os.sep)
                if cur_depth >= max_depth:
                    dirnames.clear()
                    continue

            for name in filenames:
                if name.startswith(".") or not fnmatch.fnmatchcase(name.lower(), pattern):
                    continue
                full = os.path.join(dirpath, name)
                try:
                    mtime = os.path.getmtime(full)
                except OSError:
                    mtime = 0.0
                matches.append((mtime, full.replace(os.sep, "/")))

        matches.sort(key=lambda t: t[0], reverse=True)
        out = "\n".join(path for _, path in matches)
        if timed_out:
            out += f"\n[search stopped after {_TIME_LIMIT:.0f}s; results are incomplete]"
        if not out:
            return ""
        return _spool(out + "\n", "glob")

    def run(self, args: dict, ctx: ToolContext) -> str:
        pattern = args.get("pattern") or ""
        if not pattern:
            return "Error: pattern must not be empty"
        path = args.get("path")
        if path:
            path = resolve_path(path, ctx.cwd)
            if not (os.path.isdir(path) and os.access(path, os.R_OK)):
                return f"Error: path {path} is not readable"
        else:
            path = ctx.cwd
        base = os.path.realpath(path)
        depth = args.get("depth")

        git_root = _git_root(base)
        if git_root:
            return super().run(args, ctx)
        return self._walk_fallback(pattern, base, depth)
