"""Windows Edit tool: prefer Git Bash's GNU ``patch``, fall back to
``EditMac``'s pure-Python applier.

Git Bash ships GNU ``patch``, so diff mode runs ``patch --forward``
exactly like POSIX whenever it is on PATH; without it, the inherited
applier takes over (it exists for macOS's broken BSD ``patch``, but
keeps Windows working too).  The tool name stays ``Edit`` so callers,
the registry and the plan-mode guard are platform-independent.
"""

from __future__ import annotations

import shutil

from .base import ToolContext
from .edit import Edit
from .edit_mac import EditMac


class EditWin(EditMac):
    """Edit that runs GNU patch when available, else the Python applier."""

    def _apply_patch(self, path: str, cwd: str, diff: str, ctx: ToolContext) -> str:
        if shutil.which("patch"):
            return Edit._apply_patch(self, path, cwd, diff, ctx)
        return super()._apply_patch(path, cwd, diff, ctx)
