"""Windows Edit tool: Windows has no GNU ``patch``, so diff mode uses
``EditMac``'s pure-Python applier.

Git Bash actually ships GNU ``patch``, but using it here needs extra
work to stay correct: the MSYS2 build defaults to text-mode I/O, so an
LF model diff applied to a CRLF file "succeeds" while silently
rewriting every line ending in the whole file to LF (native Linux GNU
patch instead fails the hunk loudly -- ``different line endings`` --
and leaves the file untouched).  Doing it right means converting the
diff to CRLF and passing ``patch --binary`` on raw bytes, plus routing
mixed-ending files and directory diffs to a fallback anyway.  Rather
than carry that machinery for a parity win, we inherit the Python
applier: it matches hunks structurally, preserves each line's original
ending by construction, and needs no external binary on PATH.
"""

from __future__ import annotations

from .edit_mac import EditMac


class EditWin(EditMac):
    pass
