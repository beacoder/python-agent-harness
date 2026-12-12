"""Windows Edit tool: Windows has no GNU ``patch``, so diff mode uses
``EditMac``'s pure-Python applier."""

from __future__ import annotations

from .edit_mac import EditMac


class EditWin(EditMac):
    pass
