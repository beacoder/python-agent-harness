"""Tool registry with default tools."""

from __future__ import annotations

import sys

from .agent_tool import AgentTool
from .base import PendingToolResult, Registry, Tool, ToolContext
from .bash import Bash
from .bash_win import BashWin
from .edit import Edit
from .edit_mac import EditMac
from .edit_win import EditWin
from .filesystem import GlobTool, Grep, Read, Write
from .glob_mac import GlobMac
from .glob_win import GlobWin
from .grep_mac import GrepMac
from .grep_win import GrepWin
from .mcp import MCPTool, mcp_tools_from_manager, normalize_mcp_result
from .planexit import PlanExit
from .question import Question
from .skill import Skill
from .todo import TodoWrite

__all__ = [
    "PendingToolResult",
    "Registry",
    "Tool",
    "ToolContext",
    "AgentTool",
    "Bash",
    "BashWin",
    "Edit",
    "EditMac",
    "EditWin",
    "GlobMac",
    "GlobTool",
    "GlobWin",
    "Grep",
    "GrepMac",
    "GrepWin",
    "MCPTool",
    "PlanExit",
    "Question",
    "Read",
    "Skill",
    "TodoWrite",
    "Write",
    "mcp_tools_from_manager",
    "normalize_mcp_result",
]


def default_registry() -> Registry:
    reg = Registry()
    # macOS ships a BSD `patch` that rejects well-formed hunks and no
    # `tree`; Windows lacks `tree`/rg but Git Bash ships GNU patch
    # (EditWin prefers it, falling back to the Python applier).  The
    # platform variants register under the same tool names so callers
    # are platform-independent.
    _mac = sys.platform == "darwin"
    _win = sys.platform == "win32"
    edit_tool = EditWin() if _win else EditMac() if _mac else Edit()
    glob_tool = GlobWin() if _win else GlobMac() if _mac else GlobTool()
    grep_tool = GrepWin() if _win else GrepMac() if _mac else Grep()
    bash_tool = BashWin() if _win else Bash()
    for tool in (
        AgentTool(),
        TodoWrite(),
        glob_tool,
        grep_tool,
        Read(),
        edit_tool,
        Write(),
        bash_tool,
        Skill(),
        Question(),
    ):
        reg.register(tool)
    return reg
