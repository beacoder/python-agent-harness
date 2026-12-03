"""PlanExit tool: ask the user to approve switching from plan to build.

Synchronous (mirrors gptel's PlanExit tool, which is NOT ``:async t``):
``run`` blocks until the user answers and returns the outcome as a
plain string — it executes one at a time, in call order, like every
other non-Bash/non-Agent tool.
"""

from __future__ import annotations

from .base import Tool, ToolContext

DESCRIPTION = (
    "Ask the user to approve the plan and switch from plan mode to build "
    "mode. On approval, file edits become allowed and you should proceed "
    "to execute the plan. On rejection, you remain in the read-only plan "
    "phase."
)

INSTRUCTIONS = """\
**When to use `PlanExit`:**
- After you have written a complete plan to the plan file
- After you have clarified any questions with the user
- When you are confident the plan is ready for implementation

**When NOT to use `PlanExit`:**
- Before you have created or finalized the plan
- If you still have unanswered questions about the implementation
- If the user has indicated they want to continue planning

**Note:** Do NOT use the Question tool to ask "Is this plan okay?" — PlanExit is the dedicated mechanism for plan approval.
"""


class PlanExit(Tool):
    name = "PlanExit"
    description = DESCRIPTION
    instructions = INSTRUCTIONS
    parameters = {"type": "object", "properties": {}}

    def run(self, args: dict, ctx: ToolContext) -> str:
        try:
            return ctx.plan_exit()
        except Exception as e:  # noqa: BLE001 - error string for the model
            return f"Error: PlanExit failed — {e}"
