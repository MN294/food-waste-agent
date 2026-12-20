
from food_waste_agent.memory import record_outcome


# ============================================================
# ACTION EXECUTOR CONFIGURATION
# ============================================================

SUPPORTED_ACTIONS = {
    "markdown",
    "donate",
    "reorder",
    "reduce_order"
}


# ============================================================
# EXECUTE APPROVED ACTION
# ============================================================

def execute_approved_action(
    decision,
    action_handlers,
    db_path="data/agent_memory.db"
):
    """
    Execute an approved inventory action.

    decision:
        Dictionary containing decision information.

    action_handlers:
        Dictionary mapping action names to execution functions.

        Example:
        {
            "markdown": markdown_function,
            "donate": donation_function
        }

    Each handler receives the decision dictionary
    and must return True if execution succeeds,
    or False if execution fails.
    """

    decision_id = decision["decision_id"]
    action = decision["recommended_action"]
    approval_status = decision["approval_status"]

    # --------------------------------------------------------
    # STEP 1: Check approval
    # --------------------------------------------------------

    if approval_status != "approved":
        return {
            "decision_id": decision_id,
            "status": "blocked",
            "reason": "Human approval is required."
        }

    # --------------------------------------------------------
    # STEP 2: Check supported action
    # --------------------------------------------------------

    if action == "no_action":
        return {
            "decision_id": decision_id,
            "status": "not_needed"
        }

    if action not in SUPPORTED_ACTIONS:
        return {
            "decision_id": decision_id,
            "status": "unsupported_action",
            "reason": f"Unsupported action: {action}"
        }

    # --------------------------------------------------------
    # STEP 3: Find action handler
    # --------------------------------------------------------

    handler = action_handlers.get(action)

    if handler is None:
        return {
            "decision_id": decision_id,
            "status": "executor_unavailable",
            "reason": f"No executor registered for {action}."
        }

    # --------------------------------------------------------
    # STEP 4: Execute action
    # --------------------------------------------------------

    try:

        execution_result = handler(decision)

        if not isinstance(execution_result, bool):
            raise TypeError(
                "Action handler must return True or False."
            )

        outcome = "success" if execution_result else "failure"

        # Record actual execution outcome
        record_outcome(
            decision_id=decision_id,
            executed_action=action,
            outcome=outcome,
            db_path=db_path
        )

        return {
            "decision_id": decision_id,
            "action": action,
            "status": outcome
        }

    except Exception as error:

        # Record execution failure
        record_outcome(
            decision_id=decision_id,
            executed_action=action,
            outcome="failure",
            db_path=db_path
        )

        return {
            "decision_id": decision_id,
            "action": action,
            "status": "failure",
            "reason": str(error)
        }
