# ============================================================
# HUMAN-IN-THE-LOOP APPROVAL
# ============================================================

ACTIONS_REQUIRING_APPROVAL = {
    "reorder",
    "reduce_order",
    "markdown",
    "donate"
}


def requires_human_approval(recommended_action):
    """
    Check whether a recommended action requires human approval.
    """

    if recommended_action == "human_review":
        return True

    if recommended_action in ACTIONS_REQUIRING_APPROVAL:
        return True

    if recommended_action == "no_action":
        return False

    raise ValueError(
        f"Unknown recommended action: {recommended_action}"
    )


def process_approval(decision_id, recommended_action, approved=None):
    """
    Process a recommendation through human approval.

    approved:
        True  -> Human approved the action.
        False -> Human rejected the action.
        None  -> Waiting for human approval.
    """

    if not requires_human_approval(recommended_action):

        return {
            "decision_id": decision_id,
            "approval_status": "not_required",
            "execution_allowed": True
        }

    if recommended_action == "human_review":

        return {
            "decision_id": decision_id,
            "approval_status": "manual_review_required",
            "execution_allowed": False
        }

    if approved is None:

        return {
            "decision_id": decision_id,
            "approval_status": "pending",
            "execution_allowed": False
        }

    if not isinstance(approved, bool):
        raise ValueError("Approval must be True, False, or None.")

    if approved:

        return {
            "decision_id": decision_id,
            "approval_status": "approved",
            "execution_allowed": True
        }

    return {
        "decision_id": decision_id,
        "approval_status": "rejected",
        "execution_allowed": False
    }



