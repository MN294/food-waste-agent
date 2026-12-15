
from food_waste_agent.approval import process_approval


def test_approval():

    # No action does not need approval
    result = process_approval(
        1, "no_action"
    )
    assert result["execution_allowed"] is True

    # Markdown waits for human approval
    result = process_approval(
        2, "markdown"
    )
    assert result["approval_status"] == "pending"
    assert result["execution_allowed"] is False

    # Approved action
    result = process_approval(
        2, "markdown", approved=True
    )
    assert result["execution_allowed"] is True

    # Rejected action
    result = process_approval(
        3, "donate", approved=False
    )
    assert result["execution_allowed"] is False

    # Manual review
    result = process_approval(
        4, "human_review"
    )
    assert result["approval_status"] == "manual_review_required"

    print("Human Approval: PASSED")


if __name__ == "__main__":
    test_approval()
    print("All Approval tests passed!")
