
import tempfile
from pathlib import Path

from food_waste_agent.memory import (
    save_decision,
    get_previous_decisions
)

from food_waste_agent.action_executor import (
    execute_approved_action
)


def test_action_executor():

    with tempfile.TemporaryDirectory() as temp_dir:

        db_path = Path(temp_dir) / "test_executor.db"

        # ====================================================
        # TEST 1: APPROVED ACTION SUCCESS
        # ====================================================

        decision_id = save_decision(
            store_nbr=1,
            item_nbr=100,
            predicted_sales=20,
            stock_on_hand=35,
            recommended_action="markdown",
            reason="Product is approaching expiry.",
            db_path=db_path
        )

        decision = {
            "decision_id": decision_id,
            "recommended_action": "markdown",
            "approval_status": "approved"
        }

        def successful_handler(decision):
            return True

        action_handlers = {
            "markdown": successful_handler
        }

        result = execute_approved_action(
            decision=decision,
            action_handlers=action_handlers,
            db_path=db_path
        )

        assert result["status"] == "success"

        saved_decisions = get_previous_decisions(
            db_path=db_path
        )

        assert saved_decisions[0]["outcome"] == "success"

        print("Approved action execution: PASSED")

        # ====================================================
        # TEST 2: REJECTED ACTION
        # ====================================================

        rejected_decision = {
            "decision_id": decision_id,
            "recommended_action": "markdown",
            "approval_status": "rejected"
        }

        result = execute_approved_action(
            decision=rejected_decision,
            action_handlers=action_handlers,
            db_path=db_path
        )

        assert result["status"] == "blocked"

        print("Rejected action blocking: PASSED")

        # ====================================================
        # TEST 3: FAILED ACTION
        # ====================================================

        failed_decision_id = save_decision(
            store_nbr=1,
            item_nbr=200,
            predicted_sales=15,
            stock_on_hand=30,
            recommended_action="donate",
            reason="Product is close to expiry.",
            db_path=db_path
        )

        failed_decision = {
            "decision_id": failed_decision_id,
            "recommended_action": "donate",
            "approval_status": "approved"
        }

        def failed_handler(decision):
            return False

        failed_handlers = {
            "donate": failed_handler
        }

        result = execute_approved_action(
            decision=failed_decision,
            action_handlers=failed_handlers,
            db_path=db_path
        )

        assert result["status"] == "failure"

        saved_decisions = get_previous_decisions(
            item_nbr=200,
            db_path=db_path
        )

        assert saved_decisions[0]["outcome"] == "failure"

        print("Failed action recording: PASSED")


if __name__ == "__main__":

    test_action_executor()

    print("\nAll Action Executor tests passed!")
