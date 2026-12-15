
import tempfile
from pathlib import Path

from food_waste_agent.memory import (
    save_decision,
    update_approval,
    record_outcome,
    get_previous_decisions
)


def test_memory():

    with tempfile.TemporaryDirectory() as temp_dir:

        db_path = Path(temp_dir) / "test_memory.db"

        # ====================================================
        # 1. SAVE DECISION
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

        # ====================================================
        # 2. UPDATE HUMAN APPROVAL
        # ====================================================

        update_approval(
            decision_id,
            "approved",
            db_path
        )

        # ====================================================
        # 3. RECORD SUCCESSFUL ACTION
        # ====================================================

        record_outcome(
            decision_id,
            "markdown",
            "success",
            db_path
        )

        # ====================================================
        # 4. TEST INVALID OUTCOME
        # ====================================================

        try:
            record_outcome(
                decision_id,
                "markdown",
                "Successfully executed",
                db_path
            )

        except ValueError:
            print("Invalid outcome validation: PASSED")

        else:
            raise AssertionError(
                "Invalid outcome was accepted!"
            )

        # ====================================================
        # 5. RETRIEVE PREVIOUS DECISIONS
        # ====================================================

        decisions = get_previous_decisions(
            store_nbr=1,
            db_path=db_path
        )

        # ====================================================
        # 6. ASSERTIONS
        # ====================================================

        assert len(decisions) == 1

        assert decisions[0]["approval_status"] == "approved"

        assert decisions[0]["executed_action"] == "markdown"

        assert decisions[0]["outcome"] == "success"

        print("SQLite Memory: PASSED")


if __name__ == "__main__":

    test_memory()

    print("All Memory tests passed!")
