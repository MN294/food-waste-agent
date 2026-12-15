
import tempfile
from pathlib import Path

import pandas as pd

from food_waste_agent.orchestrator import run_agent


def run_approval_test(approval_responses, expected_status):
    forecast_df = pd.DataFrame({
        "date": ["2017-08-16"],
        "store_nbr": [1],
        "item_nbr": [100],
        "predicted_sales": [20],
    })

    inventory_df = pd.DataFrame({
        "store_nbr": [1],
        "item_nbr": [100],
        "stock_on_hand": [35],
        "expiry_date": ["2017-08-18"],
        "selling_price": [10],
    })

    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = str(Path(temp_dir) / "test_memory.db")

        result = run_agent(
            forecast_df=forecast_df,
            inventory_df=inventory_df,
            approval_responses=approval_responses,
            db_path=db_path,
        )

        recommendation = result["recommendations"][0]

        assert recommendation["recommended_action"] == "markdown"

        assert recommendation["approval_status"] == expected_status, (
            f"Expected {expected_status}, "
            f"got {recommendation['approval_status']}"
        )

        print(
            f"Expected: {expected_status} | "
            f"Actual: {recommendation['approval_status']} | PASSED"
        )


def test_hitl_integration():
    # Case 1: No human response
    run_approval_test(
        approval_responses={},
        expected_status="pending",
    )

    # Case 2: Human approves
    run_approval_test(
        approval_responses={(1, 100): True},
        expected_status="approved",
    )

    # Case 3: Human rejects
    run_approval_test(
        approval_responses={(1, 100): False},
        expected_status="rejected",
    )

    print("\nAll HITL Integration Tests Passed!")


if __name__ == "__main__":
    test_hitl_integration()
