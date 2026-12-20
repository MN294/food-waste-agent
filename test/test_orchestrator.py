
import tempfile
from pathlib import Path

import pandas as pd

from food_waste_agent.orchestrator import run_agent


def test_orchestrator():

    forecast = pd.DataFrame({
        "date": ["2017-08-16"],
        "store_nbr": [1],
        "item_nbr": [100],
        "predicted_sales": [20.0]
    })

    inventory = pd.DataFrame({
        "store_nbr": [1],
        "item_nbr": [100],
        "stock_on_hand": [35],
        "expiry_date": ["2017-08-18"],
        "selling_price": [10.0]
    })

    with tempfile.TemporaryDirectory() as temp_dir:

        db_path = Path(temp_dir) / "agent_test.db"

        # First run: approval is pending
        result = run_agent(
            forecast_df=forecast,
            inventory_df=inventory,
            db_path=db_path
        )

        recommendation = result["recommendations"][0]

        assert recommendation["recommended_action"] == "markdown"
        assert recommendation["approval_status"] == "pending"
        assert recommendation["execution_allowed"] is False
        assert recommendation["execution_status"] == "blocked"

        # Second run: human approves the recommendation
        result = run_agent(
            forecast_df=forecast,
            inventory_df=inventory,
            approval_responses={
                (1, 100): True
            },
            db_path=db_path
        )

        recommendation = result["recommendations"][0]

        assert recommendation["approval_status"] == "approved"
        assert recommendation["execution_allowed"] is True

        # The action is approved but not actually executed
        assert (
            recommendation["execution_status"]
            == "awaiting_action_executor"
        )

        assert result["status"] == "completed"
        assert result["metrics"]["total_decisions"] == 2

        print("Recommendation generation: PASSED")
        print("Human approval workflow: PASSED")
        print("SQLite integration: PASSED")
        print("Agent metrics integration: PASSED")


if __name__ == "__main__":
    test_orchestrator()
    print("\nAll Orchestrator tests passed!")
