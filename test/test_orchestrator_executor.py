
import tempfile
from pathlib import Path

import pandas as pd

from food_waste_agent.orchestrator import run_agent
from food_waste_agent.memory import get_previous_decisions


def test_orchestrator_executor():

    with tempfile.TemporaryDirectory() as temp_dir:

        db_path = Path(temp_dir) / "integration.db"

        forecast_df = pd.DataFrame([
            {
                "date": "2017-08-16",
                "store_nbr": 1,
                "item_nbr": 100,
                "family": "GROCERY I",
                "onpromotion": False,
                "predicted_sales": 20
            }
        ])

        inventory_df = pd.DataFrame([
            {
                "store_nbr": 1,
                "item_nbr": 100,
                "stock_on_hand": 35,
                "expiry_date": "2017-08-18",
                "selling_price": 10
            }
        ])

        # Mock action handler
        def markdown_handler(decision):
            return True

        action_handlers = {
            "markdown": markdown_handler
        }

        # Run the complete agent workflow
        result = run_agent(
            forecast_df=forecast_df,
            inventory_df=inventory_df,
            approval_responses={(1, 100): True},
            db_path=db_path,
            action_handlers=action_handlers
        )

        # Check recommendation
        assert len(result["recommendations"]) == 1

        recommendation = result["recommendations"][0]

        assert recommendation["recommended_action"] == "markdown"

        # Check action execution
        assert recommendation["execution_status"] == "success"

        # Check SQLite outcome
        decisions = get_previous_decisions(
            db_path=db_path
        )

        assert len(decisions) == 1
        assert decisions[0]["approval_status"] == "approved"
        assert decisions[0]["outcome"] == "success"

        print("Orchestrator to Executor integration: PASSED")


if __name__ == "__main__":

    test_orchestrator_executor()

    print("\nAll Integration Tests Passed!")
