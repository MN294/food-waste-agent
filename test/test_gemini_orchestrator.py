
import os
import tempfile
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from food_waste_agent.gemini_orchestrator import ask_gemini


load_dotenv()


def test_gemini_tool_calling():

    forecast = pd.DataFrame({
        "date": ["2017-08-16"],
        "store_nbr": [1],
        "item_nbr": [100],
        "predicted_sales": [20.0],
    })

    inventory = pd.DataFrame({
        "store_nbr": [1],
        "item_nbr": [100],
        "stock_on_hand": [35],
        "expiry_date": ["2017-08-18"],
        "selling_price": [10.0],
    })

    with tempfile.TemporaryDirectory() as temp_dir:

        db_path = Path(temp_dir) / "gemini_test.db"

        result = ask_gemini(
            user_message=(
                "Analyze the current inventory and recommend "
                "actions to reduce food waste."
            ),
            forecast_df=forecast,
            inventory_df=inventory,
            db_path=db_path,
        )

        print("\n========== GEMINI TEST ==========")

        print("Tool Called:", result["tool_called"])
        print("\nGemini Response:")
        print(result["message"])

        if result["tool_called"]:

            recommendation = result["agent_result"][
                "recommendations"
            ][0]

            print("\nRecommended Action:",
                  recommendation["recommended_action"])

            print("Approval Status:",
                  recommendation["approval_status"])

            assert recommendation["recommended_action"] == "markdown"
            assert recommendation["approval_status"] == "pending"

        else:
            raise AssertionError(
                "Gemini did not call the inventory Agent tool."
            )

        print("\nGemini Tool Calling: PASSED")


if __name__ == "__main__":
    test_gemini_tool_calling()
