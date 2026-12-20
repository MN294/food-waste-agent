
import pandas as pd

from food_waste_agent.agent_tools import (
    get_inventory_state,
    evaluate_inventory
)


def test_get_inventory_state():

    inventory = pd.DataFrame({
        "store_nbr": [1, 1, 2],
        "item_nbr": [100, 101, 100],
        "stock_on_hand": [35, 10, 20],
        "expiry_date": [
            "2017-08-18",
            "2017-08-20",
            "2017-08-25"
        ],
        "selling_price": [10, 15, 12]
    })

    result = get_inventory_state(
        inventory,
        store_nbr=1
    )

    assert len(result) == 2
    assert all(result["store_nbr"] == 1)

    print("get_inventory_state: PASSED")


def test_evaluate_inventory():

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

    result = evaluate_inventory(
        forecast,
        inventory
    )

    assert result.iloc[0]["recommended_action"] == "markdown"

    print("evaluate_inventory: PASSED")


if __name__ == "__main__":
    test_get_inventory_state()
    test_evaluate_inventory()

    print("\nAll Agent Tools tests passed!")
