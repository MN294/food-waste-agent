
import pandas as pd

from food_waste_agent.decision_policy import evaluate_inventory_risk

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

result = evaluate_inventory_risk(forecast, inventory)

print(result.to_string(index=False))
