
import pandas as pd

from food_waste_agent.forecasting import forecast_next_day
from food_waste_agent.decision_policy import evaluate_inventory_risk


# ============================================================
# TOOL 1: GET DEMAND FORECAST
# ============================================================

def get_demand_forecast(
    history_df,
    eligible_series,
    target_date,
    model,
    category_levels,
    promotion_schedule=None
):
    """
    Get next-day demand predictions using Person A's forecasting model.
    """

    forecast = forecast_next_day(
        history_df=history_df,
        eligible_series=eligible_series,
        target_date=target_date,
        model=model,
        category_levels=category_levels,
        promotion_schedule=promotion_schedule
    )

    return forecast


# ============================================================
# TOOL 2: GET INVENTORY STATE
# ============================================================

def get_inventory_state(
    inventory_df,
    store_nbr=None,
    item_nbr=None
):
    """
    Retrieve inventory information for a store or product.

    Expected columns:
    store_nbr, item_nbr, stock_on_hand,
    expiry_date, selling_price.
    """

    required_columns = {
        "store_nbr",
        "item_nbr",
        "stock_on_hand",
        "expiry_date",
        "selling_price"
    }

    missing = required_columns - set(inventory_df.columns)

    if missing:
        raise ValueError(
            f"Missing inventory columns: {missing}"
        )

    result = inventory_df.copy()

    if store_nbr is not None:
        result = result[
            result["store_nbr"] == store_nbr
        ]

    if item_nbr is not None:
        result = result[
            result["item_nbr"] == item_nbr
        ]

    if result.empty:
        raise LookupError(
            "No matching inventory records found."
        )

    return result.reset_index(drop=True)


# ============================================================
# TOOL 3: EVALUATE INVENTORY
# ============================================================

def evaluate_inventory(
    forecast_df,
    inventory_df,
    policy_config=None
):
    """
    Evaluate inventory risk and generate recommendations
    using the decision policy.
    """

    recommendations = evaluate_inventory_risk(
        forecast_df=forecast_df,
        inventory_df=inventory_df,
        policy_config=policy_config
    )

    return recommendations


# ============================================================
# AVAILABLE AGENT TOOLS
# ============================================================

AGENT_TOOLS = {
    "get_demand_forecast": get_demand_forecast,
    "get_inventory_state": get_inventory_state,
    "evaluate_inventory": evaluate_inventory
}
