
import pandas as pd
import numpy as np


# ============================================================
# DECISION POLICY CONFIGURATION
# ============================================================

DEFAULT_POLICY_CONFIG = {
    "donation_window_days": 1,
    "markdown_window_days": 3,
}


# ============================================================
# VALIDATION
# ============================================================

def validate_inputs(forecast_df, inventory_df):

    forecast_required = {
        "date",
        "store_nbr",
        "item_nbr",
        "predicted_sales"
    }

    inventory_required = {
        "store_nbr",
        "item_nbr",
        "stock_on_hand",
        "expiry_date",
        "selling_price"
    }

    missing_forecast = forecast_required - set(forecast_df.columns)
    missing_inventory = inventory_required - set(inventory_df.columns)

    if missing_forecast:
        raise ValueError(
            f"Missing forecast columns: {missing_forecast}"
        )

    if missing_inventory:
        raise ValueError(
            f"Missing inventory columns: {missing_inventory}"
        )

    if forecast_df.empty or inventory_df.empty:
        raise ValueError("Forecast and inventory data cannot be empty.")

    forecast = forecast_df.copy()
    inventory = inventory_df.copy()

    forecast["date"] = pd.to_datetime(
        forecast["date"], errors="coerce"
    ).dt.normalize()

    inventory["expiry_date"] = pd.to_datetime(
        inventory["expiry_date"], errors="coerce"
    ).dt.normalize()

    if forecast["date"].isna().any():
        raise ValueError("Invalid forecast dates.")

    if inventory["expiry_date"].isna().any():
        raise ValueError("Invalid or missing expiry dates.")

    if forecast["date"].nunique() != 1:
        raise ValueError(
            "All forecast rows must have the same target date."
        )

    forecast["predicted_sales"] = pd.to_numeric(
        forecast["predicted_sales"], errors="coerce"
    )

    inventory["stock_on_hand"] = pd.to_numeric(
        inventory["stock_on_hand"], errors="coerce"
    )

    inventory["selling_price"] = pd.to_numeric(
        inventory["selling_price"], errors="coerce"
    )

    if forecast["predicted_sales"].isna().any():
        raise ValueError("Invalid predicted_sales values.")

    if inventory["stock_on_hand"].isna().any():
        raise ValueError("Invalid stock_on_hand values.")

    if inventory["selling_price"].isna().any():
        raise ValueError("Invalid selling_price values.")

    if (forecast["predicted_sales"] < 0).any():
        raise ValueError("Predicted sales cannot be negative.")

    if (inventory["stock_on_hand"] < 0).any():
        raise ValueError("Stock cannot be negative.")

    if (inventory["selling_price"] < 0).any():
        raise ValueError("Selling price cannot be negative.")

    keys = ["store_nbr", "item_nbr"]

    if forecast.duplicated(keys).any():
        raise ValueError(
            "Duplicate store-item combinations in forecast."
        )

    if inventory.duplicated(keys).any():
        raise ValueError(
            "Inventory must contain one row per store-item combination. "
            "For multiple batches, inventory aggregation is needed first."
        )

    return forecast, inventory


# ============================================================
# DECISION POLICY
# ============================================================

def evaluate_inventory_risk(
    forecast_df,
    inventory_df,
    policy_config=None
):
    """
    Evaluate inventory risk and recommend an action.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Output of forecast_next_day().

    inventory_df : pd.DataFrame
        Inventory information with one row per store-item:
        store_nbr, item_nbr, stock_on_hand, expiry_date,
        selling_price.

    policy_config : dict, optional
        Configurable decision thresholds.

    Returns
    -------
    pd.DataFrame
        Recommended action and explanation for each product.
    """

    config = DEFAULT_POLICY_CONFIG.copy()

    if policy_config:
        config.update(policy_config)

    donation_window = config["donation_window_days"]
    markdown_window = config["markdown_window_days"]

    if donation_window < 0 or markdown_window < donation_window:
        raise ValueError("Invalid expiry policy thresholds.")

    forecast, inventory = validate_inputs(
        forecast_df,
        inventory_df
    )

    # Connect forecast with inventory
    merged = forecast.merge(
        inventory,
        on=["store_nbr", "item_nbr"],
        how="left",
        validate="one_to_one",
        indicator=True
    )

    # Every forecasted product must have inventory information
    missing_inventory = merged["_merge"] != "both"

    if missing_inventory.any():
        raise ValueError(
            "Some forecasted products have no matching inventory data."
        )

    merged = merged.drop(columns=["_merge"])

    decision_date = merged["date"]

    # Calculate inventory indicators
    merged["surplus_units"] = (
        merged["stock_on_hand"] - merged["predicted_sales"]
    ).clip(lower=0)

    merged["shortage_units"] = (
        merged["predicted_sales"] - merged["stock_on_hand"]
    ).clip(lower=0)

    merged["days_to_expiry"] = (
        merged["expiry_date"] - decision_date
    ).dt.days

    # --------------------------------------------------------
    # Apply deterministic decision rules
    # --------------------------------------------------------

    def choose_action(row):

        stock = row["stock_on_hand"]
        demand = row["predicted_sales"]
        surplus = row["surplus_units"]
        shortage = row["shortage_units"]
        days = row["days_to_expiry"]

        # Expired products must not be recommended for sale/donation
        if days < 0:
            return (
                "human_review",
                "Product expiry date has passed. "
                "Manual safety review is required."
            )

        # Insufficient inventory
        if shortage > 0:
            return (
                "reorder",
                f"Expected demand exceeds stock by {shortage:.2f} units."
            )

        # No surplus
        if surplus == 0:
            return (
                "no_action",
                "Current stock is sufficient for expected demand."
            )

        # Product is expiring very soon
        if days <= donation_window:
            return (
                "donate",
                f"{surplus:.2f} surplus units and expiry is within "
                f"{donation_window} day(s). Donation is recommended "
                "before expiry, subject to safety checks."
            )

        # Product is approaching expiry
        if days <= markdown_window:
            return (
                "markdown",
                f"{surplus:.2f} surplus units and product is approaching "
                "expiry. A price reduction is recommended."
            )

        # Non-urgent surplus
        return (
            "reduce_order",
            f"{surplus:.2f} surplus units. Consider reducing "
            "the next order."
        )

    decisions = merged.apply(
        choose_action,
        axis=1,
        result_type="expand"
    )

    merged["recommended_action"] = decisions[0]
    merged["reason"] = decisions[1]

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    return merged[
        [
            "date",
            "store_nbr",
            "item_nbr",
            "predicted_sales",
            "stock_on_hand",
            "expiry_date",
            "days_to_expiry",
            "surplus_units",
            "shortage_units",
            "selling_price",
            "recommended_action",
            "reason"
        ]
    ]
