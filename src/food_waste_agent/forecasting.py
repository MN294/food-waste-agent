import pandas as pd
import numpy as np

FEATURES_V3 = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7d",
    "rolling_mean_14d",
    "rolling_mean_30d",
    "day_of_week",
    "month",
    "onpromotion",
    "store_nbr",
    "item_nbr",
    "family",
]


def forecast_next_day(
    history_df,
    eligible_series,
    target_date,
    model,
    category_levels,
    promotion_schedule=None,
):
    """
    Predict next-day demand for eligible store-item combinations.

    Parameters
    ----------
    history_df : pd.DataFrame
        Historical sales data with date, store_nbr, item_nbr,
        unit_sales, family and other relevant columns.

    eligible_series : pd.DataFrame
        Eligible store-item combinations.

    target_date : str or datetime
        The calendar day immediately after the latest historical date.

    model : trained LightGBM model
        The trained V3 model.

    category_levels : dict
        Categories used when training the model.

    promotion_schedule : pd.DataFrame, optional
        Promotion information for the target date.
        Expected columns: store_nbr, item_nbr, onpromotion.
        May also contain a date column.

    Returns
    -------
    pd.DataFrame
        Predicted demand for each eligible store-item combination.
    """

    history = history_df.copy()

    # Ensure dates use datetime format
    history["date"] = pd.to_datetime(history["date"])
    target_date = pd.Timestamp(target_date).normalize()

    # Validate that we are predicting the next calendar day
    latest_date = history["date"].max().normalize()

    if target_date != latest_date + pd.Timedelta(days=1):
        raise ValueError(
            f"Target date must be one day after the latest "
            f"historical date ({latest_date.date()})."
        )

    # Keep only historical observations
    history = history[history["date"] < target_date].copy()

    # Group historical data by store and item
    history_groups = {
        key: group.sort_values("date").set_index("date")
        for key, group in history.groupby(["store_nbr", "item_nbr"])
    }

    # Prepare promotion information
    promotion_lookup = {}

    if promotion_schedule is not None:
        promotions = promotion_schedule.copy()

        if "date" in promotions.columns:
            promotions["date"] = pd.to_datetime(promotions["date"])
            promotions = promotions[promotions["date"].dt.normalize() == target_date]

        promotion_lookup = {
            (int(row.store_nbr), int(row.item_nbr)): bool(row.onpromotion)
            for row in promotions.itertuples()
        }

    feature_rows = []

    # Generate one prediction row per eligible series
    for row in eligible_series.itertuples():

        store = int(row.store_nbr)
        item = int(row.item_nbr)

        group = history_groups.get((store, item))

        if group is None or group.empty:
            continue

        sales = group["unit_sales"]

        # Exact calendar-day lags
        lag_1 = sales.get(target_date - pd.Timedelta(days=1), np.nan)
        lag_7 = sales.get(target_date - pd.Timedelta(days=7), np.nan)
        lag_14 = sales.get(target_date - pd.Timedelta(days=14), np.nan)

        # Rolling means based on available recorded sales
        def rolling_mean(days):
            window_start = target_date - pd.Timedelta(days=days)

            previous_sales = sales[
                (sales.index >= window_start) & (sales.index < target_date)
            ]

            return previous_sales.mean() if not previous_sales.empty else np.nan

        rolling_mean_7d = rolling_mean(7)
        rolling_mean_14d = rolling_mean(14)
        rolling_mean_30d = rolling_mean(30)

        # Product family
        family = group["family"].dropna().iloc[-1]

        # Promotion status; assume False if no schedule is supplied
        onpromotion = promotion_lookup.get((store, item), False)

        feature_rows.append(
            {
                "date": target_date,
                "store_nbr": store,
                "item_nbr": item,
                "family": family,
                "lag_1": lag_1,
                "lag_7": lag_7,
                "lag_14": lag_14,
                "rolling_mean_7d": rolling_mean_7d,
                "rolling_mean_14d": rolling_mean_14d,
                "rolling_mean_30d": rolling_mean_30d,
                "day_of_week": target_date.day_of_week,
                "month": target_date.month,
                "onpromotion": onpromotion,
            }
        )

    # Create prediction input
    prediction_df = pd.DataFrame(feature_rows)

    if prediction_df.empty:
        raise ValueError("No eligible store-item combinations found.")

    # Select features in the exact training order
    X_next = prediction_df[FEATURES_V3].copy()

    # Restore training categorical levels
    for col, levels in category_levels.items():
        X_next[col] = pd.Categorical(X_next[col], categories=levels)

        if X_next[col].isna().any():
            raise ValueError(f"Unrecognized category found in {col}.")

    # Generate predictions
    predictions = model.predict(X_next)

    # Demand cannot be negative
    prediction_df["predicted_sales"] = np.maximum(predictions, 0)

    # Return useful output columns
    return prediction_df[
        ["date", "store_nbr", "item_nbr", "family", "onpromotion", "predicted_sales"]
    ]


def forecast_period(
    history_df,
    eligible_series,
    start_date,
    days,
    model,
    category_levels,
    promotion_schedule=None,
):
    """
    Generate rolling one-day-ahead forecasts over a period.

    Uses actual historical sales available before each forecast date.
    """

    history = history_df.copy()
    history["date"] = pd.to_datetime(history["date"]).dt.normalize()

    start_date = pd.Timestamp(start_date).normalize()

    if days <= 0:
        raise ValueError("days must be a positive integer.")

    # Check the available history immediately before the forecast period.
    prior_history = history[history["date"] < start_date]

    if prior_history.empty:
        raise ValueError("No historical data available before start_date.")

    latest_history_date = prior_history["date"].max()

    if start_date != latest_history_date + pd.Timedelta(days=1):
        raise ValueError(
            "start_date must be one day after the latest "
            "historical date before the forecast period."
        )

    daily_forecasts = []

    for day in range(days):
        target_date = start_date + pd.Timedelta(days=day)

        # Only use actual sales recorded before this target date.
        historical_data = history[history["date"] < target_date].copy()

        daily_prediction = forecast_next_day(
            history_df=historical_data,
            eligible_series=eligible_series,
            target_date=target_date,
            model=model,
            category_levels=category_levels,
            promotion_schedule=promotion_schedule,
        )

        daily_forecasts.append(daily_prediction)

    return pd.concat(daily_forecasts, ignore_index=True)
