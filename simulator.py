import sys
import numpy as np
import pandas as pd

from food_waste_agent.decision_policy import evaluate_inventory_risk

# ---------------- الافتراضات (Assumptions) ----------------
ASSUMPTIONS = pd.DataFrame(
    {
        "family": [
            "BREAD/BAKERY",
            "DAIRY",
            "DELI",
            "EGGS",
            "MEATS",
            "POULTRY",
            "PREPARED FOODS",
            "PRODUCE",
            "SEAFOOD",
        ],
        "shelf_life_days": [3, 10, 5, 21, 5, 4, 3, 7, 3],
        "price": [1.0, 1.5, 3.0, 2.0, 6.0, 4.0, 3.5, 1.2, 8.0],
        "cost": [0.6, 0.9, 1.8, 1.2, 3.6, 2.4, 2.1, 0.7, 4.8],
    }
).set_index("family")

SAFETY_STOCK = 1.3  # المتجر بيطلب 130% من التوقع (عشان ميخلصش عليه)
LEAN_SAFETY = 1.0  # لما الـ Agent يقرر reduce_order
MARKDOWN_DISCOUNT = 0.25  # خصم 25%
MARKDOWN_DEMAND_UPLIFT = 1.3  # الخصم بيزوّد الطلب 30%
AGENT_POLICY_CONFIG = {"donation_window_days": 1, "markdown_window_days": 3}
RULE_EXPIRY_DAYS = 2  # القاعدة البسيطة: خصم لو باقي يومين أو أقل
KG_PER_UNIT = 0.5
K = 22  # أكبر مدة صلاحية + 1


def load_inputs(sales_path, forecast_path):
    sales = pd.read_csv(sales_path, parse_dates=["date"])
    fc = pd.read_csv(forecast_path, parse_dates=["date"])
    series = (
        fc[["store_nbr", "item_nbr", "family"]]
        .drop_duplicates(["store_nbr", "item_nbr"])
        .sort_values(["store_nbr", "item_nbr"])
        .reset_index(drop=True)
    )
    days = sorted(fc["date"].unique())
    # الطلب الحقيقي (من الداتا) لكل منتج في كل يوم
    sel = sales.merge(series[["store_nbr", "item_nbr"]], on=["store_nbr", "item_nbr"])
    sel = sel[sel.date.isin(days)]
    demand = (
        sel.pivot_table(
            index=["store_nbr", "item_nbr"],
            columns="date",
            values="unit_sales",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(pd.MultiIndex.from_frame(series[["store_nbr", "item_nbr"]]))
        .reindex(columns=days, fill_value=0)
        .fillna(0)
    )
    pred = fc.pivot_table(
        index=["store_nbr", "item_nbr"], columns="date", values="predicted_sales"
    ).reindex(pd.MultiIndex.from_frame(series[["store_nbr", "item_nbr"]]))
    return series, days, demand.values, pred.values


def fifo_take(stock, qty):
    """يشيل qty وحدة من المخزون، الأقدم (أقرب انتهاء) الأول. stock شكله (N, K)."""
    before = np.cumsum(stock, axis=1) - stock
    taken = np.clip(qty[:, None] - before, 0, stock)
    return stock - taken, taken.sum(axis=1)


def run_policy(policy, series, days, demand, pred, verbose=False):
    N = len(series)
    shelf = series["family"].map(ASSUMPTIONS["shelf_life_days"]).values.astype(int)
    price = series["family"].map(ASSUMPTIONS["price"]).values
    cost = series["family"].map(ASSUMPTIONS["cost"]).values
    stock = np.zeros((N, K))  # stock[i, j] = وحدات باقي لها j يوم على الانتهاء
    j_idx = np.arange(K)[None, :]
    rows = []
    action_counts = {}
    decision_diagnostics = []
    for t, day in enumerate(days):
        day = pd.Timestamp(day)
        p = pred[:, t]
        dem = demand[:, t]
        on_hand = stock.sum(axis=1)
        have = stock > 1e-9
        min_j = np.where(have.any(axis=1), np.where(have, j_idx, 99).min(axis=1), shelf)

        markdown = np.zeros(N, bool)
        donate_units = np.zeros(N)
        safety = np.full(N, SAFETY_STOCK)

        surplus = np.clip(on_hand - p, 0, None)
        if policy == "rule":
            markdown = (surplus > 0) & (min_j <= RULE_EXPIRY_DAYS) & (on_hand > 0)
        if policy == "agent":
            inv = series[["store_nbr", "item_nbr"]].copy()
            inv["stock_on_hand"] = on_hand
            inv["expiry_date"] = day + pd.to_timedelta(min_j, unit="D")
            inv["selling_price"] = price
            fdf = series[["store_nbr", "item_nbr"]].copy()
            fdf["date"] = day
            fdf["predicted_sales"] = p
            dec = evaluate_inventory_risk(fdf, inv, AGENT_POLICY_CONFIG)
            act = dec["recommended_action"].values
            # Record daily diagnostics for the agent's decisions
            reorder_mask = act == "reorder"

            decision_diagnostics.append(
                {
                    "date": day,
                    "total_products": len(dec),
                    "reorder_count": int(reorder_mask.sum()),
                    "reorder_rate_pct": reorder_mask.mean() * 100,
                    "average_stock": inv["stock_on_hand"].mean(),
                    "average_forecast": fdf["predicted_sales"].mean(),
                    "total_shortage_units": dec["shortage_units"].sum(),
                    "average_reorder_shortage": (
                        dec.loc[reorder_mask, "shortage_units"].mean()
                        if reorder_mask.any()
                        else 0
                    ),
                }
            )
            for a, c in zip(*np.unique(act, return_counts=True)):
                action_counts[a] = action_counts.get(a, 0) + int(c)
            markdown = act == "markdown"
            want_donate = np.where(act == "donate", surplus, 0.0)
            near = np.where(
                j_idx <= AGENT_POLICY_CONFIG["donation_window_days"], stock, 0
            ).sum(
                axis=1
            )  # وحدات على وشك الانتهاء
            donate_units = np.minimum(want_donate, near)
            safety = np.where(act == "reduce_order", LEAN_SAFETY, SAFETY_STOCK)
            stock, donate_units = fifo_take(stock, donate_units)

        # توصيل اليوم: نكمّل لحد (التوقع × safety)
        on_hand_now = stock.sum(axis=1)
        order = np.clip(p * safety - on_hand_now, 0, None)
        new_slot = np.minimum(shelf, K - 1)
        stock[np.arange(N), new_slot] += order

        # البيع
        eff_demand = np.where(markdown, dem * MARKDOWN_DEMAND_UPLIFT, dem)
        stock, sold = fifo_take(stock, eff_demand)
        lost = np.clip(
            dem - sold, 0, None
        )  # المبيعات الضايعة = الطلب الحقيقي اللي معرفناش نلبّيه
        # الخصم على الوحدات الفايضة بس (الأقدم أولاً)، والباقي بالسعر العادي
        disc_units = np.where(markdown, np.minimum(sold, surplus), 0.0)
        revenue_i = sold * price - disc_units * price * MARKDOWN_DISCOUNT

        # آخر اليوم: اللي لسه في j=0 يبوظ، والباقي يقرّب يوم
        wasted = stock[:, 0].copy()
        stock[:, 0] = 0
        stock = np.concatenate([stock[:, 1:], np.zeros((N, 1))], axis=1)

        rows.append(
            {
                "date": day,
                "policy": policy,
                "ordered_units": order.sum(),
                "sold_units": sold.sum(),
                "revenue": revenue_i.sum(),
                "purchase_cost": (order * cost).sum(),
                "wasted_units": wasted.sum(),
                "waste_cost": (wasted * cost).sum(),
                "donated_units": donate_units.sum(),
                "lost_units": lost.sum(),
                "lost_profit": (lost * (price - cost)).sum(),
                "markdown_products": int(markdown.sum()),
            }
        )
        if verbose:
            print(day.date(), end=" ", flush=True)

    daily = pd.DataFrame(rows)
    end_inventory_cost = (stock.sum(axis=1) * cost).sum()
    if policy == "agent":
        pd.DataFrame(decision_diagnostics).to_csv(
            "agent_decision_diagnostics.csv", index=False
        )
    return daily, end_inventory_cost, action_counts


def summarize(daily, end_inv_cost):
    s = {}
    s["wasted_units"] = daily.wasted_units.sum()
    s["wasted_kg"] = s["wasted_units"] * KG_PER_UNIT
    s["waste_cost"] = daily.waste_cost.sum()
    s["donated_kg"] = daily.donated_units.sum() * KG_PER_UNIT
    s["lost_units"] = daily.lost_units.sum()
    s["lost_profit"] = daily.lost_profit.sum()
    s["revenue"] = daily.revenue.sum()
    cogs = daily.purchase_cost.sum() - end_inv_cost
    s["profit"] = s["revenue"] - cogs
    return s


def run_all(sales_path, forecast_path):
    series, days, demand, pred = load_inputs(sales_path, forecast_path)
    results, dailies, summaries, actions = {}, [], {}, {}
    for pol in ["baseline", "rule", "agent"]:
        d, end_inv, ac = run_policy(pol, series, days, demand, pred)
        dailies.append(d)
        summaries[pol] = summarize(d, end_inv)
        actions[pol] = ac
    return pd.concat(dailies, ignore_index=True), pd.DataFrame(summaries).T, actions


if __name__ == "__main__":

    sales_path = "data/processed/sales_subset_clean.csv"
    forecast_path = "outputs/forecast_30_days.csv"

    # Run all three inventory policies
    daily, summary, actions = run_all(
        sales_path=sales_path, forecast_path=forecast_path
    )

    # Save simulation outputs
    daily.to_csv("sim_daily.csv", index=False)
    summary.to_csv("sim_summary.csv")

    # Save action counts
    pd.DataFrame(actions).fillna(0).to_csv("sim_actions.csv")

    print("\nSimulation completed successfully!")
    print("\nPolicy comparison:")
    print(summary)

    print("\nAgent action counts:")
    print(actions)
