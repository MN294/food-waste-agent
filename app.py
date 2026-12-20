from pathlib import Path

import pandas as pd
import streamlit as st
from food_waste_agent.decision_policy import evaluate_inventory_risk
from food_waste_agent.orchestrator import run_agent
# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Food Waste Reduction Agent", page_icon="🥬", layout="wide"
)

st.title("🥬 Food Waste Reduction Agent")
st.caption(
    "AI-powered demand forecasting and inventory " "management for reducing food waste."
)


# --------------------------------------------------
# Load project data
# --------------------------------------------------


@st.cache_data
def load_data():
    daily = pd.read_csv(BASE_DIR / "sim_daily.csv", parse_dates=["date"])

    summary = pd.read_csv(BASE_DIR / "sim_summary.csv", index_col=0)

    actions = pd.read_csv(BASE_DIR / "sim_actions.csv", index_col=0)

    scenarios = pd.read_csv(BASE_DIR / "demo_scenarios.csv")

    return daily, summary, actions, scenarios


try:
    daily, summary, actions, scenarios = load_data()
except FileNotFoundError as e:
    st.error(f"Missing project file: {e.filename}")
    st.stop()


# --------------------------------------------------
# Calculate impact metrics
# --------------------------------------------------

baseline = summary.loc["baseline"]
agent = summary.loc["agent"]

waste_reduction = (
    (baseline["wasted_units"] - agent["wasted_units"]) / baseline["wasted_units"] * 100
)

cost_reduction = (
    (baseline["waste_cost"] - agent["waste_cost"]) / baseline["waste_cost"] * 100
)

profit_change = (agent["profit"] - baseline["profit"]) / baseline["profit"] * 100

lost_units_change = (
    (agent["lost_units"] - baseline["lost_units"]) / baseline["lost_units"] * 100
)


# --------------------------------------------------
# Dashboard tabs
# --------------------------------------------------

overview_tab, actions_tab, demo_tab = st.tabs(
    ["📊 Simulation Overview", "🤖 Agent Actions", "🧪 Scenario Demo"]
)


# ==================================================
# TAB 1: SIMULATION OVERVIEW
# ==================================================

with overview_tab:

    st.subheader("Simulation Impact")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Waste Reduction", f"{waste_reduction:.1f}%", "vs. baseline")

    # col2.metric(
    #     "Waste Cost Saved",
    #     f"{agent['waste_cost'] - baseline['waste_cost']:,.0f}",
    #     f"{-cost_reduction:.1f}% waste cost"
    # )
    col2.metric(
        "Waste Cost Saved",
        f"{baseline['waste_cost'] - agent['waste_cost']:,.0f}",
        f"{cost_reduction:.1f}% reduction",
    )
    col3.metric("Donated Food", f"{agent['donated_kg']:,.0f} kg")

    col4.metric("Profit Change", f"{profit_change:+.1f}%", "vs. baseline")

    st.divider()

    st.subheader("Daily Food Waste")

    waste_chart = daily.pivot(index="date", columns="policy", values="wasted_units")

    st.line_chart(waste_chart)

    st.caption(
        "Daily wasted units across the baseline, " "rule-based, and agent policies."
    )

    st.divider()

    st.subheader("Policy Comparison")

    comparison_columns = [
        "wasted_units",
        "wasted_kg",
        "waste_cost",
        "donated_kg",
        "lost_units",
        "profit",
    ]

    st.dataframe(summary[comparison_columns].round(2), use_container_width=True)

    st.caption(
        f"Lost units changed by {lost_units_change:+.1f}% " "compared with baseline."
    )


# ==================================================
# TAB 2: AGENT ACTIONS
# ==================================================

with actions_tab:

    st.subheader("Agent Decision Breakdown")

    agent_actions = actions["agent"].sort_values(ascending=False)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.bar_chart(agent_actions)

    with col2:
        st.dataframe(
            agent_actions.rename("Number of Decisions"), use_container_width=True
        )

    st.divider()

    st.subheader("What do the actions mean?")

    st.markdown("""
    - **Reorder:** Expected demand exceeds available inventory.
    - **Reduce Order:** Excess stock suggests reducing the next order.
    - **Markdown:** A price reduction is recommended for products
      approaching expiry.
    - **Donate:** Surplus products nearing expiry are recommended
      for donation.
    - **No Action:** Current inventory is sufficient.
    """)

    st.info(
        "These counts represent product-store-day decisions "
        "during the 30-day simulation."
    )


# ==================================================
# TAB 3: SCENARIO DEMO
# ==================================================

with demo_tab:
    st.subheader("Interactive Agent Scenarios")
    st.write(
        "Choose a predefined scenario, then adjust the inventory "
        "values to see how the actual decision policy responds."
    )

    scenario_names = scenarios["scenario"].tolist()
    selected_name = st.selectbox("Choose a scenario", scenario_names)
    selected = scenarios[scenarios["scenario"] == selected_name].iloc[0]

    st.markdown("#### Adjust the situation")

    col1, col2, col3 = st.columns(3)

    with col1:
        forecast_value = st.number_input(
            "Predicted demand (units)",
            min_value=0.0,
            value=float(selected["forecast"]),
            step=0.1,
            key=f"forecast_{selected_name}"
        )

    with col2:
        stock_value = st.number_input(
            "Current stock (units)",
            min_value=0.0,
            value=float(selected["stock"]),
            step=0.1,
            key=f"stock_{selected_name}"
        )

    with col3:
        expiry_days = st.number_input(
            "Days until expiry",
            min_value=-30,
            max_value=60,
            value=int(selected["days_to_expiry"]),
            step=1,
            key=f"expiry_{selected_name}"
        )

    # Build the inputs expected by the actual decision policy.
    target_date = pd.Timestamp.today().normalize()

    forecast_input = pd.DataFrame([{
        "date": target_date,
        "store_nbr": 1,
        "item_nbr": 1,
        "predicted_sales": forecast_value
    }])

    inventory_input = pd.DataFrame([{
        "store_nbr": 1,
        "item_nbr": 1,
        "stock_on_hand": stock_value,
        "expiry_date": target_date + pd.Timedelta(days=expiry_days),
        "selling_price": 1.0
    }])

    # Run the real decision policy.
    decision = evaluate_inventory_risk(
        forecast_df=forecast_input,
        inventory_df=inventory_input
    ).iloc[0]

    st.divider()
    st.subheader("Agent Recommendation")

    action = decision["recommended_action"]
    reason = decision["reason"]

    action_title = action.replace("_", " ").title()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Recommended Action",
        action_title
    )

    col2.metric(
        "Surplus",
        f"{decision['surplus_units']:.2f} units"
    )

    col3.metric(
        "Shortage",
        f"{decision['shortage_units']:.2f} units"
    )

    st.markdown(f"### {action_title}")
    st.write(reason)

    if action == "human_review":
        st.warning("Manual safety review is required.")
    elif action == "no_action":
        st.info("No human approval is needed for this recommendation.")
    else:
        st.info(
            "Approval status: Pending human approval. "
            "The recommendation has not been executed."
        )


    st.divider()
    st.subheader("Full Agent Demonstration")

    st.write(
    "Run the complete backend workflow on the current scenario, "
    "including inventory evaluation, decision memory, and approval handling."
    )

    if st.button("Run Full Agent on This Scenario"):
        with st.spinner("Running the agent..."):
            result = run_agent(
            forecast_input,
            inventory_input,
            db_path="data/demo_memory.db"
        )

        st.success("Agent execution completed!")

        st.subheader("Agent Metrics")
        st.json(result["metrics"])

        st.subheader("Agent Recommendations")
        st.dataframe(
        pd.DataFrame(result["recommendations"]),
        use_container_width=True
         )
    st.caption(
        "This demo runs the deterministic inventory decision policy. "
        "It does not execute orders, markdowns, or donations, and it "
        "does not update the agent's database."
    )

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Food Waste Reduction Agent | "
    "LightGBM Forecasting + Decision Policy + "
    "Inventory Simulation"
)
