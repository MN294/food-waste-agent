
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load the latest simulation summary
summary = pd.read_csv(
    BASE_DIR / "sim_summary.csv",
    index_col=0
)

baseline = summary.loc["baseline"]
rule = summary.loc["rule"]
agent = summary.loc["agent"]
KG_PER_MEAL = 0.5        # kg of food per meal (assumption)
# Metrics to compare
metrics = {
    "Wasted units": "wasted_units",
    "Wasted food (kg)": "wasted_kg",
    "Waste cost": "waste_cost",
    "Donated food (kg)": "donated_kg",
    "Lost sales (units)": "lost_units",
    "Lost profit": "lost_profit",
    "Revenue": "revenue",
    "Profit": "profit",
}

rows = []

for label, column in metrics.items():
    baseline_value = baseline[column]
    agent_value = agent[column]

    if baseline_value != 0:
        change_pct = (
            (agent_value - baseline_value)
            / baseline_value * 100
        )
    else:
        change_pct = None

    rows.append({
        "Metric": label,
        "Baseline": baseline_value,
        "Rule-based": rule[column],
        "Agent": agent_value,
        "Agent vs Baseline (%)": change_pct
    })

comparison = pd.DataFrame(rows)

# Save the updated impact table
output_path = OUTPUT_DIR / "impact_metrics.csv"
comparison.to_csv(output_path, index=False)

# Calculate the two main impact indicators
waste_reduction = (
    (baseline["wasted_units"] - agent["wasted_units"])
    / baseline["wasted_units"] * 100
)

waste_cost_saved = (
    baseline["waste_cost"] - agent["waste_cost"]
)

waste_cost_reduction = (
    waste_cost_saved / baseline["waste_cost"] * 100
)

profit_change = (
    (agent["profit"] - baseline["profit"])
    / baseline["profit"] * 100
)

lost_sales_change = (
    (agent["lost_units"] - baseline["lost_units"])
    / baseline["lost_units"] * 100
)

print("\nUPDATED SIMULATION IMPACT")
print("=" * 55)
print(comparison.round(2).to_string(index=False))

print("\nKEY RESULTS")
print("=" * 55)
print(f"Waste reduction: {waste_reduction:.2f}%")
print(f"Waste cost saved: {waste_cost_saved:,.2f}")
print(f"Waste cost reduction: {waste_cost_reduction:.2f}%")
print(f"Food donated: {agent['donated_kg']:,.2f} kg")
print(f"Profit change: {profit_change:+.2f}%")
print(f"Lost sales change: {lost_sales_change:+.2f}%")
meals_donated = agent["donated_kg"] / KG_PER_MEAL
print(f"Meals donated: {meals_donated:,.0f}")

print(f"\nImpact table saved to: {output_path}")
