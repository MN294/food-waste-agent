
import pandas as pd

df = pd.read_csv("agent_decision_diagnostics.csv")

print("\nDaily reorder diagnostics:")
print(
    df[
        [
            "date",
            "reorder_count",
            "reorder_rate_pct",
            "average_stock",
            "average_forecast",
            "total_shortage_units",
        ]
    ].round(2).to_string(index=False)
)

print("\nOverall diagnostics:")
print(f"Average reorder rate: {df['reorder_rate_pct'].mean():.2f}%")
print(f"Average stock: {df['average_stock'].mean():.2f}")
print(f"Average forecast: {df['average_forecast'].mean():.2f}")
print(f"Total shortage units: {df['total_shortage_units'].sum():,.2f}")

print("\nHighest reorder days:")
print(
    df.nlargest(5, "reorder_rate_pct")[
        ["date", "reorder_rate_pct", "average_stock", "average_forecast"]
    ].round(2).to_string(index=False)
)
