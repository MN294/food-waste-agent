# Food Waste Reduction Agent 🥬

An AI-powered food waste reduction and inventory system that combines demand forecasting, inventory decision-making, and simulation to help grocery stores reduce food waste while balancing product availability and profitability.

## 1. Project Overview

Food waste is a significant challenge for grocery retailers. Overstocking perishable products can lead to spoilage and financial losses, while understocking can result in lost sales and dissatisfied customers.

This project develops a food waste reduction agent that combines machine learning forecasting with inventory decision-making. It evaluates predicted demand, current stock, and product expiry information to recommend actions such as:

- **Reorder:** Recommend replenishment when expected demand exceeds available stock.
- **Reduce order:** Recommend reducing future orders when excess inventory is expected.
- **Markdown:** Recommend a price reduction for surplus products approaching expiry.
- **Donate:** Recommend donating surplus products nearing expiry.
- **Human review:** Flag expired products for manual safety review.

The project includes a forecasting model, an inventory decision policy, a simulation environment, SQLite-based decision memory, and a Streamlit dashboard.

## 2. System Architecture

The system consists of the following main components:

The system consists of the following components:
1. **Data and Perception**: Historical grocery sales, product information, and inventory information.
2. **Demand Forecasting**: A LightGBM model predicts daily product demand using historical sales and time-based features.
3. **Decision Policy**: A deterministic inventory policy evaluates predicted demand, available stock, and expiry dates to recommend actions.
4. **Agent Orchestration**: Coordinates forecasting and decision tools, approval handling, and action execution.
5. **Memory**: SQLite stores previous decisions, approval statuses, and execution outcomes. Previous rejected decisions can also provide context for subsequent recommendations.
6. **Human-in-the-Loop (HITL)**: Requires human approval for actions such as reordering, markdowns, and donations.
7. **Simulation and Dashboard**: Evaluates inventory policies and presents their results through an interactive Streamlit interface.

The project separates numerical forecasting and inventory decisions from the orchestration workflow. The simulator evaluates the operational impact of recommended actions, while the backend supports human approval and action-execution handlers.

## 3. Dataset

The project uses data from the [Corporación Favorita Grocery Sales Forecasting competition](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data).

The original dataset contains historical grocery sales records from multiple stores and products.

### Dataset selection

To keep the project manageable, a subset was selected using:

- **Stores:** 5 selected stores.
- **Products:** 986 perishable products across 9 product families.
- **Date range:** August 16, 2016 – August 15, 2017.
- **Product-store combinations:** 2,588 combinations retained after filtering for sufficient historical records.
- **Modeling records:** 774,221 rows.

The selected product families include Produce, Dairy, Bread/Bakery, Deli, Meats, Poultry, Eggs, Prepared Foods, and Seafood.

### Data preprocessing

The preprocessing stage included:

- Filtering the selected stores and perishable products.
- Removing product-store combinations with insufficient historical observations.
- Handling negative sales records by excluding them from model training while retaining the raw data.
- Preparing date-based features and historical sales information.

## 4. Demand Forecasting

A LightGBM regression model was developed to predict daily unit sales for each product-store combination.

### Features

The model uses:

- Historical sales: lag 1, lag 7, and lag 14.
- Rolling averages: 7-day, 14-day, and 30-day windows.
- Calendar features: day of the week and month.
- Product and store identifiers.
- Promotion information.
- Product family.

### Model evaluation

The LightGBM model was compared against a moving-average baseline using a time-based train-test split.

| Model | MAE | WAPE |
|---|---:|---:|
| Moving-average baseline | 3.8507 | 43.58% |
| LightGBM V1 | 3.6074 | 40.82% |
| LightGBM V2 | 3.5742 | 40.45% |
| LightGBM V3 | 3.5706 | 40.41% |

The final model achieved approximately:

- **7.27% improvement in MAE** compared with the baseline.
- **7.29% improvement in WAPE** compared with the baseline.

The forecasting module supports next-day predictions and rolling forecasts over a specified period.

**Evaluation note:** The 30-day forecasting evaluation uses actual historical observations from preceding test-period days to generate subsequent one-day-ahead predictions. It is therefore a rolling evaluation, not a recursive forecast in which all future predictions depend only on earlier predictions.

## 5. Inventory Decision Policy

The decision policy evaluates each product using:

- Predicted daily demand.
- Current stock on hand.
- Product expiry date.
- Configurable donation and markdown windows.

The policy produces one of the following recommendations:

| Condition | Recommended action |
|---|---|
| Product has expired | Human review |
| Expected demand exceeds available stock | Reorder |
| No significant surplus or shortage | No action |
| Surplus is within the donation window | Donate |
| Surplus is within the markdown window | Markdown |
| Other surplus inventory | Reduce order |

Human approval is required for operational actions such as reordering, reducing orders, markdowns, and donations. Expired products are flagged for manual review.

## 6. Simulation and Evaluation

The simulator evaluates three inventory-management policies over a 30-day period:

- **Baseline:** A baseline inventory policy.
- **Rule-based:** A rule-based inventory policy.
- **Agent:** The proposed agent policy.

The simulation measures waste, donated food, lost sales, revenue, and profit.

### Results

| Metric | Baseline | Rule-based | Agent |
|---|---:|---:|---:|
| Wasted food (kg) | 4,298.00 | 4,110.17 | 1,890.81 |
| Waste cost | 13,035.65 | 12,616.24 | 6,411.21 |
| Donated food (kg) | 0.00 | 0.00 | 3,705.26 |
| Lost sales (units) | 67,271.78 | 67,282.11 | 68,892.09 |
| Lost profit | 53,916.17 | 53,924.65 | 55,035.75 |
| Revenue | 1,024,048.90 | 1,026,000.00 | 1,024,043.30 |
| Profit | 400,600.37 | 400,129.36 | 395,385.79 |

### Key findings

Compared with the baseline, the agent achieved:

- **56.01% reduction in wasted food.**
- **50.82% reduction in waste cost.**
- **3,705.26 kg of food donated.**
- Approximately **7,411 estimated meal-equivalents**, assuming 0.5 kg of food per meal.
- A **1.30% decrease in profit.**
- A **2.41% increase in lost sales units.**

These results illustrate the trade-off between reducing food waste and maintaining sales and profitability.

The meal-equivalent figure is an estimate based on the stated assumption; it does not represent the number of meals actually served.

## 7. Streamlit Dashboard

The Streamlit dashboard provides an interface for exploring the simulation results and demonstrating the agent's decision-making process.

It contains three main sections:

### Simulation Overview

Displays key performance indicators and comparisons between the baseline, rule-based, and agent policies, including:

- Waste reduction.
- Waste cost.
- Donated food.
- Daily waste trends.
- Policy performance.

### Agent Actions

Displays the actions generated by the agent during the simulation, including reorder, markdown, reduce-order, and donation recommendations.

### Scenario Demo

Allows users to experiment with inventory conditions by changing:

- Predicted demand.
- Current stock.
- Days until expiry.

The dashboard evaluates the inputs using the inventory decision policy and displays the recommended action, surplus or shortage, and explanation.

### Full Agent Demonstration

The Scenario Demo also includes a **Run Full Agent on This Scenario** button.

When clicked, it calls the backend `run_agent()` function using the current forecast and inventory inputs. This demonstrates the complete backend workflow, including:

1. Evaluating the inventory scenario.
2. Generating recommendations.
3. Saving decisions in SQLite memory.
4. Processing human-approval requirements.
5. Calculating agent metrics.

The dashboard displays the resulting recommendations and metrics.

The demonstration uses a separate database at `data/demo_memory.db` to keep demo decisions separate from the main agent memory database.

**Important:** This button demonstrates the backend orchestration workflow. Since the demo call does not provide approval responses or registered action handlers, actions requiring approval are not physically executed. The simulation is responsible for demonstrating the operational effects of inventory actions.

## 8. Agent Memory and Human-in-the-Loop

The backend uses SQLite to store:

- Product and store identifiers.
- Predicted demand and stock levels.
- Recommended actions and explanations.
- Approval statuses.
- Action execution outcomes.
- Decision timestamps.

The approval workflow distinguishes between pending, approved, rejected, and manual-review-required decisions.

Actions requiring human approval are blocked until approval is provided. The action executor also checks approval status and the availability of a registered handler before attempting execution.

Agent metrics include the number of decisions, success rate, and human-in-the-loop rate.

The human-in-the-loop rate represents the proportion of decisions requiring human involvement, including pending, approved, rejected, and manual-review-required decisions.

## 9. Assumptions and Limitations

Some operational information is not available directly in the Favorita dataset. Therefore, the simulation uses documented assumptions for:


| Assumption | Value / Description |
|---|---|
| Shelf life | Simulated by product family |
| Unit weight | 0.5 kg per product unit |
| Product prices | Simulated by product family |
| Product costs | Simulated by product family |
| Safety stock | 1.3 × predicted demand |
| Lean safety target | 1.0 × predicted demand |
| Markdown discount | 25% |
| Markdown demand uplift | 1.3 × demand |
| Meals-equivalent | 0.5 kg per meal |


Limitations:

- **Initial inventory:** The simulation starts with zero inventory, which results in a high number of reorder recommendations on the first day.
- **Feature engineering:** Forecasting lag and rolling features use date-aware historical observations rather than automatically treating every missing date as zero.
- **Missing sales records:** The simulator treats missing product-store sales records as zero demand. This may underestimate demand for some sparse product series.
- **Forecast evaluation:** The test period was also used during model experimentation, so the results should be considered indicative rather than an independent final benchmark.
- **Synthetic operational data:** Inventory and expiry information are simulated rather than obtained from real store inventory systems.
- **Environmental impact:** CO₂e savings are not reported because validated food-category emission factors were not incorporated into the simulation.

The results should therefore be interpreted as an experimental evaluation under the project's assumptions, not as a guarantee of real-world performance.

## 10. Technology Stack

- **Programming language:** Python
- **Data processing:** pandas, NumPy
- **Machine learning:** LightGBM, scikit-learn
- **Visualization:** Matplotlib, Streamlit
- **Database:** SQLite
- **Testing:** pytest
- **Environment and package management:** uv
- **Version control:** Git and GitHub

## 11. Project Structure


```text
food-waste-agent/
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── food_waste_lgbm_v3.joblib
│   └── model_config.json
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 02_feature_engineering.ipynb
├── outputs/
│   ├── next_day_predictions.csv
│   ├── v3_test_predictions.csv
│   ├── forecast_30_days.csv
│   └── impact_metrics.csv
├── src/
│   └── food_waste_agent/
│       ├── agent_tools.py
│       ├── approval.py
│       ├── decision_policy.py
│       ├── forecasting.py
│       ├── memory.py
│       ├── orchestrator.py
│       └── action_executor.py
├── app.py
├── simulator.py
├── sim_daily.csv
├── sim_summary.csv
├── sim_actions.csv
└── README.md
```


## 12. Setup and Execution


### Prerequisites

- Python 3.12
- `uv`
- Git

### Installation

Clone the repository:

```bash
git clone https://github.com/MN294/food-waste-agent.git
cd food-waste-agent
```

Install the project dependencies:

```bash
uv sync
```

Place the required Favorita dataset files in `data/raw/` and ensure the processed dataset and model files are available in their respective directories.

### Run the simulation

```bash
uv run python simulator.py
```

The simulator generates daily results, policy summaries, and action counts.

### Launch the dashboard

```bash
uv run streamlit run app.py
```

The dashboard opens in the browser and displays the simulation results and interactive scenario demo.
### Run tests

```bash
uv run pytest
```

Some optional components may require environment variables. Store API credentials in a local `.env` file and never commit that file to GitHub.

## 13. Future Improvements

Potential future improvements include:

- Integrating the complete agent orchestration workflow with the Streamlit dashboard.
- Completing a two-stage human approval and action-execution interface.
- Incorporating validated product-specific environmental emission factors.
- Evaluating the model on an independent holdout period.
- Testing with real inventory and shelf-life information.
- Improving the simulation's initial inventory and demand assumptions.

## 14. Team Contributions

The project was developed collaboratively by a team of three:

- **Person A(Mariam) – Data,ML, and Frontend:** Data selection and preprocessing, feature engineering, demand forecasting, model evaluation, and Streamlit dashboard.
- **Person B(Jana) – Agent and Backend:** Decision policy, agent tools, orchestration, SQLite memory, human approval, and agent-level metrics.
- **Person C(Alaa) – Simulation and Evaluation:** Inventory simulator, baseline and rule-based policies, markdown and donation simulation, and impact evaluation.

---

**Note:** This project is an academic prototype. Its reported impact metrics are based on simulated inventory operations and should not be interpreted as measured real-world savings or environmental impact.

