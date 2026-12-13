# Food Waste Reduction Agent

An AI-powered decision-support system designed to help grocery stores reduce food waste by forecasting demand, optimizing inventory decisions, and identifying opportunities for discounts and food donations.

## 1. Project Overview

Food waste is a significant challenge for grocery retailers. Perishable products have limited shelf lives, and inaccurate demand forecasting can lead to overstocking, spoilage, unnecessary costs, and lost revenue.

The **Food Waste Reduction Agent** aims to address this problem by combining machine learning, inventory simulation, and an LLM-powered agent.

The system uses historical sales data to forecast daily demand and supports three main actions:

1. **Order and preparation adjustments:** Recommend quantities based on expected demand to reduce overstocking and stockouts.
2. **Markdown recommendations:** Suggest discounts for products approaching their expiration dates.
3. **Food donation alerts:** Identify surplus products that are unlikely to be sold before expiry and generate donation alerts.

The project uses simulated inventory and product information, with assumptions documented explicitly. It is intended as a prototype evaluated through historical-data simulation rather than a live retail deployment.

## 2. System Architecture

The system follows a utility-based agent approach. Numerical calculations and decisions are handled by deterministic tools, while the LLM orchestrates the workflow, handles edge cases, and explains recommendations.

The main components are:

| Component | Responsibility |
|---|---|
| Demand Forecaster | Predicts next-day product demand using LightGBM. |
| Decision Policy | Evaluates inventory conditions and recommends actions based on expected waste and lost-sales trade-offs. |
| Inventory Simulator | Simulates daily stock updates, sales, and product expiration. |
| LLM Orchestrator | Coordinates tools and generates explanations and daily reports. |
| SQLite Database | Stores inventory information, previous decisions, and outcomes. |
| Streamlit Dashboard | Presents forecasts, recommendations, and simulation results. |

### High-level workflow

1. Historical sales and inventory information are provided to the system.
2. The forecasting model estimates demand for the next day.
3. The decision policy evaluates expected demand against available inventory and expiry information.
4. The agent recommends ordering adjustments, markdowns, or donations.
5. Significant decisions can be submitted for human approval.
6. Decisions and outcomes are recorded for future reference.

The LLM is responsible for orchestration and explanations, not independently guessing inventory quantities or making numerical calculations.

## 3. Dataset

### Source

The project uses a subset of the **Corporación Favorita Grocery Sales Forecasting** dataset.

Dataset: [Kaggle – Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data)

The original dataset contains historical grocery sales records from Ecuadorian stores.

### Selected subset

The current forecasting implementation uses:

| Selection criterion | Value |
|---|---|
| Date range | August 16, 2016 – August 15, 2017 |
| Stores | 5 |
| Perishable products | 986 initially selected |
| Eligible store-product combinations | 2,588 |
| Modeling observations | 774,221 |

The five selected stores represent different store types and cities:

| Store ID | City | Store Type |
|---:|---|:---:|
| 50 | Ambato | A |
| 11 | Cayambe | B |
| 54 | El Carmen | C |
| 38 | Loja | D |
| 43 | Esmeraldas | E |

The initial product selection includes all products marked as perishable in the items metadata.

Store-product combinations with fewer than 180 distinct recorded sales days were excluded from the final modeling dataset to retain sufficient historical information.

### Dataset files

The original dataset files used during preprocessing are:

- `train.csv` – Historical daily sales.
- `items.csv` – Product metadata, including product family and perishability.
- `stores.csv` – Store metadata.
- `holidays_events.csv` – Holiday and event information.

These files must be downloaded separately from Kaggle.

**Note:** Raw and processed datasets are not necessarily included in the Git repository. Check the repository's `data/` directory and `.gitignore` for the files shared with the team.

## 4. Data Preprocessing

The preprocessing pipeline includes:

- Selecting the specified date range and five stores.
- Retaining perishable products using the `perishable` flag.
- Merging sales records with product and store metadata.
- Excluding negative sales values from the modeling dataset while retaining the original records in the raw data.
- Checking for duplicate store-product-date records.
- Filtering store-product combinations using a minimum history threshold of 180 distinct recorded days.
- Sorting the resulting data chronologically.

### Important data assumptions

- Negative sales values are excluded from model training and evaluation because they may represent returns or corrections.
- Missing sales records are not automatically interpreted as zero sales.
- The dataset contains observed records rather than a fully zero-filled daily calendar.
- The 180-day history threshold is a practical project choice, not a universal rule.

## 5. Demand Forecasting

### Model

The forecasting component uses **LightGBM Regressor** to predict daily unit sales for individual store-product combinations.

The final selected model is V3.

### Features

The model uses:

| Feature | Description |
|---|---|
| `lag_1` | Sales recorded one calendar day before the target date. |
| `lag_7` | Sales recorded seven calendar days before the target date. |
| `lag_14` | Sales recorded fourteen calendar days before the target date. |
| `rolling_mean_7d` | Mean of available recorded sales in the previous seven calendar days. |
| `rolling_mean_14d` | Mean of available recorded sales in the previous fourteen calendar days. |
| `rolling_mean_30d` | Mean of available recorded sales in the previous thirty calendar days. |
| `day_of_week` | Day of the week. |
| `month` | Calendar month. |
| `onpromotion` | Whether the product is on promotion. |
| `store_nbr` | Store identifier. |
| `item_nbr` | Product identifier. |
| `family` | Product family. |

The rolling features exclude the target date to prevent data leakage. Missing historical observations are not treated as zero sales.

### Model evaluation

The dataset was split chronologically:

- **Training period:** August 16, 2016 – July 16, 2017.
- **Testing period:** July 17, 2017 – August 15, 2017.

The model was evaluated against a seven-day rolling-average baseline using Mean Absolute Error (MAE) and Weighted Absolute Percentage Error (WAPE).

| Model | MAE | WAPE |
|---|---:|---:|
| Moving-average baseline | 3.8507 | 43.58% |
| LightGBM V1 | 3.6074 | 40.82% |
| LightGBM V2 | 3.5742 | 40.45% |
| **LightGBM V3** | **3.5706** | **40.41%** |

V3 achieved approximately a 7.3% relative improvement over the baseline in both metrics.

**Evaluation note:** The test period was used during model experimentation and selection. Therefore, these results should be considered experimental rather than an independent final benchmark.

### Forecasting approach

The model performs **one-day-ahead forecasting**.

At each simulation step:
1. Historical sales up to the previous day are provided.
2. The model predicts demand for the next day.
3. Actual sales become available after that simulated day.
4. The history is updated before generating the next forecast.

This supports a daily forecasting workflow rather than generating an entire future month of predictions at once.

## 6. Using the Forecasting Component

The reusable forecasting function is located in:

`src/food_waste_agent/forecasting.py`

The function is:

```python
forecast_next_day(
    history_df,
    eligible_series,
    target_date,
    model,
    category_levels,
    promotion_schedule=None
)
```

### Parameters

| Parameter | Description |
|---|---|
| `history_df` | Historical sales data, including dates, store and product IDs, sales, and product family. |
| `eligible_series` | The eligible store-product combinations retained during preprocessing. |
| `target_date` | The date to forecast. It must be exactly one day after the latest date in the supplied history. |
| `model` | The trained LightGBM V3 model. |
| `category_levels` | The categorical levels used during model training. |
| `promotion_schedule` | Optional promotion information for the target date. |

### Example

```python
import joblib
import json
import pandas as pd

from food_waste_agent.forecasting import forecast_next_day

model = joblib.load("models/food_waste_lgbm_v3.joblib")

with open("models/model_config.json") as f:
    config = json.load(f)

predictions = forecast_next_day(
    history_df=history_df,
    eligible_series=eligible_series,
    target_date="2017-08-16",
    model=model,
    category_levels=config["category_levels"]
)

print(predictions.head())
```

The example assumes that `history_df` and `eligible_series` have already been prepared and loaded.

### Forecast output

The function returns a DataFrame with the following columns:

| Column | Description |
|---|---|
| `date` | Forecast date. |
| `store_nbr` | Store identifier. |
| `item_nbr` | Product identifier. |
| `family` | Product family. |
| `onpromotion` | Promotion status used for the forecast. |
| `predicted_sales` | Predicted daily unit sales. |

The current implementation clips negative predictions to zero.

**Promotion assumption:** If no promotion schedule is provided, the function assumes `onpromotion=False`. For more realistic forecasts, provide known promotion information.

## 7. Repository Structure

The repository is organized as follows:

```text
food-waste-agent/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── food_waste_lgbm_v3.joblib
│   └── model_config.json
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 02_feature_engineering.ipynb
│
├── outputs/
│   ├── next_day_predictions.csv
│   └── v3_test_predictions.csv
│
├── src/
│   └── food_waste_agent/
│       ├── __init__.py
│       └── forecasting.py
│
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

Some directories may contain additional files as development continues.

### Important files

| File | Purpose |
|---|---|
| `notebooks/01_dataset_exploration.ipynb` | Dataset inspection, subset selection, data exploration, and initial preprocessing.|
| `notebooks/02_feature_engineering.ipynb` | Feature engineering, LightGBM training, model evaluation, and next-day forecasting implementation. |
| `src/food_waste_agent/forecasting.py` | Reusable next-day forecasting function. |
| `models/food_waste_lgbm_v3.joblib` | Trained LightGBM model. |
| `models/model_config.json` | Model configuration and categorical feature information. |
| `outputs/next_day_predictions.csv` | Example next-day predictions. |
| `outputs/v3_test_predictions.csv` | Predictions generated on the test period for evaluation. |

## 8. Installation and Setup

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Git

### Clone the repository

```bash
git clone https://github.com/MN294/food-waste-agent.git
cd food-waste-agent
```

### Install dependencies

```bash
uv sync
```

### Import the forecasting function

```python
from food_waste_agent.forecasting import forecast_next_day
```

If using Jupyter notebooks, make sure the notebook kernel is using the project's `.venv` environment.

## 9. Team Responsibilities

The project is divided into three main areas:

| Team Member | Responsibilities |
|---|---|
| **Person A – Data/ML + Frontend** | Data selection and preprocessing, feature engineering, LightGBM forecasting, model evaluation, Streamlit dashboard, visualizations, and README coordination. |
| **Person B – Agent/Backend** | Agent tools and interfaces, decision policy, LLM orchestration, SQLite decision memory, human-in-the-loop approval, agent-level metrics, and responsible-AI notes. |
| **Person C – Simulation/Evaluation** | Inventory and waste simulator, baseline and rule-based policies, daily inventory updates, expiry tracking, markdown and donation simulation, and simulation outcome collection. |

All team members should understand the overall system and its main design decisions.

## 10. Simulation and Evaluation

The project evaluates the impact of the agent by replaying historical data over a 30–60 day simulation period.

Three policies are compared:

1. **Baseline:** No markdowns or donations.
2. **Rule-based policy:** Simple predefined inventory and expiry rules.
3. **AI Agent:** Forecast-informed decisions coordinated by the LLM agent and decision policy.

### Impact metrics

The simulation should report:

- Units and kilograms of food wasted.
- Waste cost.
- Lost sales due to stockouts.
- Profit.
- Estimated CO₂e avoided, using a documented emission factor.
- Kilograms donated and meals-equivalent.

### Agent-level metrics

The agent should also be evaluated using:

- Tool-call success rate.
- Human-in-the-loop approval rate.
- Average response or tool-call latency.

All simulation results are based on historical data and simulated assumptions, not observations from a live grocery store.

## 11. Assumptions and Limitations

The following limitations should be considered when interpreting results:

- Product shelf life, unit weight, cost, selling price, and CO₂e per kilogram are simulated values.
- The selected stores and products form a project subset and are not necessarily representative of all grocery stores.
- Missing sales records are not automatically treated as zero demand.
- The current forecasting model uses historical sales, promotion status, calendar features, and product/store identifiers. Holiday features are not currently included in V3.
- Forecasting is performed one day ahead, with actual simulated sales becoming available before the next forecast.
- Promotion status defaults to false when no schedule is supplied.
- Simulation results depend on the assumptions and policies used.

These assumptions should be clearly stated in the final presentation.

## 12. Future Improvements

Potential extensions include:

- Incorporating holiday and external-event features into forecasting.
- Improving inventory and shelf-life data.
- Evaluating the model on a separate untouched test period.
- Refining the markdown policy using observed simulated outcomes.
- Improving donation allocation and reporting.
- Testing the system under unexpected demand changes.

---

**Project status:** The data preprocessing and initial LightGBM forecasting component have been implemented. Agent orchestration, inventory simulation, decision policies, and dashboard integration are developed as separate team components and should be updated here as they are completed.