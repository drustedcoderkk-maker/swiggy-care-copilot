# Swiggy Care Copilot - Data Foundation

A capstone project for preparing and exploring a synthetic Swiggy-style customer-care dataset. The repository currently focuses on **data generation, quality auditing, cleaning, feature engineering, and exploratory analysis** that can support a future care-ticket classifier or refund-risk model.

> **Project status:** the data pipeline is implemented. A customer-facing API or conversational copilot is not included yet.

## What this project does

- Generates reproducible synthetic order and customer-care ticket data.
- Produces a small policy handbook covering common care scenarios.
- Audits raw order data for types, missing values, duplicates, and numeric summaries.
- Cleans orders using explicit, documented rules.
- Builds date, delay, value, distance-band, membership, and one-hot features.
- Calculates descriptive statistics, outlier counts, correlations, and refund rates by segment.

## Repository structure

```text
.
+-- data/
|   +-- raw/                 # Generated source data and policy handbook
|   `-- processed/           # Cleaned orders and engineered features
+-- docs/
|   +-- data_audit.md        # Audit results and cleaning decisions
|   `-- eda_findings.md      # Exploratory analysis and takeaways
+-- src/
|   +-- generate_data.py     # Create the synthetic dataset
|   +-- data.py              # Read, audit, and clean orders
|   +-- features.py          # Build model-ready order features
|   `-- eda.py               # Generate exploratory analysis findings
`-- requirements.txt
```

## Dataset

The generator uses a fixed random seed (`2604`), so the same inputs produce the same data.

| File | Description |
| --- | --- |
| `data/raw/orders.csv` | 4,080 rows before cleaning, including 80 intentional exact duplicates |
| `data/raw/tickets.csv` | 900 synthetic care tickets across six categories |
| `data/raw/policies.md` | 12 synthetic care policies |
| `data/processed/orders_clean.csv` | 4,000 deduplicated and cleaned orders |
| `data/processed/orders_features.csv` | Cleaned orders with derived and encoded features |

Ticket categories include late delivery, wrong or missing item, payment failure, refund status, food quality, and app/account issues.

## Setup

Use Python 3.13 or a compatible Python environment.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the pipeline

Run these commands from the repository root:

```bash
# 1. Generate raw orders, tickets, and policies
python src/generate_data.py

# 2. Audit and clean the orders
python src/data.py

# 3. Build engineered features
python src/features.py

# 4. Generate exploratory analysis findings
python src/eda.py
```

The scripts write their outputs to `data/raw/`, `data/processed/`, and `docs/`.

## Cleaning and feature choices

`src/data.py`:

- Removes exact duplicate rows while keeping the first occurrence.
- Parses dates using the source format `%d-%m-%Y`.
- Fills missing `restaurant_rating` and `customer_age` values with their medians.
- Flags upper-IQR high-value orders instead of deleting them.

`src/features.py` adds:

- Month, weekday, and weekend indicators.
- Delivery delay and delay ratio.
- Order value per item.
- Delivery-distance bands: `0-2`, `2-5`, `5-10`, and `10-15` km.
- Ordered membership encoding: Basic `= 0`, Silver `= 1`, Gold `= 2`.
- One-hot encodings for city tier, cuisine, payment mode, and weather.

## Findings

The generated reports are available here:

- [`docs/data_audit.md`](docs/data_audit.md) - raw-data quality checks and cleaning rationale.
- [`docs/eda_findings.md`](docs/eda_findings.md) - distributions, outliers, correlations, and segment refund rates.
- [`data/raw/policies.md`](data/raw/policies.md) - synthetic care policy handbook.

Selected observations from the current generated data:

- `order_value_inr` is strongly right-skewed because of injected high-value orders.
- `actual_delivery_min` has the strongest positive correlation with `refund_requested` among the examined numeric fields.
- Refund rates are higher for rainy-weather orders and Tier-2 orders in this synthetic dataset.

These are descriptive results from generated data, not claims about real Swiggy operations.

## Limitations and next steps

- The data is synthetic and should not be used to infer real customer behavior.
- The current repository does not train a classifier, serve predictions, or expose an API.
- A natural next step is to add ticket-text classification, policy retrieval, refund-risk scoring, evaluation, and a FastAPI service.

## License

No license has been specified yet.
