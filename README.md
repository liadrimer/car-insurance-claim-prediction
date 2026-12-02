# Car Insurance Claim Cost Prediction

Final project for the Machine Learning course.

The goal is to predict `annual_claim_cost`: the total cost of claims a driver will cost the insurance company during the policy year (0 if there was no claim, about 65% of drivers). The model uses only fields that are known **before the contract is signed**.

**Results (10-fold cross validation, same folds for all models):**

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Baseline (always predict the mean) | 7,538.3 | 4,196.3 | 0 |
| ElasticNet, tuned (alpha 0.01, l1_ratio 0.5) | 6,621.7 | 3,663.4 | 0.228 |
| Random Forest (min_samples_leaf 20) | 6,499.2 | 3,436.4 | 0.256 |
| **ElasticNet with pairwise interactions (alpha 3, l1_ratio 0.5), submitted** | **6,413.9** | **3,425.4** | **0.275** |

## Repository structure

<!-- TODO (block 5): update after the Random Forest and fairness cells are merged into notebook.ipynb -->

| File | Description |
|---|---|
| `notebook.ipynb` | Main notebook: all final code, in the order of the assignment sections |
| `dataset.csv` | Training data: 45,000 drivers, 30 columns |
| `model.pkl` | Trained ElasticNet pipeline with interactions, used for the held-out test |
| `requirements.txt` | Libraries and exact versions |
| `report.pdf` | Project report <!-- TODO (block 6) --> |
| `AI usage log.ipynb` | Log of AI consultations (also in the report appendix) |
| `cleaning_driver.ipynb`, `daniel_prepare.ipynb`, `target_eda.ipynb` | Exploration notebooks: cleaning of columns A–M and N–X, target exploration |
| `driver_features.ipynb`, `vehicle_features.ipynb` | Feature engineering exploration: driver and vehicle features |
| `rf_complexity.ipynb` | Working notebook: Random Forest and complexity curve (section 5) |
| `fairness.ipynb` | Working notebook: fairness analysis (section 7) |
| `rf_cv_predictions.csv`, `en_cv_predictions.csv` | Out-of-fold predictions of the Random Forest and the submitted model, with fold numbers |
| `complexity_results.csv`, `complexity_curve.png` | Complexity curve results and plot |

## Setup

Python 3.12.

```bash
git clone https://github.com/liadrimer/car-insurance-claim-prediction.git
cd car-insurance-claim-prediction
pip install -r requirements.txt
```

The library versions in `requirements.txt` must be installed exactly as listed, because `model.pkl` can only be loaded reliably with the same scikit-learn version it was saved with (1.9.1).

## How to run

Open `notebook.ipynb` and run all cells (**Restart & Run All**). The notebook reads `dataset.csv` from the repository root and runs end-to-end. All randomness uses `random_state=42`. The cross validation of the interaction model takes a few minutes per setting.

## Test-time usage

```python
import pandas as pd
import joblib

# prepare_data is defined in notebook.ipynb
model = joblib.load("model.pkl")
df_test = pd.read_csv("test.csv")
X = prepare_data(df_test)
y_pred = model.predict(X)
```

`prepare_data(df)` receives a DataFrame in the raw structure of `dataset.csv` (with or without the target column) and returns the 30 model columns in a fixed order: 22 original columns and 8 engineered features. It applies fixed cleaning rules only and learns nothing from the data, so it works on a single row as well as on thousands. It passed 13 edge-case checks: single rows, an empty row, the whole file read as text, dirty values in every column, shuffled and extra columns without the target, zero rows, a duplicated index, and the registration caps.

## Model

- **Submitted model (`model.pkl`):** one scikit-learn Pipeline. Numeric columns: median imputation with missing-value indicators, then scaling. Text columns: a separate "missing" category, then one-hot encoding that ignores unknown values. Then all pairwise interactions (63 columns become 2,016), a second scaling step, and ElasticNet (alpha 3, l1_ratio 0.5). Chosen with 10-fold cross validation.
- **Random Forest:** for comparison, the complexity curve and error analysis only. It is not saved to `model.pkl`.

All preprocessing is fitted inside the Pipeline, on the training fold only.

## Data leakage

Five columns are created during or at the end of the policy year and are removed: `claim_count`, `at_fault`, `days_to_settlement`, `police_report_filed`, `current_premium`. Two identifier columns are also removed: `customer_id_hash`, `agent_code`. See section 2.2 in the notebook for the evidence.

## Authors

<!-- TODO: names -->
