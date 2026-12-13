# Car Insurance Claim Cost Prediction

Final project for the Machine Learning course.

The goal is to predict `annual_claim_cost`: the total cost of claims a driver will cost the insurance company during the policy year (0 if there was no claim, about 65% of drivers). The model uses only fields that are known **before the contract is signed**.

**Results (10-fold cross validation, same folds for all models; mean ± standard deviation across the folds):**

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Baseline (always predict the mean) | 7,538.3 ± 478.7 | 4,196.3 ± 95.2 | 0.000 ± 0.000 |
| ElasticNet, tuned (alpha 0.01, l1_ratio 0.5) | 6,621.7 ± 379.0 | 3,663.4 ± 68.2 | 0.228 ± 0.015 |
| Random Forest (min_samples_leaf 20) | 6,499.2 ± 387.3 | 3,436.4 ± 80.1 | 0.256 ± 0.016 |
| **ElasticNet with pairwise interactions (alpha 3, l1_ratio 0.5), submitted** | **6,413.9 ± 372.3** | **3,425.4 ± 82.3** | **0.275 ± 0.022** |

## Repository structure

| File | Description |
|---|---|
| `notebook.ipynb` | Main notebook: all final code and results, from data exploration to fairness analysis |
| `dataset.csv` | Training data: 45,000 drivers, 30 columns |
| `model.pkl` | Trained ElasticNet pipeline with interactions, used for the held-out test |
| `requirements.txt` | Libraries and exact versions |
| `report.pdf` | Project report (8 pages + AI usage log appendix) |
| `AI usage log.ipynb` | Log of AI consultations (also in the report appendix) |
| `complexity_results.csv`, `complexity_curve.png` | Random Forest complexity curve results and plot (created by the notebook) |
| `cleaning_driver.ipynb`, `daniel_prepare.ipynb`, `target_eda.ipynb` | Exploration notebooks: cleaning of columns A–M and N–X, target exploration |
| `driver_features.ipynb`, `vehicle_features.ipynb` | Feature engineering exploration: driver and vehicle features |
| `rf_complexity.ipynb`, `fairness.ipynb` | Working notebooks for the Random Forest and the fairness analysis |

The exploration and working notebooks document how the work developed. Their final content is already in `notebook.ipynb`, which does not depend on them.

### Notebook contents

1. Data exploration and the target variable
2. Data leakage and removed columns
3. Driver age analysis
4. Cleaning, feature engineering and `prepare_data`, with 13 edge-case checks and a grader simulation
5. Pipeline, baseline and ElasticNet tuning (penalty strength and type, with and without the new features)
6. ElasticNet with pairwise interactions (the submitted model)
7. Random Forest and complexity curve
8. Training and saving `model.pkl`, with a grader simulation on the saved file
9. Error analysis: largest errors, comparison with the Random Forest, flagging expensive drivers
10. Fairness analysis: gender, country and missing annual km, a bias chart, and an experiment showing that the ElasticNet penalty causes the country bias

## Setup

Python 3.12.

```bash
git clone https://github.com/liadrimer/car-insurance-claim-prediction.git
cd car-insurance-claim-prediction
pip install -r requirements.txt
```

The library versions in `requirements.txt` must be installed exactly as listed, because `model.pkl` can only be loaded reliably with the same scikit-learn version it was saved with (1.9.1).

## How to run

Open `notebook.ipynb` and run all cells (**Restart & Run All**). The notebook needs only `dataset.csv` in the repository root and runs end-to-end, with no other input files. All randomness uses `random_state=42`.

A full run is long, mostly because of the Random Forest: its first run takes about 6 minutes and the complexity curve (6 settings × 10 folds) about 36 minutes.

Running the notebook creates `model.pkl`, `complexity_results.csv` and `complexity_curve.png`. It also creates two temporary files for the grader simulations, `grader_sim.csv` and `model_sim.pkl`, which are not part of the submission.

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

- **Submitted model (`model.pkl`):** one scikit-learn Pipeline. Numeric columns: median imputation with missing-value indicators, then scaling. Text columns: a separate "missing" category, then one-hot encoding that ignores unknown values. Then all pairwise interactions (63 columns become 2,016), a second scaling step, and ElasticNet (alpha 3, l1_ratio 0.5). Chosen with 10-fold cross validation. 1,860 of the 2,016 coefficients are non-zero.
- **Random Forest:** for comparison, the complexity curve and error analysis only. It is not saved to `model.pkl`.

All preprocessing is fitted inside the Pipeline, on the training fold only.

## Data leakage

Five columns are created during or at the end of the policy year and are removed: `claim_count`, `at_fault`, `days_to_settlement`, `police_report_filed`, `current_premium`. Two identifier columns are also removed: `customer_id_hash`, `agent_code`. See the data leakage section in the notebook for the evidence.

## Authors

Liad Rimer & Daniel Cohen
