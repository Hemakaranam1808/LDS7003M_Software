# LDS7003M Topic 1: Predicting Computer and Laptop Prices with Regression

Comparative evaluation of Multiple Linear Regression, Random Forest and Gradient Boosting on the Kaggle
*Computer Prices 2025* dataset (100,000 devices, 32 specification features, target = `price` in USD).

## Folder layout
| Path | Purpose |
|---|---|
| `run_analysis.py` | Full pipeline: audit, EDA, feature engineering, 5-fold CV, RFECV, GridSearchCV, test evaluation, error audit |
| `predict.py` | Loads the saved best model and predicts prices for new specs |
| `data/computer_prices_all.csv` | Dataset from https://www.kaggle.com/competitions/computer-prices-2025/data |
| `figures/` | All charts (f01 to f12) used in the slides and report |
| `results/` | `cv_results.csv`, `test_results.csv`, `tuning_summary.csv`, `rfe_ranking.csv`, `summary.json`, grid-search logs |
| `models/best_model.joblib` | Tuned Gradient Boosting pipeline (preprocessing + model) |

## How to run
```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python run_analysis.py            # about 7 minutes on 2 CPU cores; add --fast for a quick smoke test
python predict.py --demo          # predicts 5 random rows and shows the error
python predict.py --csv my_specs.csv   # your own rows, same raw columns as the Kaggle CSV
```
Everything uses `random_state=42`, so results are reproducible.

## Method summary
1. **Audit and clean**: 0 missing values, 0 duplicates, logical consistency checks, IQR outlier flagging (976 kept).
2. **Feature engineering** (13 new features): megapixels, ppi, pixel_rate, cpu_compute, threads_per_core, ram_per_core, total_storage_gb, gpu_score, device_age, is_laptop, has_discrete_gpu.
3. **Preprocessing** (inside a scikit-learn pipeline, fitted on training data only): StandardScaler on numeric columns, one-hot encoding of 9 categoricals (77 columns), target modelled as log(1+price).
4. **Models**: Linear Regression, Random Forest, histogram Gradient Boosting; 5-fold CV on the 80% training split.
5. **Feature selection**: RFECV with a linear estimator (54 of 77 encoded features kept); permutation importance for the best model.
6. **Tuning**: GridSearchCV (3-fold, 40,000-row training sample); final models refitted on the full training split.
7. **Evaluation**: RMSE, MAE, R2 and MAPE on the 20% hold-out set, in dollars; residual, price-band and brand error analysis.

## Headline results (hold-out test set)
| Model (tuned) | RMSE ($) | MAE ($) | R2 |
|---|---|---|---|
| Multiple Linear Regression (Ridge) | 206.9 | 145.5 | 0.870 |
| Random Forest | 216.8 | 154.4 | 0.858 |
| **Gradient Boosting** | **197.5** | **137.8** | **0.882** |

## Notes
* The dataset licence is not stated on the Kaggle page, and the device model names appear fictional (the data is probably simulated). Treat conclusions as applying to this dataset.
* Only scikit-learn is needed; no GPU required.
