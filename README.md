# ml-three-case-studies

Machine learning across three industries, using one consistent, reproducible pipeline:

| Company | Business question | Task | Target | Best model | Headline metric |
|---|---|---|---|---|---|
| **Citizens Bank** | Will a borrower default on a loan? | Classification | `default` | Random Forest | ROC-AUC **0.730** |
| **Gateway** | Will a customer cancel service? | Classification | `churn` | Logistic Regression | ROC-AUC **0.791** |
| **Eversource** | What is the daily peak electricity demand? | Regression | `peak_demand_mw` | Linear Regression | R² **0.788** |

Every dataset is **synthetic**, generated with realistic, domain-informed distributions and fixed random seeds, so the whole project is fully reproducible with no privacy or access constraints. The value is in the methodology, not the absolute numbers.

## Repository contents

| Path | Description |
|---|---|
| `ML_ThreeCaseStudies_StepByStep.ipynb` | Runnable notebook (Colab/Jupyter). Loads the three datasets, then for each: load → preprocess → visualize → train → evaluate. Written out step by step with scikit-learn. |
| `ML_ThreeCaseStudies_Deck.pptx` | 21-slide technical walkthrough: per-dataset overview, variables, preprocessing, EDA, and results, plus a cross-case comparison. |
| `ML_Portfolio_Three_Case_Studies.pdf` | Written report / portfolio with full variable dictionaries and preprocessing detail. |
| `code/` | Pipeline source code (see below). |
| `data/` | Raw synthetic datasets (CSV). |

### `code/`
- `generate_data.py` — creates the three synthetic datasets (with injected missing values and outliers) and writes them to `data/`.
- `mllib.py` — a small, dependency-free NumPy implementation of the models, metrics, and preprocessing used by the PDF/portfolio pipeline (built for an environment without scikit-learn).
- `run_all.py` — the full pipeline: preprocessing, EDA, model training and comparison, figures, and a `metrics.json` summary.
- `build_portfolio.py` — assembles the PDF report.

### `data/`
- `citizens_bank_loans_raw.csv` — 4,000 loan records, 13 predictors, 14.9% default rate.
- `eversource_demand_raw.csv` — 1,461 daily records (4 years), 12 predictors, continuous demand target.
- `gateway_churn_raw.csv` — 4,200 customers, 12 predictors, 15.4% churn rate.

## How to run

**In Google Colab (easiest):** open `ML_ThreeCaseStudies_StepByStep.ipynb`, upload the three CSVs from `data/` to the session (folder icon → upload), then **Runtime ▸ Run all**. It uses only pandas, matplotlib/seaborn, and scikit-learn, all preinstalled in Colab.

**Locally:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook ML_ThreeCaseStudies_StepByStep.ipynb
```

To regenerate everything from scratch (data, figures, metrics, PDF) with the NumPy pipeline in `code/`:
```bash
cd code
python generate_data.py    # writes data/*_raw.csv
python run_all.py          # writes processed data, figures, results/metrics.json
python build_portfolio.py  # writes the PDF report
```

## Methodology

Each problem runs through the same five steps: **explore** (structure, missingness, target balance), **preprocess** (median/mode imputation, outlier winsorizing, one-hot encoding, an 80/20 split, and standardization for the linear models), **visualize** (target balance, key relationships, correlations), **model** (a linear baseline compared against tree ensembles), and **evaluate** (on a held-out 20% test set). Classification is judged primarily on ROC-AUC because both targets are imbalanced; regression is judged on RMSE and R².

## Notes and limitations

Because the data is synthetic, metrics reflect the generative design rather than real-world performance. Both classification tasks are imbalanced, so recall at the default 0.5 threshold is low — threshold tuning is the natural next step. Other extensions: cross-validation and hyperparameter search, gradient-boosted trees, and time-aware validation for the demand forecast.
