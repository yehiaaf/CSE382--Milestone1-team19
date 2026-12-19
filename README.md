# CSE382 – City Hotel Booking Demand (H2) – Team 19

End-to-end machine learning project on the City Hotel (H2) dataset: ADR regression, IsCanceled classification and booking segmentation (clustering), with a command-line interface and a Streamlit application that use saved pipelines.

- **GitHub repository:** https://github.com/yehiaaf/CSE382--Milestone1-team19

## Team

| Name | GitHub account | Role |
|---|---|---|
| Yehia Ahmed | `yehiaaf` | Milestone 1 (data loading and verification, cleaning, feature decisions, leakage audit, split, preprocessing pipelines, baselines), clustering, experiment log, model comparison |
| Mohamed Ahmed Abdelwahab | `Theprogrammer2005` | Final EDA version, extended configuration, shared tuning runner, additional data and preprocessing modules and their tests |
| Ahmed Hassan | `AhmedHasssann0` | ADR regression, hyperparameter tuning, PCA experiments |
| Zyad Senousy | `zyadsenousy1-hash` | IsCanceled classification, hyperparameter tuning, LDA experiments |
| Ahmed Salah | `ahmedsalahh01` | Application and inference (CLI and Streamlit), integration into `main.py`, tests, README |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is downloaded to `data/H2.csv` on first use (or run `python main.py download`).

## Reproduce the results (regenerates every table, figure and saved model)

Run once, in this order:

```bash
python main.py all                          # EDA, split, leakage checks, baselines,
                                            # classification tuning + test + LDA, clustering
python main.py tune     --task regression   # regression baseline CV, tuning, PCA, PCA comparison
python main.py evaluate --task regression   # regression test evaluation (run once) + plots
python main.py cluster-search               # clustering baseline vs optimized, selected clustering model
python main.py compare                      # model comparison tables and figures
python main.py status                       # check that the 'selected' models exist
```

Individual steps: `download`, `analyze`, `split`, `leakage`, `train --task regression|classification|all`, `cluster`.
The regression steps can also be run directly: `python run_cv.py`, `run_tuning.py`, `run_pca.py`, `run_pca_compare.py`, `run_final.py`, `run_plots.py`.

Tables go to `outputs/tables/`, figures to `outputs/figures/`, models to `artifacts/<task>/`. Saved models are not committed or included in the ZIP; the commands above regenerate them.

## Use the application

**CLI**

```bash
python main.py status                                  # saved models
python main.py results --task regression               # result tables
python main.py predict --task regression               # asks for booking details
python main.py predict --task classification --input examples/booking.json
```

**GUI**

```bash
streamlit run app.py
```

Pages: Dataset, Results, Tuning results, Predict ADR, Predict cancellation, Clustering, Saved models.

**Before the final models exist** (testing only):

```bash
python main.py demo-models
python main.py predict --task regression --name demo --input examples/booking.json
```

Demo models are plain Linear/Logistic Regression placeholders saved as `demo`, never as `selected`.

**Tests**

```bash
pytest -q
```

## Project structure

```
main.py                 CLI entry point
app.py                  Streamlit GUI
config.yaml             seed, data, split and task settings
src/config.py           config loading and project paths
src/data/               download, verification, cleaning, EDA, split
src/features/           feature selection, engineering, leakage checks
src/preprocessing/      preprocessing pipelines
src/regression/         ADR models
src/classification/     IsCanceled models
src/clustering/         clustering
src/tuning/             hyperparameter tuning
src/evaluation/         metrics and plots
src/inference/          saving/loading models and prediction
src/app/                finding result tables and figures for the app
outputs/tables, outputs/figures, artifacts/
tests/
```

## Saving models for the application (team contract)

The application predicts with whatever pipeline is saved as `selected` for each task. After fitting the final pipeline (preprocessing + model) on the training data:

```python
from src.inference.artifacts import save_artifact

save_artifact(pipe, task="regression", name="selected", X_train=X,
              model_name="XGBoost (tuned)",
              metrics={"cv_rmse": 18.2, "test_rmse": 19.0, "test_r2": 0.71},
              params=best_params)
```

- `X` must have the same columns the pipeline was trained on (`get_features(task)`); the app builds its input form from it.
- A pipeline saved with plain `joblib.dump(pipe, "artifacts/<task>/selected.joblib")` also works: the app rebuilds the input form from the training split the first time it loads the model.
- For classification you can store a tuned decision threshold with `extra={"threshold": 0.45}`.
- Other models can be saved under any name (e.g. `random_forest_tuned`) and chosen in the app.
- Result tables appear in the app automatically if saved in `outputs/tables/` with a name starting with `regression_`, `classification_`, `clustering_`, `pca_`, `lda_` or `comparison`. Tuning tables need `tun` in the name (e.g. `regression_tuning.csv`).
