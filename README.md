# Aircraft engine predictive maintenance

ISD211 • Track A • NASA C-MAPSS FD001

The regression target is uncapped remaining useful life (RUL) in operating cycles. A warning means the engine has 30 cycles or fewer remaining. This is a classroom horizon chosen for this exercise. The source simulates engine degradation under one operating condition. Do not use these outputs to authorize operating or servicing a real engine.

[Open the notebook in Google Colab](https://colab.research.google.com/github/ziad-the-one/ISD211-FD001/blob/main/Notebook/project.ipynb) · [View saved outputs on GitHub](Notebook/project.ipynb) · [Inspect all test predictions](Results/test_predictions.csv)

![Predicted versus recorded remaining cycles on the official test set](Screenshots/model_evaluation/regression.png)

## Reproduce the analysis

1. Open the linked notebook in Colab or run `Notebook/project.ipynb` locally. The saved tables, figures and model scores are visible before rerunning. The packaged models and reference tables were produced locally using the pinned versions.
2. Choose **Runtime → Run all**. The first section downloads the public [Kaggle archive](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) directly, verifies the raw bytes, and writes data, models, figures and tables under `/content/Project`. It needs internet access for a fresh Colab run. If Kaggle is unavailable, place the bundled `Dataset/Raw` folder under `/content/Project/Dataset` so that the raw text files are in `/content/Project/Dataset/Raw/`. Local execution inside the extracted Notebook folder automatically finds the matching snapshot.
3. Check the metrics, graphs and final replay assertion. The tables use unrounded predictions. Library versions can affect numerical results. For an exact local replay use Python 3.12 and the pinned versions below. If you rerun in a different environment, keep the regenerated models and scaler together and use that same scikit-learn version for inference.

## Run the demo locally

Extract the complete archive first. Run these commands in the Project directory with Python 3.12. Using a dedicated virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
python Prediction/predict.py
python Prediction/predict.py Prediction/sample_input.csv --output predictions.csv
python -m streamlit run GUI/app.py
```

The interface accepts a CSV or the seven-engine sample. The sample was selected to illustrate ordinary cases, a missed warning and disagreement. Use the full official test set for comparisons. The interface previews data, summarizes cleaning, plots sensor history and remaining life, reports descriptive statistics, exports predictions and displays reference test results. A CSV without outcomes cannot produce new evaluation scores.

Run `python verify.py` separately to reproduce the cleaning check, all 400 predictions and Streamlit app tests without retraining. The included joblib files must be trusted before loading. You can regenerate them by running the notebook.

## CSV specification

Use `Prediction/sample_input.csv` as the template. Supply the headers `engine_id`, `cycle`, `setting_1` to `setting_3` and `sensor_1` to `sensor_21`. Use a comma-delimited UTF-8 CSV. Include the complete observed history for each engine, with positive integer IDs and consecutive cycles starting at 1. Extra target columns are ignored. Never combine training and test files by engine ID. Their numbering restarts at 1. Submit only observed cycles for prediction. If a history includes failure, predicting its last cycle has no forecasting value.

The table contains one row per engine at its latest cycle. The first two predictions are raw RUL estimates. Negative predictions are invalid and should trigger review. The final two predictions are classes, 1 for RUL at most 30 and 0 otherwise.

## Files and evidence

- `Dataset/Raw` contains the original Kaggle files. The original, modified and cleaned CSVs are training histories before feature engineering. The test histories and answers remain separate.
- `Results/error_log.csv` records all deliberate edits. Blank after-values denote introduced missing values. The quality table, statistics, correlations, validation results, test metrics and per-engine outputs are in the same directory.
- `Notebook/project.ipynb` contains the complete analysis, model theory, plots, recommendations, saved-model demo and sources.
- `Models` stores four fitted estimators plus the standardizer, sensor list, input order, model names, class horizon and scikit-learn version. The identical feature calculations are implemented in `Prediction/preprocessing.py`.
- `Screenshots` holds the six analysis figures, evaluation figures, and rendered captures of actual notebook result tables and reloaded predictions.
- `GUI/app.py` and `Prediction/predict.py` reuse the fitted models locally.

## Recorded results

| Official test | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 29.14 | 1262.87 | 35.54 | 0.269 |
| Decision Tree Regressor | 20.26 | 793.70 | 28.17 | 0.540 |

| Official test | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 99% | 100% | 96% | 97.96% |
| Decision Tree Classifier | 95% | 91.67% | 88% | 89.80% |

Validation holds out 20 of 100 training engines. Final training uses all 100. The official test scores each of 100 other engines once. This benchmark was examined previously and is not independent external validation.

![Confusion matrices on the official test fleet](Screenshots/model_evaluation/confusion.png)

## References

- [NASA FD001 description and evaluation protocol](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
- [Kaggle source files](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)
- [Scikit-learn tree algorithms](https://scikit-learn.org/stable/modules/tree.html)
- [Scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html)
