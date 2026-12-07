# Predicting Gasoline Consumption Using Ensemble Machine Learning and Optuna

A regression project comparing tree-based ensembles on the Natural Resources Canada 2025 Fuel Consumption Ratings dataset. The models predict combined fuel consumption in litres per 100 kilometres from five vehicle characteristics.

## Results

| Model | Selection | Test MAE | Test RMSE | Test R² |
| --- | --- | ---: | ---: | ---: |
| Extra Trees | Lowest mean MAE across three repeated grouped validation partitions | 0.8467 L/100 km | 1.2592 L/100 km | 0.7911 |

The held-out test contains 138 configurations. Development and test are separated by exact make and model labels. Of the test configurations, 114 share the same combination of the five inputs with at least one development row. The results describe standardized ratings in the 2025 Canadian catalogue. Transfer to new platforms, model years, or real-world driving requires independent evaluation.

## Data and task

The original dataset contains 701 vehicle configurations. Filtering fuel types X and Z, regular and premium gasoline, leaves 685 configurations, including gasoline-powered hybrids. The target is `Combined (L/100 km)`. The input features are engine size, cylinders, transmission, vehicle class, and fuel type. City and highway consumption, combined MPG, emissions and related ratings are excluded from the predictors.

The task is supervised regression. MAE is the primary metric because it expresses the average absolute error in the target units. RMSE and R² are reported as secondary metrics.

## Method

1. Hold out vehicle groups using `GroupShuffleSplit`, then compare models on the same five grouped development folds. Each training fold fits its own one-hot encoder.
2. Evaluate a depth-three decision tree, Random Forest, Extra Trees, and Gradient Boosting with fixed settings.
3. Tune each ensemble with Optuna TPE using three sampler seeds and 25 trials per study. Each trial is evaluated on the same five folds, for 225 completed trials in total.
4. Compare the baseline, untuned ensembles, and nine study winners on three additional grouped partitions. Select a configuration using the mean validation MAE and examine its sensitivity to model seeds.
5. Assess the frozen configuration on the held-out test. Interpret the saved errors and development-fold permutation importance alongside dataset limitations.

## Run the notebook

Open `submission/experiment.ipynb` in JupyterLab with a Python 3.12 kernel and choose **Restart Kernel and Run All Cells**. The setup cell checks the pinned package versions and offers installation when needed. Restart the kernel after installation, then run all cells again. Dependency installation requires internet access.

The notebook embeds the data snapshot and completed experiment records, which it restores to a `gasoline_outputs_<hash>` folder. The completed studies and test predictions are loaded from those records. The notebook recomputes test metrics from the saved prediction vector. The final fitted pipeline itself was not retained, and the last code cell is empty despite the preceding note about additional verification.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab submission/experiment.ipynb
```

JupyterLab and an IPython kernel must be installed in the active environment. Package versions for the experiment are listed in `requirements.txt`.

## Repository contents

- `submission/experiment.ipynb` — self-contained notebook with code, outputs, data snapshot and saved experiment records.
- `submission/report.pdf` — five-page report with methods, results and references.
- `data/` — source data, metadata and persisted group assignments.
- `results/` — trial records, validation comparisons, frozen specification and test predictions.
- `figures/` — figures generated from the experiment.
- `requirements.txt` — pinned scientific package versions.

## Data source and limitations

Natural Resources Canada, **2025 Fuel Consumption Ratings**, CSV version 24 July 2026, accessed 27 October 2026. Published under the Open Government Licence – Canada. [Open Government dataset](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64).

The models use five coarse features and omit factors such as vehicle weight, drivetrain details and driving conditions. The repeated cross-validation estimates share observations and are descriptive, so their standard deviations are not independent confidence intervals.

