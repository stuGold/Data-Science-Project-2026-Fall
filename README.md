# LEGO Expected-value Generator and Optimizer (LEGO)
Stuart Goldkamp and Charlie Lamotte, CPSC 322

Predicts whether a LEGO set's US retail price is **low** (< $20), **medium** ($20–$49.99), or
**high** (≥ $50) from attributes known before release, comparing Naive Bayes, a decision tree, and
a random forest implemented from scratch.

## How to Run
1. Run inside the `continuumio/anaconda3:2024.06-1` Docker container (or any Python 3 with `numpy`,
   `matplotlib`, and `tabulate`).
2. Open `lego_report.ipynb` and click **Run All**. The random forest tuning cell takes about 5–10 minutes.
3. Run the unit tests with `pytest --verbose`.

## Organization
* `lego_report.ipynb`: the technical report (EDA, classification results, conclusions)
* `proposal.ipynb`: the original project proposal
* `mysklearn/`: our classification package
  * `myclassifiers.py`: Dummy, Naive Bayes, decision tree, and random forest classifiers
  * `myevaluation.py`: train/test splitting, bootstrapping, and evaluation metrics
  * `myutils.py`: evaluation, tuning, and reporting utilities
  * `lego_utils.py`: loading and cleaning the Brickset data
  * `plot_utils.py`: plotting functions for the EDA
  * `mypytable.py`: table utilities from earlier assignments
* `test_random_forest.py`, `test_myclassifiers.py`, `test_myevaluation.py`: unit tests
* `input_data/lego_sets/`: the raw Brickset data (one CSV per year, 1970–2025)
* `output_data/`: outputs: the cleaned dataset, figures, and random forest tuning results