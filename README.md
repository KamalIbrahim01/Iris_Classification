# Iris Flower Species Classification Using Machine Learning

A reproducible comparison of six approaches for classifying Iris flowers from four measurements. This portfolio project uses Scikit-learn's built-in Iris dataset, a stratified 80:20 train/test split, macro-averaged evaluation metrics, and prediction-generated visualizations.

> This is an educational project, not a production-ready classification system.

## Problem statement

Given sepal and petal measurements, predict one of three Iris species: Setosa, Versicolor, or Virginica. The project compares five estimators fitted on the training data with one transparent, manually written rule baseline.

## Objectives

- Prepare and inspect a small, balanced classification dataset.
- Compare different classifier families on one common held-out test set.
- Use pipelines to scale features for distance and optimization-based methods without fitting preprocessing on test data.
- Report class-level confusion matrices and accuracy, macro precision, macro recall, and macro F1-score.
- Document the limits of drawing conclusions from one small test split.

## Dataset

The Iris dataset contains 150 observations, four numeric features measured in centimeters, and three species with 50 observations per species. The features are sepal length, sepal width, petal length, and petal width. The dataset is loaded from Scikit-learn, so a separate download is not required (Scikit-learn developers, n.d.-a).

## Methods

The notebook uses an 80:20 stratified split with `random_state=42`, producing 120 training rows and 30 test rows (10 per species). The test set is used only for evaluation. Logistic Regression, KNN, and SVM use `StandardScaler` inside Scikit-learn pipelines; the scaler is therefore fitted on training rows only. The Decision Tree, Gaussian Naive Bayes, and manual rules use the original experiment settings.

The scaler is fitted on training rows and applied to test rows through the pipeline, following Scikit-learn's preprocessing workflow (Scikit-learn developers, n.d.-c, n.d.-d).

The six compared approaches are:

1. **Decision Tree** - Gini criterion and `random_state=42`.
2. **Rule-Based Classifier** - manually specified rules using petal length and petal width thresholds. It is not fitted to the training data and is not a machine learning model.
3. **Gaussian Naive Bayes** - class-conditional Gaussian feature distributions.
4. **Logistic Regression** - standardized features, `max_iter=1000`, and `random_state=42`.
5. **K-Nearest Neighbors** - standardized features and `n_neighbors=5`.
6. **Support Vector Machine** - standardized features and an RBF kernel with `C=1.0` and `gamma="scale"`.

## Evaluation methodology

Every approach is evaluated against the same 30 held-out observations. The notebook calculates each metric from fresh predictions. Precision, recall, and F1-score are macro averages: each of the three classes receives equal weight. Accuracy is included as an additional metric. Confusion matrices use true classes as rows and predicted classes as columns (Scikit-learn developers, n.d.-b).

## Results

| Model | Accuracy | Macro precision | Macro recall | Macro F1-score |
|---|---:|---:|---:|---:|
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |
| Rule-Based | 0.967 | 0.970 | 0.967 | 0.967 |
| Gaussian Naive Bayes | 0.967 | 0.970 | 0.967 | 0.967 |
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| K-Nearest Neighbors | 0.933 | 0.944 | 0.933 | 0.933 |
| Support Vector Machine | 0.967 | 0.970 | 0.967 | 0.967 |

The table is reproduced from `results/model_comparison.csv`; values are rounded to three decimals here. On this split, Gaussian Naive Bayes and SVM tie for the highest F1 among fitted estimators. The manually defined rule baseline has the same rounded metrics, but its thresholds were not learned from training data. All six approaches classified the 10 Setosa test flowers correctly. Errors among the fitted models occurred between Versicolor and Virginica, whose measurements overlap more than Setosa's in this dataset (Fisher, 1936). These results describe one split only; they do not establish a universally best classifier.

### Visual results

![Model performance comparison](results/model_comparison.png)

Confusion matrices generated directly from the predictions:

- [Decision Tree](results/confusion_matrices/decision_tree.png)
- [Rule-Based](results/confusion_matrices/rule_based.png)
- [Gaussian Naive Bayes](results/confusion_matrices/naive_bayes.png)
- [Logistic Regression](results/confusion_matrices/logistic_regression.png)
- [KNN](results/confusion_matrices/knn.png)
- [SVM](results/confusion_matrices/svm.png)

The Decision Tree visualization is available at [`results/decision_tree_structure.png`](results/decision_tree_structure.png).

## Project structure

```text
iris-flower-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── iris_classification.ipynb
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── decision_tree_structure.png
│   └── confusion_matrices/
└── report/
    └── iris_classification_report.pdf
```

## Installation and use

From the project root, create an environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Launch Jupyter from the project root and open the notebook:

```bash
jupyter notebook notebooks/iris_classification.ipynb
```

Run the notebook from the first cell through the final cell. It regenerates the CSV, performance chart, tree diagram, and six confusion matrices under `results/`.

## Limitations

- A single 80:20 split can produce different scores under a different random state. The fixed seed makes this experiment repeatable, not statistically conclusive.
- The test set has 30 rows, so one changed prediction moves accuracy by approximately 0.033.
- Iris is small, balanced, and comparatively clean; these results do not establish performance on new populations or measurement conditions.
- The rule thresholds are manually specified and their selection history was not recorded. If they were chosen after inspecting the full dataset, their reported test score may be optimistic.
- No hyperparameter tuning or repeated cross-validation was performed; the original experiment settings were retained.

## References

Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics, 7*(2), 179-188. https://doi.org/10.1111/j.1469-1809.1936.tb02137.x

Scikit-learn developers. (n.d.-a). *load_iris*. Scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html

Scikit-learn developers. (n.d.-b). *Metrics and scoring: Quantifying the quality of predictions*. Scikit-learn documentation. https://scikit-learn.org/stable/modules/model_evaluation.html

Scikit-learn developers. (n.d.-c). *Pipeline*. Scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html

Scikit-learn developers. (n.d.-d). *StandardScaler*. Scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
