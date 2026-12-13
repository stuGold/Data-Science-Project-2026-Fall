import numpy as np # use numpy's random number generation
from tabulate import tabulate
from mysklearn import myevaluation
import math

def euclidean_distance(a, b):
    """
    Compute the Euclidean distance between two points.

    Args:
        a (list of numeric values): First point.
        b (list of numeric values): Second point.

    Returns:
        float: Euclidean distance between the two points.
    """
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def doe_mpg_rating(mpg):
    """
    Map an MPG value to a DOE fuel economy rating from 1 (worst) to 10 (best).

    Args:
        mpg (float): The MPG value to be rated.

    Returns:
        int: The corresponding DOE fuel economy rating.
    """
    cutoffs = [(45, 10), (37, 9), (31, 8), (27, 7), (24, 6),
               (20, 5), (17, 4), (15, 3), (14, 2)]
    for lower, rating in cutoffs:
        if mpg >= lower:
            return rating
    return 1

def normalize_columns(train_X, test_X):
    """
    Normalize the columns of the training and testing data to the range [0, 1].

    Args:
        train_X (list of list of numeric values): Training data.
        test_X (list of list of numeric values): Testing data.

    Returns:
        tuple: Normalized training and testing data.
    """
    num_cols = len(train_X[0])
    mins = [min(row[i] for row in train_X) for i in range(num_cols)]
    maxs = [max(row[i] for row in train_X) for i in range(num_cols)]

    def scale(rows):
        return [[(row[i] - mins[i]) / (maxs[i] - mins[i]) for i in range(num_cols)] for row in rows]

    return scale(train_X), scale(test_X)

def build_confusion_table(matrix, labels):
    """Add a label column, Total, and Recognition (%) to each confusion matrix row.

    Args:
        matrix (list of list of int): confusion matrix (rows = true, cols = predicted)
        labels (list of obj): class labels in matrix order

    Returns:
        list of list: table rows ready for tabulate
    """
    table = []
    for i, row in enumerate(matrix):
        total = sum(row)
        recognition = round(row[i] / total * 100, 2) if total > 0 else 0
        table.append([labels[i]] + row + [total, recognition])
    return table

def cross_val_predict(X, y, classifier, n_splits=10, random_state=None, shuffle=True):
    """Runs k-fold cross validation and collects every test prediction.

    Args:
        X(list of list of obj): The list of instances (samples)
        y(list of obj): The target y values (parallel to X)
        classifier(obj): An unfitted classifier with fit() and predict() methods
        n_splits(int): Number of folds
        random_state(int): Seed for the fold shuffling, for reproducible results
        shuffle(bool): Whether to shuffle before splitting into folds

    Returns:
        y_true(list of obj): The actual labels of every test instance, across all folds
        y_pred(list of obj): The predicted labels (parallel to y_true)
    """
    folds = myevaluation.kfold_split(X, n_splits=n_splits, random_state=random_state, shuffle=shuffle)
    y_true = []
    y_pred = []
    for train_indexes, test_indexes in folds:
        X_train = [X[i] for i in train_indexes]
        y_train = [y[i] for i in train_indexes]
        X_test = [X[i] for i in test_indexes]
        classifier.fit(X_train, y_train)
        y_pred.extend(classifier.predict(X_test))
        y_true.extend([y[i] for i in test_indexes])
    return y_true, y_pred

def print_classifier_results(name, y_true, y_pred, labels, pos_label, class_name="label"):
    """Prints accuracy, error rate, precision, recall, F1, and a confusion matrix.

    Args:
        name(str): Name of the classifier, used as the section title
        y_true(list of obj): The ground_truth target y values
        y_pred(list of obj): The predicted target y values (parallel to y_true)
        labels(list of obj): The list of possible class labels (row/column order of the matrix)
        pos_label(obj): The label treated as the "positive" class
    """
    accuracy = myevaluation.accuracy_score(y_true, y_pred)
    precision = myevaluation.binary_precision_score(y_true, y_pred, labels, pos_label)
    recall = myevaluation.binary_recall_score(y_true, y_pred, labels, pos_label)
    f1 = myevaluation.binary_f1_score(y_true, y_pred, labels, pos_label)

    print("=" * 40)
    print(name)
    print("=" * 40)
    print(f"Accuracy:   {accuracy:.3f}")
    print(f"Error rate: {1 - accuracy:.3f}")
    print(f"Precision:  {precision:.3f}  (positive class = {pos_label!r})")
    print(f"Recall:     {recall:.3f}")
    print(f"F1 score:   {f1:.3f}")
    print()

    matrix = myevaluation.confusion_matrix(y_true, y_pred, labels)
    rows = []
    for label, row in zip(labels, matrix):
        total = sum(row)
        recognition = row[labels.index(label)] / total * 100 if total > 0 else 0
        rows.append([label] + row + [total, round(recognition, 2)])
    print(tabulate(rows, headers=[class_name] + labels + ["Total", "Recognition (%)"]))
    print()

def get_feature_subset(table, feature_names):
    """Builds X from only the given columns

    Args:
        table(MyPyTable): the full dataset
        feature_names(list of str): the column names to keep
    h
    Returns:
        list of list of obj: the instances containing the chosen features
    """
    indexes = [table.column_names.index(name) for name in feature_names]
    return [[row[i] for i in indexes] for row in table.data]

def compute_random_subset(values, num_values, rng):
    """Randomly selects num_values items from values, keeping their original order.

    Args:
        values(list of obj): the items to choose from (e.g. available attribute names)
        num_values(int): how many to choose (F); if >= len(values), all values are returned
        rng(numpy.random.Generator): random number generator, so results are reproducible

    Returns:
        list of obj: the chosen subset, in the same relative order as values
    """
    if num_values >= len(values):
        return list(values)
    picks = rng.choice(len(values), size=num_values, replace=False)
    return [values[i] for i in sorted(picks)]

def evaluate_classifier(make_classifier, X, y, n_runs=5, test_size=1/3):
    """Evaluates a classifier over several random stratified train/test splits.

    Args:
        make_classifier(function): takes the run number (int) and returns a new, unfitted classifier
        X(list of list of obj): the instances
        y(list of obj): the labels (parallel to X)
        n_runs(int): number of random splits (run i uses random_state=i)
        test_size(float): proportion of each class held out for testing

    Returns:
        accuracies(list of float): the test accuracy of each run
        all_y_true(list of obj): the actual test labels from every run, combined
        all_y_pred(list of obj): the predictions from every run (parallel to all_y_true)
    """
    accuracies = []
    all_y_true = []
    all_y_pred = []
    for run in range(n_runs):
        X_train, X_test, y_train, y_test = myevaluation.stratified_train_test_split(
            X, y, test_size=test_size, random_state=run)
        classifier = make_classifier(run)
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)
        accuracies.append(myevaluation.accuracy_score(y_test, y_pred))
        all_y_true += y_test
        all_y_pred += y_pred
    return accuracies, all_y_true, all_y_pred


def print_multiclass_results(name, y_true, y_pred, labels, accuracies=None, class_name="price_category"):
    """Prints accuracy, error rate, per-class precision/recall/F1, and a confusion matrix.

    Args:
        name(str): title for the results
        y_true(list of obj): the actual labels
        y_pred(list of obj): the predicted labels (parallel to y_true)
        labels(list of obj): the class labels, in display order
        accuracies(list of float or None): per-run accuracies to display, if any
        class_name(str): header for the confusion matrix's first column

    Notes:
        Per-class precision/recall/F1 treat each class as the positive class in turn (one-vs-rest).
    """
    accuracy = myevaluation.accuracy_score(y_true, y_pred)
    print("=" * 50)
    print(name)
    print("=" * 50)
    if accuracies is not None:
        print("Accuracy per run:", [round(acc, 3) for acc in accuracies])
    print(f"Accuracy: {accuracy:.3f}   Error rate: {1 - accuracy:.3f}")
    print()

    rows = []
    for label in labels:
        rows.append([label,
                     round(myevaluation.binary_precision_score(y_true, y_pred, labels, label), 3),
                     round(myevaluation.binary_recall_score(y_true, y_pred, labels, label), 3),
                     round(myevaluation.binary_f1_score(y_true, y_pred, labels, label), 3),
                     y_true.count(label)])
    print(tabulate(rows, headers=["class", "precision", "recall", "F1", "support"]))
    print()

    matrix = myevaluation.confusion_matrix(y_true, y_pred, labels)
    rows = []
    for label, row in zip(labels, matrix):
        total = sum(row)
        recognition = round(row[labels.index(label)] / total * 100, 2) if total > 0 else 0
        rows.append([label] + row + [total, recognition])
    print(tabulate(rows, headers=[class_name] + labels + ["Total", "Recognition (%)"]))
    print()


def tune_random_forest(forest_class, X, y, n_values, m_values, f_values, n_runs=5):
    """Tries every (N, M, F) combination (with M <= N) and records the mean accuracy over n_runs splits.

    Args:
        forest_class(class): the random forest class to construct (MyRandomForestClassifier)
        X(list of list of obj): the instances
        y(list of obj): the labels
        n_values, m_values, f_values(list of int): the values of N, M, and F to try
        n_runs(int): runs per setting

    Returns:
        list of list: rows of [N, M, F, mean accuracy, min accuracy, max accuracy], best first
    """
    results = []
    for n_trees in n_values:
        for m_trees in m_values:
            if m_trees > n_trees:
                continue
            for f_attributes in f_values:
                accuracies, _, _ = evaluate_classifier(
                    lambda run: forest_class(n_trees, m_trees, f_attributes, random_state=run),
                    X, y, n_runs=n_runs)
                results.append([n_trees, m_trees, f_attributes,
                                round(sum(accuracies) / len(accuracies), 4),
                                round(min(accuracies), 4), round(max(accuracies), 4)])
                print(f"N={n_trees}, M={m_trees}, F={f_attributes}: {results[-1][3]}")
    results.sort(key=lambda row: row[3], reverse=True)
    return results

def select_features(X, indexes):
    """Returns a copy of X with only the given attribute columns.

    Args:
        X(list of list of obj): the instances
        indexes(list of int): the column indexes to keep, in order

    Returns:
        list of list of obj: the reduced instances
    """
    return [[instance[i] for i in indexes] for instance in X]