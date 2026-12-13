from mysklearn import myutils
import numpy as np

def _binary_counts(y_true, y_pred, labels, pos_label):
    """Counts true positives, false positives, and false negatives for binary classification.

    Args:
        y_true(list of obj): The ground_truth target y values
        y_pred(list of obj): The predicted target y values (parallel to y_true)
        labels(list of obj): The list of possible class labels. If None, defaults to the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults to the first label in labels

    Returns:
        tp(int): num of true positives
        fp(int): num of false positives
        fn(int): num of false negatives
    """
    if labels is None:
        labels = sorted(set(y_true), key=str)
    if pos_label is None:
        pos_label = labels[0]
    tp = fp = fn = 0
    for actual, predicted in zip(y_true, y_pred):
        if predicted == pos_label and actual == pos_label:
            tp += 1
        elif predicted == pos_label and actual != pos_label:
            fp += 1
        elif predicted != pos_label and actual == pos_label:
            fn += 1
    return tp, fp, fn

def binary_precision_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the precision (for binary classification). The precision is the ratio tp / (tp + fp)
        where tp is the number of true positives and fp the number of false positives.
        The precision is intuitively the ability of the classifier not to label as
        positive a sample that is negative. The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        precision(float): Precision of the positive class

    Notes:
        Loosely based on sklearn's precision_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html
    """
    tp, fp, _ = _binary_counts(y_true, y_pred, labels, pos_label)
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)

def binary_recall_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the recall (for binary classification). The recall is the ratio tp / (tp + fn) where tp is
        the number of true positives and fn the number of false negatives.
        The recall is intuitively the ability of the classifier to find all the positive samples.
        The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        recall(float): Recall of the positive class

    Notes:
        Loosely based on sklearn's recall_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html
    """
    tp, _, fn = _binary_counts(y_true, y_pred, labels, pos_label)
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)

def binary_f1_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the F1 score (for binary classification), also known as balanced F-score or F-measure.
        The F1 score can be interpreted as a harmonic mean of the precision and recall,
        where an F1 score reaches its best value at 1 and worst score at 0.
        The relative contribution of precision and recall to the F1 score are equal.
        The formula for the F1 score is: F1 = 2 * (precision * recall) / (precision + recall)

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        f1(float): F1 score of the positive class

    Notes:
        Loosely based on sklearn's f1_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
    """
    precision = binary_precision_score(y_true, y_pred, labels, pos_label)
    recall = binary_recall_score(y_true, y_pred, labels, pos_label)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def train_test_split(X, y, test_size=0.33, random_state=None, shuffle=True):
    """Split dataset into train and test sets based on a test set size.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X)
            The shape of y is n_samples
        test_size(float or int): float for proportion of dataset to be in test set (e.g. 0.33 for a 2:1 split)
            or int for absolute number of instances to be in test set (e.g. 5 for 5 instances in test set)
        random_state(int): integer used for seeding a random number generator for reproducible results
            Use random_state to seed your random number generator
                you can use the math module or use numpy for your generator
                choose one and consistently use that generator throughout your code
        shuffle(bool): whether or not to randomize the order of the instances before splitting
            Shuffle the rows in X and y before splitting and be sure to maintain the parallel order of X and y!!

    Returns:
        X_train(list of list of obj): The list of training samples
        X_test(list of list of obj): The list of testing samples
        y_train(list of obj): The list of target y values for training (parallel to X_train)
        y_test(list of obj): The list of target y values for testing (parallel to X_test)

    Note:
        Loosely based on sklearn's train_test_split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
    """
    if random_state is not None:
        np.random.seed(random_state)

    n = len(X)
    indices = list(range(n))
    if shuffle:
        for i in range(n):
            j = np.random.randint(0, n)
            indices[i], indices[j] = indices[j], indices[i]

    if isinstance(test_size, float):
        n_test = int(np.ceil(n * test_size))
    else:
        n_test = test_size

    split = n - n_test
    train_idx = indices[:split]
    test_idx = indices[split:]

    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]

    return X_train, X_test, y_train, y_test

def kfold_split(X, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into cross validation folds.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        The first n_samples % n_splits folds have size n_samples // n_splits + 1,
            other folds have size n_samples // n_splits, where n_samples is the number of samples
            (e.g. 11 samples and 4 splits, the sizes of the 4 folds are 3, 3, 3, 2 samples)
        Loosely based on sklearn's KFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html
    """
    if random_state is not None:
        np.random.seed(random_state)

    n = len(X)
    indices = list(range(n))
    if shuffle:
        for i in range(n):
            j = np.random.randint(0, n)
            indices[i], indices[j] = indices[j], indices[i]

    fold_sizes = [n // n_splits + 1 if i < n % n_splits else n // n_splits for i in range(n_splits)]

    test_fold = []
    start = 0
    for size in fold_sizes:
        test_fold.append(indices[start:start + size])
        start += size

    folds = []
    for test_idx in test_fold:
        train_idx = [i for i in indices if i not in test_idx]
        folds.append((train_idx, test_idx))

    return folds

# BONUS function
def stratified_kfold_split(X, y, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into stratified cross validation folds.

    Args:
        X(list of list of obj): The list of instances (samples).
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X).
            The shape of y is n_samples
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        Loosely based on sklearn's StratifiedKFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html#sklearn.model_selection.StratifiedKFold
    """
    return [] # TODO: (BONUS) fix this

def bootstrap_sample(X, y=None, n_samples=None, random_state=None):
    """Split dataset into bootstrapped training set and out of bag test set.

    Args:
        X(list of list of obj): The list of samples
        y(list of obj): The target y values (parallel to X)
            Default is None (in this case, the calling code only wants to sample X)
        n_samples(int): Number of samples to generate. If left to None (default) this is automatically
            set to the first dimension of X.
        random_state(int): integer used for seeding a random number generator for reproducible results

    Returns:
        X_sample(list of list of obj): The list of samples
        X_out_of_bag(list of list of obj): The list of "out of bag" samples (e.g. left-over samples)
        y_sample(list of obj): The list of target y values sampled (parallel to X_sample)
            None if y is None
        y_out_of_bag(list of obj): The list of target y values "out of bag" (parallel to X_out_of_bag)
            None if y is None
    Notes:
        Loosely based on sklearn's resample():
            https://scikit-learn.org/stable/modules/generated/sklearn.utils.resample.html
        Sample indexes of X with replacement, then build X_sample and X_out_of_bag
            as lists of instances using sampled indexes (use same indexes to build
            y_sample and y_out_of_bag)
    """
    if random_state is not None:
        np.random.seed(random_state)

    n = len(X)
    if n_samples is None:
        n_samples = n

    sample_idx = [np.random.randint(0, n) for _ in range(n_samples)]
    sampled = set(sample_idx)
    oob_idx = [i for i in range(n) if i not in sampled]

    X_sample = [X[i] for i in sample_idx]
    X_out_of_bag = [X[i] for i in oob_idx]

    if y is None:
        return X_sample, X_out_of_bag, None, None

    y_sample = [y[i] for i in sample_idx]
    y_out_of_bag = [y[i] for i in oob_idx]

    return X_sample, X_out_of_bag, y_sample, y_out_of_bag

def confusion_matrix(y_true, y_pred, labels):
    """Compute confusion matrix to evaluate the accuracy of a classification.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of str): The list of all possible target y labels used to index the matrix

    Returns:
        matrix(list of list of int): Confusion matrix whose i-th row and j-th column entry
            indicates the number of samples with true label being i-th class
            and predicted label being j-th class

    Notes:
        Loosely based on sklearn's confusion_matrix():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    """
    matrix = [[0] * len(labels) for _ in labels]
    for true_label, pred_label in zip(y_true, y_pred):
        row = labels.index(true_label)
        col = labels.index(pred_label)
        matrix[row][col] += 1
    return matrix


def accuracy_score(y_true, y_pred, normalize=True):
    """Compute the classification prediction accuracy score.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        normalize(bool): If False, return the number of correctly classified samples.
            Otherwise, return the fraction of correctly classified samples.

    Returns:
        score(float): If normalize == True, return the fraction of correctly classified samples (float),
            else returns the number of correctly classified samples (int).

    Notes:
        Loosely based on sklearn's accuracy_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
    """
    correct = 0
    for true_label, pred_label in zip(y_true, y_pred):
        if true_label == pred_label:
            correct += 1
    if normalize:
        return correct / len(y_true)
    return correct

def stratified_train_test_split(X, y, test_size=0.33, random_state=None):
    """Splits X and y into train and test sets, keeping each class's proportion
    (stratified). Used to hold out a test set before fitting a random forest.

    Args:
        X(list of list of obj): The list of instances (samples)
        y(list of obj): The target y values (parallel to X)
        test_size(float): Proportion of each class to put in the test set
        random_state(int): Seed for reproducible shuffling

    Returns:
        X_train(list of list of obj): training instances (the "remainder set")
        X_test(list of list of obj): test instances
        y_train(list of obj): training labels (parallel to X_train)
        y_test(list of obj): test labels (parallel to X_test)
    """
    rng = np.random.default_rng(random_state)
    test_indexes = []
    for label in sorted(set(y), key=str):
        label_indexes = [i for i, label_i in enumerate(y) if label_i == label]
        rng.shuffle(label_indexes)
        test_indexes += label_indexes[:round(len(label_indexes) * test_size)]
    test_set = set(test_indexes)
    train_indexes = [i for i in range(len(y)) if i not in test_set]
    test_indexes = sorted(test_indexes)
    return ([X[i] for i in train_indexes], [X[i] for i in test_indexes],
            [y[i] for i in train_indexes], [y[i] for i in test_indexes])