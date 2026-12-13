import numpy as np

from mysklearn import myutils, myevaluation
from mysklearn.myclassifiers import MyDecisionTreeClassifier, MyRandomForestClassifier

# interview dataset
X_train_interview = [
    ["Senior", "Java", "no", "no"],
    ["Senior", "Java", "no", "yes"],
    ["Mid", "Python", "no", "no"],
    ["Junior", "Python", "no", "no"],
    ["Junior", "R", "yes", "no"],
    ["Junior", "R", "yes", "yes"],
    ["Mid", "R", "yes", "yes"],
    ["Senior", "Python", "no", "no"],
    ["Senior", "R", "yes", "no"],
    ["Junior", "Python", "yes", "no"],
    ["Senior", "Python", "yes", "yes"],
    ["Mid", "Python", "no", "yes"],
    ["Mid", "Java", "yes", "no"],
    ["Junior", "Python", "no", "yes"]
]
y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False",
                     "True", "True", "True", "True", "True", "False"]
tree_interview = \
        ["Attribute", "att0",
            ["Value", "Junior",
                ["Attribute", "att3",
                    ["Value", "no", ["Leaf", "True", 3, 5]],
                    ["Value", "yes", ["Leaf", "False", 2, 5]]
                ]
            ],
            ["Value", "Mid", ["Leaf", "True", 4, 14]],
            ["Value", "Senior",
                ["Attribute", "att2",
                    ["Value", "no", ["Leaf", "False", 3, 5]],
                    ["Value", "yes", ["Leaf", "True", 2, 5]]
                ]
            ]
        ]


def test_compute_random_subset():
    values = ["att0", "att1", "att2", "att3"]
    rng = np.random.default_rng(0)
    subset = myutils.compute_random_subset(values, 2, rng)
    assert len(subset) == 2
    assert len(set(subset)) == 2                              # no duplicates
    assert all(value in values for value in subset)
    assert subset == sorted(subset, key=values.index)         # original order kept
    assert myutils.compute_random_subset(values, 5, rng) == values   # F >= len -> all
    # same seed -> same subset
    assert myutils.compute_random_subset(values, 2, np.random.default_rng(1)) == \
        myutils.compute_random_subset(values, 2, np.random.default_rng(1))


def test_stratified_train_test_split():
    # interview: 9 "True", 5 "False" -> test gets round(9/3)=3 True and round(5/3)=2 False
    X_train, X_test, y_train, y_test = myevaluation.stratified_train_test_split(
        X_train_interview, y_train_interview, test_size=1/3, random_state=0)
    assert len(X_test) == len(y_test) == 5
    assert len(X_train) == len(y_train) == 9
    assert y_test.count("True") == 3
    assert y_test.count("False") == 2
    # every instance lands in exactly one set
    assert sorted(X_train + X_test) == sorted(X_train_interview)
    # labels stay attached to their instances
    for X_part, y_part in [(X_train, y_train), (X_test, y_test)]:
        for instance, label in zip(X_part, y_part):
            assert y_train_interview[X_train_interview.index(instance)] == label
    # same seed -> same split
    assert myevaluation.stratified_train_test_split(
        X_train_interview, y_train_interview, test_size=1/3, random_state=0) == \
        (X_train, X_test, y_train, y_test)


def test_decision_tree_max_features():
    # no max_features (or F >= number of attributes) -> a normal decision tree
    tree_clf = MyDecisionTreeClassifier()
    tree_clf.fit(X_train_interview, y_train_interview)
    assert tree_clf.tree == tree_interview
    tree_clf = MyDecisionTreeClassifier(max_features=4)
    tree_clf.fit(X_train_interview, y_train_interview)
    assert tree_clf.tree == tree_interview
    # random attribute subsets: same seed -> same tree
    tree1 = MyDecisionTreeClassifier(max_features=2, random_state=0)
    tree1.fit(X_train_interview, y_train_interview)
    tree2 = MyDecisionTreeClassifier(max_features=2, random_state=0)
    tree2.fit(X_train_interview, y_train_interview)
    assert tree1.tree == tree2.tree
    assert tree1.tree[0] == "Attribute"
    assert set(tree1.predict(X_train_interview)) <= {"True", "False"}


def test_random_forest_classifier_fit():
    forest_clf = MyRandomForestClassifier(n_trees=20, m_trees=7, f_attributes=2, random_state=0)
    forest_clf.fit(X_train_interview, y_train_interview)
    assert len(forest_clf.forest) == 7                         # keeps M trees
    for tree_clf in forest_clf.forest:
        assert isinstance(tree_clf, MyDecisionTreeClassifier)
        assert tree_clf.tree[0] in ("Attribute", "Leaf")
        assert tree_clf.max_features == 2                      # built with F
    # same seed -> same forest
    forest_clf2 = MyRandomForestClassifier(n_trees=20, m_trees=7, f_attributes=2, random_state=0)
    forest_clf2.fit(X_train_interview, y_train_interview)
    assert [t.tree for t in forest_clf.forest] == [t.tree for t in forest_clf2.forest]


def test_random_forest_classifier_predict():
    # majority voting with a hand-built forest of single-leaf trees
    forest_clf = MyRandomForestClassifier(n_trees=3, m_trees=3, f_attributes=2)
    forest_clf.forest = []
    for label in ["True", "True", "False"]:
        tree_clf = MyDecisionTreeClassifier()
        tree_clf.tree = ["Leaf", label, 1, 1]
        forest_clf.forest.append(tree_clf)
    assert forest_clf.predict([["Junior", "Java", "yes", "no"],
                               ["Senior", "R", "no", "yes"]]) == ["True", "True"]
    forest_clf.forest[1].tree = ["Leaf", "False", 1, 1]        # now 2 "False" vs 1 "True"
    assert forest_clf.predict([["Junior", "Java", "yes", "no"]]) == ["False"]

    # a fitted forest (N=20, M=7, F=2) should fit its own training data well
    forest_clf = MyRandomForestClassifier(n_trees=20, m_trees=7, f_attributes=2, random_state=0)
    forest_clf.fit(X_train_interview, y_train_interview)
    y_pred = forest_clf.predict(X_train_interview)
    assert len(y_pred) == len(y_train_interview)
    assert set(y_pred) <= {"True", "False"}
    accuracy = sum(p == a for p, a in zip(y_pred, y_train_interview)) / len(y_pred)
    assert accuracy >= 0.7