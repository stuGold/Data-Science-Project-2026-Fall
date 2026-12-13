from mysklearn import myutils
from mysklearn import myevaluation
import numpy as np
import math


class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self, max_features=None, random_state=None):
        """Initializer for MyDecisionTreeClassifier.

        Args:
            max_features(int or None): F, the number of randomly chosen attributes considered
                at each split (None = consider all attributes, i.e. a normal decision tree)
            random_state(int or None): seed for choosing the random attribute subsets
        """
        self.max_features = max_features
        self.rng = np.random.default_rng(random_state)
        self.X_train = None
        self.y_train = None
        self.tree = None

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.X_train = X_train
        self.y_train = y_train
        header = [f"att{i}" for i in range(len(X_train[0]))]
        domains = {}
        for i, attr in enumerate(header):
            domains[attr] = sorted(set(row[i] for row in X_train), key=str)
        train = [row + [label] for row, label in zip(X_train, y_train)]
        self.tree = self._tdidt(train, header, header, domains)





    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        header = [f"att{i}" for i in range(len(X_test[0]))]
        return [self._tdidt_predict(self.tree, instance, header) for instance in X_test]



    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        for conditions, label in self._extract_rules(self.tree, []):
            parts = []
            for attr, value in conditions:
                name = attr if attribute_names is None else attribute_names[int(attr[3:])]
                parts.append(f"{name} == {value}")
            print("IF " + " AND ".join(parts) + f" THEN {class_name} = {label}")



    # BONUS method
    def visualize_tree(self, dot_fname, pdf_fname, attribute_names=None):
        """BONUS: Visualizes a tree via the open source Graphviz graph visualization package and
        its DOT graph language (produces .dot and .pdf files).

        Args:
            dot_fname(str): The name of the .dot output file.
            pdf_fname(str): The name of the .pdf output file generated from the .dot file.
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).

        Notes:
            Graphviz: https://graphviz.org/
            DOT language: https://graphviz.org/doc/info/lang.html
            You will need to install graphviz in the Docker container as shown in class to complete this method.
        """
        pass # TODO: (BONUS) fix this

    @staticmethod
    def _majority_vote(labels):
        """ Returns the most frequent label
        
        Args: labels(list of obj) a list of labels to vote on
        
        Returns: obj - the most frequent label in labels
        """
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        best = max(counts.values())
        return sorted([label for label, count in counts.items() if count == best], key=str)[0]

    @staticmethod
    def _entropy(labels):
        """ Returns the entropy of a list of labels
        
        Args: labels(list of obj) a list of labels to compute entropy for
        
        Returns: float - the entropy of the labels
        """
        n = len(labels)
        entropy = 0
        for label in set(labels):
            p = labels.count(label) / n
            entropy -= p * math.log2(p)
        return entropy

    @staticmethod
    def _partition_instances(instances, attr, header, domains):
        """ Partitions a list of instances based on the values of an attribute

        Args:
            instances(list of list of obj) a list of instances to partition
            attr(str) attribute name
            header(list of str) the header of the instances
            domains(dict) a dictionary of attribute domains

        Returns: dict - a dictionary of partitions
        """
        attr_index = header.index(attr)
        partitions = {value: [] for value in domains[attr]}
        for row in instances:
            partitions[row[attr_index]].append(row)
        return partitions

    def _select_attribute(self, instances, attributes, header, domains):
        """ Selects the best attribute to split on based on information gain
        
        Args:
            instances(list of list of obj) a list of instances to select an attribute from
            attributes(list of str) a list of attribute names
            header(list of str) the header of the instances
            domains(dict) a dictionary of attribute domains
            
        Returns: str - the name of the best attribute to split on
        """
        best_attr = None
        best_e_new = None
        for attr in attributes:
            partitions = self._partition_instances(instances, attr, header, domains)
            e_new = 0
            for partition in partitions.values():
                if len(partition) > 0:
                    e_new += (len(partition) / len(instances)) * self._entropy([row[-1] for row in partition])
            if best_e_new is None or e_new < best_e_new:
                best_attr = attr
                best_e_new = e_new
        return best_attr

    def _tdidt(self, instances, attributes, header, domains):
        """ Recursively builds a decision tree using the TDIDT algorithm

        Returns: list - a nested list
        """
        candidates = attributes
        if self.max_features is not None:
            candidates = myutils.compute_random_subset(attributes, self.max_features, self.rng)
        split_attr = self._select_attribute(instances, candidates, header, domains)
        available_attributes = [attr for attr in attributes if attr != split_attr]
        tree = ["Attribute", split_attr]
        partitions = self._partition_instances(instances, split_attr, header, domains)

        for value in sorted(partitions.keys(), key=str):
            partition = partitions[value]
            labels = [row[-1] for row in partition]

            if len(partition) > 0 and len(set(labels)) == 1:
                tree.append(["Value", value, ["Leaf", labels[0], len(partition), len(instances)]])
            elif len(partition) > 0 and len(available_attributes) == 0:
                tree.append(["Value", value, ["Leaf", self._majority_vote(labels), len(partition), len(instances)]])
            elif len(partition) == 0:
                labels = [row[-1] for row in instances]
                return ["Leaf", self._majority_vote(labels), len(instances), None]
            else:
                subtree = self._tdidt(partition, available_attributes, header, domains)
                if subtree[0] == "Leaf" and subtree[3] is None:
                    subtree[3] = len(instances)
                tree.append(["Value", value, subtree])
        return tree

    def _tdidt_predict(self, tree, instance, header):
        """ Recursively traverses a decision tree to make a prediction
        
        returns: obj - the predicted label for the instance        
        """
        if tree[0] == "Leaf":
            return tree[1]
        attr_index = header.index(tree[1])
        for value in tree[2:]:
            if value[1] == instance[attr_index]:
                return self._tdidt_predict(value[2], instance, header)

        return None

    def _extract_rules(self, tree, conditions):
        """ collects pairs for each path from the root to a leaf
        
        returns: list of tuples
        """
        if tree[0] == "Leaf":
            return [(conditions, tree[1])]
        rules = []
        for value in tree[2:]:
            rules += self._extract_rules(value[2], conditions + [(tree[1], value[1])])
        return rules


class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(YOU CHOOSE THE MOST APPROPRIATE TYPE): The prior probabilities computed for each
            label in the training set.
        conditionals(YOU CHOOSE THE MOST APPROPRIATE TYPE): The conditional probabilities computed for each
            attribute value/label pair in the training set.

    Notes:
        Loosely based on sklearn's Naive Bayes classifiers: https://scikit-learn.org/stable/modules/naive_bayes.html
        You may add additional instance attributes if you would like, just be sure to update this docstring
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyNaiveBayesClassifier.
        """
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Fits a Naive Bayes classifier to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples)
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Naive Bayes is an eager learning algorithm, this method computes the prior probabilities
                and the conditional probabilities for the training data.
            You are free to choose the most appropriate data structures for storing the priors
                and conditionals.
        """
        n_train = len(y_train)
        labels = sorted(set(y_train), key=str)
        n_atts = len(X_train[0])
        # every value each attribute takes on anywhere in the training set
        att_domains = [sorted(set(row[i] for row in X_train), key=str) for i in range(n_atts)]

        self.priors = {}
        self.conditionals = {}
        for label in labels:
            label_rows = [row for row, y in zip(X_train, y_train) if y == label]
            n_label = len(label_rows)
            self.priors[label] = n_label / n_train

            self.conditionals[label] = []
            for i in range(n_atts):
                counts = {value: 0 for value in att_domains[i]}
                for row in label_rows:
                    counts[row[i]] += 1
                self.conditionals[label].append(
                    {value: count / n_label for value, count in counts.items()})

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []
        for instance in X_test:
            best_label = None
            best_prob = -1
            for label, prior in self.priors.items():
                prob = prior
                for i, value in enumerate(instance):
                    prob *= self.conditionals[label][i].get(value, 0)
                if prob > best_prob:
                    best_label = label
                    best_prob = prob
            y_predicted.append(best_label)
        return y_predicted


class MyDummyClassifier:
    """Represents a "dummy" classifier using the "most_frequent" strategy.
        The most_frequent strategy is a Zero-R classifier, meaning it ignores
        X_train and produces zero "rules" from it. Instead, it only uses
        y_train to see what the most frequent class label is. That is
        always the dummy classifier's prediction, regardless of X_test.

    Attributes:
        most_common_label(obj): whatever the most frequent class label in the
            y_train passed into fit()

    Notes:
        Loosely based on sklearn's DummyClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
    """
    def __init__(self):
        """Initializer for DummyClassifier.

        """
        self.most_common_label = None

    def fit(self, X_train, y_train):
        """Fits a dummy classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Zero-R only predicts the most frequent class label, this method
                only saves the most frequent class label.
        """
        counts = {}
        for label in y_train:
            counts[label] = counts.get(label, 0) + 1
        self.most_common_label = max(counts, key=counts.get)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        return [self.most_common_label for _ in X_test]

class MyRandomForestClassifier:
    """Represents a random forest classifier.

    Attributes:
        n_trees(int): N, the number of random decision trees to generate
        m_trees(int): M, the number of most accurate trees kept in the forest
        f_attributes(int): F, the number of random attributes considered at each split
        random_state(int or None): seed for reproducible results
        forest(list of MyDecisionTreeClassifier): the M trees chosen during fit()
    """
    def __init__(self, n_trees=20, m_trees=7, f_attributes=2, random_state=None):
        """Initializer for MyRandomForestClassifier."""
        self.n_trees = n_trees
        self.m_trees = m_trees
        self.f_attributes = f_attributes
        self.random_state = random_state
        self.forest = None

    def fit(self, X_train, y_train):
        """Builds N bootstrapped random decision trees and keeps the M most accurate.

        Args:
            X_train(list of list of obj): The remainder set instances
            y_train(list of obj): The remainder set labels (parallel to X_train)
        """
        rng = np.random.default_rng(self.random_state)
        scored_trees = []
        for _ in range(self.n_trees):
            seed = int(rng.integers(0, 2**31 - 1))
            # bootstrap: training sample + validation set
            X_sample, X_val, y_sample, y_val = myevaluation.bootstrap_sample(
                X_train, y_train, random_state=seed)
            tree_clf = MyDecisionTreeClassifier(max_features=self.f_attributes, random_state=seed)
            tree_clf.fit(X_sample, y_sample)
            # accuracy on the validation set
            if len(y_val) > 0:
                y_pred = tree_clf.predict(X_val)
                accuracy = sum(p == a for p, a in zip(y_pred, y_val)) / len(y_val)
            else:
                accuracy = 0.0
            scored_trees.append((accuracy, tree_clf))
        # keep M most accurate trees
        scored_trees.sort(key=lambda pair: pair[0], reverse=True)
        self.forest = [tree_clf for _, tree_clf in scored_trees[:self.m_trees]]

    def predict(self, X_test):
        """Predicts by simple majority vote of the M trees in the forest.

        Args:
            X_test(list of list of obj): The list of testing samples

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        all_predictions = [tree_clf.predict(X_test) for tree_clf in self.forest]
        y_predicted = []
        for i in range(len(X_test)):
            votes = [predictions[i] for predictions in all_predictions if predictions[i] is not None]
            if len(votes) == 0:
                y_predicted.append(None)
            else:
                y_predicted.append(MyDecisionTreeClassifier._majority_vote(votes))
        return y_predicted