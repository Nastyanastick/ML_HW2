import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    sorted_indices = np.argsort(feature_vector)
    sorted_features = feature_vector[sorted_indices]
    sorted_targets = target_vector[sorted_indices]
    thresholds = (sorted_features[:-1] + sorted_features[1:]) / 2
    mask = sorted_features[:-1] != sorted_features[1:]
    thresholds = thresholds[mask]
    if len(thresholds) == 0:
        return thresholds, np.array([]), None, None
    split = sorted_features[:, np.newaxis] <= thresholds
    left_0 = np.sum(split & (sorted_targets[:, np.newaxis] == 0), axis=0)
    left_1 = np.sum(split & (sorted_targets[:, np.newaxis] == 1), axis=0)
    right_0 = np.sum(~split & (sorted_targets[:, np.newaxis] == 0), axis=0)
    right_1 = np.sum(~split & (sorted_targets[:, np.newaxis] == 1), axis=0)
    left_total = left_0 + left_1
    right_total = right_0 + right_1
    H_left = 1 - (left_0 / left_total) ** 2 - (left_1 / left_total) ** 2
    H_right = 1 - (right_0 / right_total) ** 2 - (right_1 / right_total) ** 2
    ginis = -(left_total / len(sorted_features) * H_left + right_total / len(sorted_features) * H_right)
    best_index = np.argmax(ginis)
    threshold_best = thresholds[best_index]
    gini_best = ginis[best_index]
    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def get_params(self, deep=True):
        return {
            "feature_types": self._feature_types,
            "max_depth": self._max_depth,
            "min_samples_split": self._min_samples_split,
            "min_samples_leaf": self._min_samples_leaf
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, "_" + key, value)
        return self

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):   # ошибка. остановка когда все объекты в узле к одному классу
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return
        
        min_split = 2 if self._min_samples_split is None else self._min_samples_split
        min_leaf = 1 if self._min_samples_leaf is None else self._min_samples_leaf
        if ((self._max_depth is not None and depth >= self._max_depth)or len(sub_y) < min_split):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):   # ошибка. индекс 0 тоже берем
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count  # ошибка
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))    # ошибка
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])   # ошибка
            else:
                raise ValueError

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y) # ошибка. порогов нет -> к след
            if len(thresholds) == 0:
                continue
            left_sizes = np.searchsorted(np.sort(feature_vector), thresholds, side="left")
            valid = (left_sizes >= min_leaf) & (len(sub_y) - left_sizes >= min_leaf)
            if not np.any(valid):
                continue

            valid_indeces = np.flatnonzero(valid)
            best_index = valid_indeces[np.argmax(ginis[valid])]
            threshold = thresholds[best_index]
            gini = ginis[best_index]
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":     # ошибка. с маленькой буквы
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0] # ошибка
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)    # ошибка

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self._feature_types[feature] == "real":
                go_left = x[feature] < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            if go_left:
                node = node["left_child"]
            else:
                node = node["right_child"]
        return node["class"]

    def fit(self, X, y):
        self._tree = {}
        self._fit_node(X, y, self._tree, depth=0)
        return self

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
