"""Pure-NumPy evaluator for the saved LightGBM model (results/lightgbm_model.txt).

Why: on some Windows Python installs the compiled LightGBM library crashes
("access violation reading 0x0000..."). Prediction only needs the trees in the
text file, so this evaluator reads them and gives the same probabilities without
LightGBM. It also gives per-feature contributions (path attribution: each split
adds child_value - node_value to its feature) so every prediction can be explained.
"""
import numpy as np


class NumpyLGBM:
    def __init__(self, model_text):
        self.trees, self.feature_names, self.sigmoid = [], [], 1.0
        lines = model_text.splitlines()
        for ln in lines:
            if ln.startswith("feature_names="):
                self.feature_names = ln.split("=", 1)[1].split()
            elif ln.startswith("objective="):
                for tok in ln.split()[1:]:
                    if tok.startswith("sigmoid:"):
                        self.sigmoid = float(tok.split(":")[1])
            elif ln.startswith("Tree="):
                break
        cur = None
        for ln in lines:
            if ln.startswith("Tree="):
                cur = {}
                self.trees.append(cur)
            elif ln.startswith("end of trees"):
                break
            elif cur is not None and "=" in ln:
                k, v = ln.split("=", 1)
                cur[k] = v
        self.trees = [self._parse(t) for t in self.trees]

    @staticmethod
    def _parse(t):
        num_leaves = int(t["num_leaves"])
        leaf_value = np.array(t["leaf_value"].split(), float)
        if num_leaves == 1:
            return {"single": True, "leaf_value": leaf_value}
        arr = lambda k, dt: np.array(t[k].split(), dt)  # noqa: E731
        dtype = arr("decision_type", np.int64)
        return {"single": False,
                "feature": arr("split_feature", np.int64),
                "threshold": arr("threshold", float),
                "default_left": (dtype & 2) > 0,
                "missing_type": (dtype >> 2) & 3,      # 0 none, 1 zero, 2 NaN
                "left": arr("left_child", np.int64),
                "right": arr("right_child", np.int64),
                "leaf_value": leaf_value,
                "internal_value": arr("internal_value", float)}

    def _go_left(self, t, node, x):
        thr = t["threshold"][node]
        mt = t["missing_type"][node]
        dl = t["default_left"][node]
        nan = np.isnan(x)
        if mt == 2:                                   # NaN = missing -> default branch
            return np.where(nan, dl, x <= thr)
        if mt == 1:                                   # zero (or NaN) = missing
            miss = nan | (x == 0)
            return np.where(miss, dl, x <= thr)
        x = np.where(nan, 0.0, x)                     # no missing handling: NaN -> 0
        return x <= thr

    def raw_and_contrib(self, X):
        X = np.asarray(X, float)
        n, m = X.shape
        raw = np.zeros(n)
        contrib = np.zeros((n, m + 1))                # last column = bias
        for t in self.trees:
            if t["single"]:
                raw += t["leaf_value"][0]
                contrib[:, -1] += t["leaf_value"][0]
                continue
            node = np.zeros(n, np.int64)              # >=0 internal node, <0 leaf (~idx)
            value = np.full(n, t["internal_value"][0])
            contrib[:, -1] += t["internal_value"][0]
            active = np.ones(n, bool)
            while active.any():
                for nd in np.unique(node[active]):
                    rows = np.where(active & (node == nd))[0]
                    f = t["feature"][nd]
                    left = self._go_left(t, nd, X[rows, f])
                    child = np.where(left, t["left"][nd], t["right"][nd])
                    cval = np.where(child < 0, t["leaf_value"][~np.minimum(child, -1)],
                                    t["internal_value"][np.maximum(child, 0)])
                    contrib[rows, f] += cval - value[rows]
                    value[rows] = cval
                    node[rows] = child
                active = node >= 0
            raw += value
        return raw, contrib

    def predict(self, X, pred_contrib=False):
        raw, contrib = self.raw_and_contrib(X)
        if pred_contrib:
            return contrib
        return 1.0 / (1.0 + np.exp(-self.sigmoid * raw))
