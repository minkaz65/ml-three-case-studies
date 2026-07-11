"""
mllib.py — a small, dependency-free machine-learning library (NumPy only).
Implements preprocessing, metrics, and models used across the three case studies.
Written for the ML Portfolio because scikit-learn was unavailable in the build
environment. All algorithms are standard textbook implementations.
"""
import numpy as np

RNG = np.random.default_rng(42)

# ---------------------------------------------------------------- utilities
def train_test_split(X, y, test_size=0.2, seed=42, stratify=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = np.arange(n)
    if stratify is not None:
        test_idx = []
        for cls in np.unique(stratify):
            c = idx[stratify == cls]
            rng.shuffle(c)
            k = int(round(len(c) * test_size))
            test_idx.extend(c[:k].tolist())
        test_idx = np.array(test_idx)
    else:
        rng.shuffle(idx)
        k = int(round(n * test_size))
        test_idx = idx[:k]
    mask = np.zeros(n, dtype=bool)
    mask[test_idx] = True
    return X[~mask], X[mask], y[~mask], y[mask]

class StandardScaler:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def fit_transform(self, X):
        return self.fit(X).transform(X)

# ---------------------------------------------------------------- metrics
def accuracy(y, p):
    return np.mean(y == (p >= 0.5).astype(int))

def confusion(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tp = int(np.sum((yhat == 1) & (y == 1)))
    tn = int(np.sum((yhat == 0) & (y == 0)))
    fp = int(np.sum((yhat == 1) & (y == 0)))
    fn = int(np.sum((yhat == 0) & (y == 1)))
    return tp, tn, fp, fn

def precision_recall_f1(y, p, thr=0.5):
    tp, tn, fp, fn = confusion(y, p, thr)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1

def roc_auc(y, p):
    # rank-based (Mann-Whitney U) AUC
    y = np.asarray(y); p = np.asarray(p)
    pos = p[y == 1]; neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    avg = sums / counts
    ranks = avg[inv]
    r_pos = ranks[y == 1].sum()
    auc = (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return float(auc)

def roc_curve(y, p, n=100):
    thr = np.linspace(0, 1, n)
    tpr, fpr = [], []
    P = np.sum(y == 1); N = np.sum(y == 0)
    for t in thr:
        yhat = (p >= t).astype(int)
        tpr.append(np.sum((yhat == 1) & (y == 1)) / P if P else 0)
        fpr.append(np.sum((yhat == 1) & (y == 0)) / N if N else 0)
    return np.array(fpr), np.array(tpr)

def regression_metrics(y, yhat):
    err = y - yhat
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = np.sum(err ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot else 0.0
    mape = float(np.mean(np.abs(err) / np.where(y == 0, 1, y)) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}

# ---------------------------------------------------------------- linear models
class LogisticRegression:
    def __init__(self, lr=0.1, epochs=800, l2=0.001):
        self.lr = lr; self.epochs = epochs; self.l2 = l2
    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d); self.b = 0.0
        for _ in range(self.epochs):
            z = X @ self.w + self.b
            p = 1 / (1 + np.exp(-z))
            g = p - y
            self.w -= self.lr * (X.T @ g / n + self.l2 * self.w)
            self.b -= self.lr * np.mean(g)
        return self
    def predict_proba(self, X):
        return 1 / (1 + np.exp(-(X @ self.w + self.b)))

class LinearRegression:
    def __init__(self, l2=1.0):
        self.l2 = l2
    def fit(self, X, y):
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        A = Xb.T @ Xb + self.l2 * np.eye(d + 1)
        A[0, 0] -= self.l2
        self.coef = np.linalg.solve(A, Xb.T @ y)
        return self
    def predict(self, X):
        n = X.shape[0]
        return np.hstack([np.ones((n, 1)), X]) @ self.coef

# ---------------------------------------------------------------- CART tree
class _Node:
    __slots__ = ("feat", "thr", "left", "right", "value")
    def __init__(self):
        self.feat = None; self.thr = None
        self.left = None; self.right = None; self.value = None

class DecisionTree:
    def __init__(self, task="classification", max_depth=8, min_samples=20,
                 n_thresholds=32, feature_subset=None, seed=0):
        self.task = task; self.max_depth = max_depth
        self.min_samples = min_samples; self.n_thresholds = n_thresholds
        self.feature_subset = feature_subset
        self.rng = np.random.default_rng(seed)
    def _leaf(self, y):
        node = _Node()
        node.value = float(np.mean(y))  # prob of positive OR mean target
        return node
    def _impurity_gain(self, y, col, thr):
        left = col <= thr
        yl, yr = y[left], y[~left]
        if len(yl) == 0 or len(yr) == 0:
            return -np.inf
        if self.task == "classification":
            def gini(a):
                p = np.mean(a); return 1 - p*p - (1-p)*(1-p)
            parent = gini(y)
            child = (len(yl)*gini(yl) + len(yr)*gini(yr)) / len(y)
        else:
            parent = np.var(y)
            child = (len(yl)*np.var(yl) + len(yr)*np.var(yr)) / len(y)
        return parent - child
    def _build(self, X, y, depth):
        node = _Node()
        if (depth >= self.max_depth or len(y) < self.min_samples or
                np.all(y == y[0])):
            return self._leaf(y)
        n, d = X.shape
        feats = np.arange(d)
        if self.feature_subset:
            feats = self.rng.choice(d, size=min(self.feature_subset, d), replace=False)
        best_gain = 0.0; best = None
        for f in feats:
            col = X[:, f]
            qs = np.quantile(col, np.linspace(0.05, 0.95, self.n_thresholds))
            for thr in np.unique(qs):
                g = self._impurity_gain(y, col, thr)
                if g > best_gain:
                    best_gain = g; best = (f, thr)
        if best is None:
            return self._leaf(y)
        f, thr = best
        left = X[:, f] <= thr
        node.feat = f; node.thr = thr
        node.left = self._build(X[left], y[left], depth + 1)
        node.right = self._build(X[~left], y[~left], depth + 1)
        return node
    def fit(self, X, y):
        self.root = self._build(X, y.astype(float), 0)
        return self
    def _pred_one(self, x, node):
        while node.value is None:
            node = node.left if x[node.feat] <= node.thr else node.right
        return node.value
    def predict(self, X):
        return np.array([self._pred_one(x, self.root) for x in X])

class RandomForest:
    def __init__(self, task="classification", n_trees=40, max_depth=10,
                 min_samples=15, seed=42):
        self.task = task; self.n_trees = n_trees
        self.max_depth = max_depth; self.min_samples = min_samples
        self.seed = seed
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.trees = []
        fs = max(1, int(np.sqrt(d))) if self.task == "classification" else max(1, d // 3)
        self.feat_importance = np.zeros(d)
        for t in range(self.n_trees):
            idx = rng.integers(0, n, n)  # bootstrap
            tree = DecisionTree(self.task, self.max_depth, self.min_samples,
                                feature_subset=fs, seed=self.seed + t)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
            self._accum_importance(tree.root, d)
        s = self.feat_importance.sum()
        if s > 0:
            self.feat_importance /= s
        return self
    def _accum_importance(self, node, d):
        if node.value is not None:
            return
        self.feat_importance[node.feat] += 1
        self._accum_importance(node.left, d)
        self._accum_importance(node.right, d)
    def predict(self, X):
        preds = np.mean([t.predict(X) for t in self.trees], axis=0)
        return preds

def predict_proba_forest(rf, X):
    return rf.predict(X)
