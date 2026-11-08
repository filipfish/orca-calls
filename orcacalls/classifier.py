"""Call-type classifier with an explicit "unknown" outcome.

Logistic regression on standardised features. A call is "unknown" when the top
probability is under a calibrated threshold, or when it sits farther from its
predicted class centre than the training calls of that class (open set: logistic
regression alone grows more confident the farther a call is from everything).
"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

UNKNOWN = "unknown"
MIN_EXAMPLES = 30


@dataclass
class Model:
    scaler: StandardScaler
    clf: LogisticRegression
    classes: list
    centers: np.ndarray
    radius: np.ndarray  # per class, 99th percentile of training distances
    threshold: float = 0.0
    radius_scale: float = 1.5
    info: dict = field(default_factory=dict)

    def scores(self, X):
        Z = self.scaler.transform(X)
        P = self.clf.predict_proba(Z)
        k = P.argmax(1)
        dist = np.linalg.norm(Z - self.centers[k], axis=1)
        return k, P.max(1), dist / self.radius[k]

    def predict(self, X, threshold=None, radius_scale=None):
        t = self.threshold if threshold is None else threshold
        s = self.radius_scale if radius_scale is None else radius_scale
        k, p, rel = self.scores(X)
        labels = np.array(self.classes, dtype=object)[k]
        labels[(p < t) | (rel > s)] = UNKNOWN
        return labels.astype(str), p


def train(X, y, min_examples: int = MIN_EXAMPLES) -> Model:
    """Fit on classes with at least min_examples; the rest are left to "unknown"."""
    y = np.asarray(y)
    names, counts = np.unique(y, return_counts=True)
    keep_classes = sorted(names[counts >= min_examples])
    keep = np.isin(y, keep_classes)
    scaler = StandardScaler().fit(X[keep])
    Z = scaler.transform(X[keep])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5).fit(Z, y[keep])
    order = [list(clf.classes_).index(c) for c in keep_classes]
    assert order == list(range(len(order)))
    centers = np.stack([Z[y[keep] == c].mean(0) for c in keep_classes])
    radius = np.array([np.percentile(np.linalg.norm(Z[y[keep] == c] - centers[i], axis=1), 99) + 1e-9
                       for i, c in enumerate(keep_classes)])
    return Model(scaler, clf, keep_classes, centers, radius,
                 info={"dropped": sorted(set(names) - set(keep_classes))})


def calibrate_threshold(model: Model, Xv, yv, max_abstain: float = 0.3) -> Model:
    """Pick threshold and radius scale maximising macro-F1 on the calls kept,
    subject to abstaining on at most max_abstain of the validation calls."""
    yv = np.asarray(yv)
    best = (-1.0, 0.0, np.inf)
    k, p, rel = model.scores(Xv)
    pred = np.array(model.classes, dtype=object)[k].astype(str)
    for s in (1.0, 1.5, 2.0, 3.0, 5.0, np.inf):
        for t in np.unique(np.r_[0.0, np.quantile(p, np.linspace(0, 0.5, 26))]):
            keep = (p >= t) & (rel <= s)
            if 1 - keep.mean() > max_abstain + 1e-9 or keep.sum() == 0:
                continue
            f1 = f1_score(yv[keep], pred[keep], average="macro", zero_division=0)
            if f1 > best[0] + 1e-9:
                best = (f1, float(t), float(s))
    model.threshold, model.radius_scale = best[1], best[2]
    model.info.update(val_macro_f1=round(best[0], 4))
    return model
