import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

from preprocessing import (load_data, split_data, build_preprocessor,
                           RANDOM_STATE, CLASS_ORDER)

# ---------- 1. Data ----------
df = load_data()
X_train, X_test, y_train, y_test = split_data(df)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_pipeline(clf):
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


# ---------- 2. Baseline models (default hyperparameters) ----------
baseline = {
    "Logistic Regression": make_pipeline(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    "Random Forest": make_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
}

# ---------- 3. Hyperparameter search spaces ----------
param_grids = {
    "Logistic Regression": {
        "clf__C": [0.01, 0.1, 1, 10, 100],          # inverse regularization strength
        "clf__class_weight": [None, "balanced"],    # handle class imbalance
    },
    "Random Forest": {
        "clf__n_estimators": [100, 300],             # number of trees
        "clf__max_depth": [None, 5, 10, 15],         # tree depth (overfitting control)
        "clf__min_samples_leaf": [1, 2, 4],          # minimum samples in a leaf
        "clf__max_features": ["sqrt", None],         # features considered per split
        "clf__class_weight": [None, "balanced"],     # handle class imbalance
    },
}

# ---------- 4. Grid search (5-fold CV, optimizing macro-F1) ----------
tuned = {}
for name, grid in param_grids.items():
    n_comb = int(np.prod([len(v) for v in grid.values()]))
    print(f"\n{name}: {n_comb} combinations x 5 folds = {n_comb * 5} fits")
    search = GridSearchCV(baseline[name], grid, cv=cv, scoring="f1_macro",
                          n_jobs=-1, return_train_score=True)
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    print(f"  search time: {time.perf_counter() - t0:.1f} s")
    print(f"  best params: {search.best_params_}")
    print(f"  best CV macro-F1: {search.best_score_:.3f}")

    res = pd.DataFrame(search.cv_results_)
    cols = [c for c in res.columns if c.startswith("param_")]
    top = res.sort_values("rank_test_score")[cols + ["mean_train_score", "mean_test_score"]].head(5)
    print("  top 5 combinations:\n", top.round(3).to_string(index=False))
    tuned[name] = search.best_estimator_

# ---------- 5. Evaluate baseline vs tuned on the test set ----------
def evaluate(model):
    y_pred = model.predict(X_test)
    return y_pred, {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro"),
        "F1-score (macro)": f1_score(y_test, y_pred, average="macro"),
        "Negative recall": recall_score(y_test, y_pred, labels=["Negative"], average="macro"),
    }

results, preds = {}, {}
for name in baseline:
    baseline[name].fit(X_train, y_train)
    _, results[f"{name} (baseline)"] = evaluate(baseline[name])
    preds[name], results[f"{name} (tuned)"] = evaluate(tuned[name])
    print(f"\n===== {name} (tuned) =====")
    print(classification_report(y_test, preds[name], labels=CLASS_ORDER, digits=3))

comparison = pd.DataFrame(results).round(3)
print("\nBaseline vs tuned (test set):\n", comparison.to_string())

# ---------- 6. Figures ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, y_pred) in zip(axes, preds.items()):
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASS_ORDER)
    ax.set_yticks(range(3), CLASS_ORDER)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{name} (tuned)", loc="left")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "#222222")
fig.tight_layout()
fig.savefig("fig_confusion_matrices_tuned.png", dpi=200)
plt.close(fig)

metrics = ["Accuracy", "F1-score (macro)", "Negative recall"]
labels = list(comparison.columns)
colors = ["#9dc8f7", "#257de0", "#f9b998", "#f47230"]   # light = baseline, dark = tuned
x = np.arange(len(metrics))
w = 0.2
fig, ax = plt.subplots(figsize=(9, 4.5))
for k, (lab, col) in enumerate(zip(labels, colors)):
    vals = comparison.loc[metrics, lab].values
    bars = ax.bar(x + (k - 1.5) * w, vals, w * 0.92, color=col, label=lab)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                ha="center", fontsize=8, color="#222222")
ax.set_xticks(x, metrics)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Score")
ax.set_title("Baseline vs tuned models (test set)", loc="left")
ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.1))
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig_baseline_vs_tuned.png", dpi=200)
plt.close(fig)
# ---------- 7. Time & space measurements of the final models ----------
import pickle
for name, model in tuned.items():
    t0 = time.perf_counter(); model.fit(X_train, y_train); fit_t = time.perf_counter() - t0
    t0 = time.perf_counter(); model.predict(X_test);      pred_t = time.perf_counter() - t0
    clf = model.named_steps["clf"]
    size_kb = len(pickle.dumps(clf)) / 1024
    print(f"{name}: train {fit_t*1000:.1f} ms | predict {pred_t*1000:.1f} ms | model size {size_kb:.1f} KB")
    if hasattr(clf, "estimators_"):
        nodes = [t.tree_.node_count for t in clf.estimators_]
        print(f"  total nodes: {sum(nodes)}, mean nodes per tree: {np.mean(nodes):.1f}")
    else:
        print(f"  parameters: {clf.coef_.size + clf.intercept_.size}, iterations: {clf.n_iter_[0]}")
        # ---------- 8. ROC curves (one-vs-rest) ----------
from sklearn.metrics import roc_curve, auc
from preprocessing import CLASS_COLORS

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, (name, model) in zip(axes, tuned.items()):
    proba = model.predict_proba(X_test)
    classes = list(model.classes_)
    for cls in CLASS_ORDER:
        fpr, tpr, _ = roc_curve(y_test == cls, proba[:, classes.index(cls)])
        ax.plot(fpr, tpr, color=CLASS_COLORS[cls], linewidth=2,
                label=f"{cls} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1, label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_title(f"{name} (tuned)", loc="left")
    ax.legend(frameon=False, loc="lower right")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("True positive rate (recall)")
fig.suptitle("ROC curves on the test set (one-vs-rest)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig("fig_roc_curves.png", dpi=200)
plt.close(fig)