import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

from preprocessing import (load_data, split_data, build_preprocessor,
                           RANDOM_STATE, CLASS_ORDER)

# ---------- 1. Data ----------
df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

# ---------- 2. Models (default hyperparameters = baseline) ----------
# Each model is a Pipeline: preprocessing + classifier.
# This guarantees the preprocessing is fit only on training data,
# also inside every cross-validation fold.
models = {
    "Logistic Regression": Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("prep", build_preprocessor()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ]),
}

# ---------- 3. 5-fold cross-validation on the training set ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("5-fold cross-validation on training set (mean ± std)")
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv,
                            scoring=["accuracy", "f1_macro"])
    print(f"  {name:20s} accuracy = {scores['test_accuracy'].mean():.3f} ± "
          f"{scores['test_accuracy'].std():.3f} | macro-F1 = "
          f"{scores['test_f1_macro'].mean():.3f} ± {scores['test_f1_macro'].std():.3f}")

# ---------- 4. Train on full training set, evaluate on test set ----------
results = {}
predictions = {}
for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0

    predictions[name] = y_pred
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro"),
        "F1-score (macro)": f1_score(y_test, y_pred, average="macro"),
        "Training time (ms)": train_time * 1000,
        "Prediction time (ms)": predict_time * 1000,
    }
    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, labels=CLASS_ORDER, digits=3))

results_df = pd.DataFrame(results).round(3)
print("\nTest set comparison:\n", results_df)

# ---------- 5. Model interpretation ----------
feature_names = [n.split("__")[1] for n in
                 models["Random Forest"].named_steps["prep"].get_feature_names_out()]

rf = models["Random Forest"].named_steps["clf"]
importance = pd.Series(rf.feature_importances_, index=feature_names).sort_values()
print("\nRandom Forest feature importance:\n", importance.sort_values(ascending=False).round(3))

lr = models["Logistic Regression"].named_steps["clf"]
coefs = pd.DataFrame(lr.coef_, index=lr.classes_, columns=feature_names).round(2)
print("\nLogistic Regression coefficients (standardized features):\n", coefs.T)

# ---------- 6. Figures ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASS_ORDER)
    ax.set_yticks(range(3), CLASS_ORDER)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{name} (baseline)", loc="left")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "#222222")
fig.tight_layout()
fig.savefig("fig_confusion_matrices_baseline.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(importance.index, importance.values, color="#257de0", height=0.6)
for i, v in enumerate(importance.values):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", color="#222222")
ax.set_xlabel("Mean decrease in impurity")
ax.set_title("Random Forest feature importance", loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig_feature_importance.png", dpi=200)
plt.close(fig)

# ---------- 7. Logistic Regression coefficient plot ----------
from preprocessing import CLASS_COLORS

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
order = coefs.loc["Positive"].sort_values().index          # same feature order in all panels
for ax, cls in zip(axes, CLASS_ORDER):
    values = coefs.loc[cls, order]
    ax.barh(order, values, color=CLASS_COLORS[cls], height=0.6)
    ax.axvline(0, color="#444444", linewidth=0.8)
    for i, v in enumerate(values):
        ax.text(v + (0.05 if v >= 0 else -0.05), i, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right", color="#222222", fontsize=9)
    lim = np.abs(coefs.values).max() * 1.3
    ax.set_xlim(-lim, lim)
    ax.set_title(f"Class: {cls}", loc="left")
    ax.set_xlabel("Coefficient (standardized features)")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle("Logistic Regression coefficients per class", x=0.01, ha="left")
fig.tight_layout()
fig.savefig("fig_lr_coefficients.png", dpi=200)
plt.close(fig)