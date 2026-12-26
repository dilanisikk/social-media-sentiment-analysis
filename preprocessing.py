import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DATA_FILE = "social_media_sentiment_dataset.xlsx"
RANDOM_STATE = 42
TEST_SIZE = 0.30

COUNT_FEATURES = ["text_length", "positive_keyword_count", "negative_keyword_count",
                  "exclamation_count", "negation_count"]
SKEWED_FEATURES = ["followers_count"]
FEATURES = COUNT_FEATURES + SKEWED_FEATURES
LABEL = "sentiment"
CLASS_ORDER = ["Neutral", "Positive", "Negative"]
CLASS_COLORS = {"Neutral": "#257de0", "Positive": "#f47230", "Negative": "#00b894"}


# ---------- 1. Load ----------
def load_data(path=DATA_FILE):
    df = pd.read_excel(path, sheet_name="Dataset")
    # post_id and post_text are not model inputs
    return df.drop(columns=["post_id", "post_text"])


# ---------- 2. Stratified train / test split ----------
def split_data(df):
    X = df[FEATURES]
    y = df[LABEL]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


# ---------- 3. Preprocessing pipeline ----------
def build_preprocessor():
    # followers_count: fill missing with median -> log(1+x) -> standardize
    skewed_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    # count features: no missing values, just standardize
    count_pipe = Pipeline([("scale", StandardScaler())])

    return ColumnTransformer([
        ("skewed", skewed_pipe, SKEWED_FEATURES),
        ("counts", count_pipe, COUNT_FEATURES),
    ])


# ---------- 4. Exploratory analysis + figures for the report ----------
def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#444444")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_class_distribution(df):
    counts = df[LABEL].value_counts().reindex(CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, width=0.55,
                  color=[CLASS_COLORS[c] for c in counts.index])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 8,
                f"{v} ({v / len(df):.1%})", ha="center", color="#222222")
    ax.set_ylabel("Number of posts")
    ax.set_title("Class distribution of the sentiment label", loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig("fig_class_distribution.png", dpi=200)
    plt.close(fig)


def plot_followers(df):
    f = df["followers_count"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(f, bins=50, color="#257de0", edgecolor="white")
    axes[0].set_title("followers_count (raw)", loc="left")
    axes[0].set_xlabel("Followers")
    axes[1].hist(np.log1p(f), bins=40, color="#257de0", edgecolor="white")
    axes[1].set_title("log(1 + followers_count)", loc="left")
    axes[1].set_xlabel("log(1 + followers)")
    for ax in axes:
        ax.set_ylabel("Number of posts")
        style(ax)
    fig.tight_layout()
    fig.savefig("fig_followers_log_transform.png", dpi=200)
    plt.close(fig)


def plot_correlation(df):
    tmp = df[FEATURES].copy()
    tmp["followers_count"] = np.log1p(tmp["followers_count"])
    corr = tmp.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.6 else "#222222", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Feature correlation (followers log-transformed)", loc="left")
    fig.tight_layout()
    fig.savefig("fig_correlation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    df = load_data()

    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isna().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nClass distribution:\n", df[LABEL].value_counts(normalize=True).round(3))
    print("\nDescriptive statistics:\n", df[FEATURES].describe().round(2).T)
    print("\nFeature means per class:\n",
          df.groupby(LABEL)[FEATURES].mean().round(2).reindex(CLASS_ORDER).T)

    q1, q3 = df["followers_count"].quantile([0.25, 0.75])
    n_out = (df["followers_count"] > q3 + 1.5 * (q3 - q1)).sum()
    print(f"\nfollowers_count IQR outliers: {n_out}")
    print(f"followers_count skewness raw: {df['followers_count'].skew():.2f}, "
          f"after log: {np.log1p(df['followers_count']).skew():.2f}")

    plot_class_distribution(df)
    plot_followers(df)
    plot_correlation(df)

    X_train, X_test, y_train, y_test = split_data(df)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print("Train class ratio:", y_train.value_counts(normalize=True).round(3).to_dict())
    print("Test  class ratio:", y_test.value_counts(normalize=True).round(3).to_dict())

    preprocessor = build_preprocessor()
    X_train_p = preprocessor.fit_transform(X_train)   # fit ONLY on training data
    X_test_p = preprocessor.transform(X_test)
    cols = preprocessor.get_feature_names_out()
    print("\nProcessed training data (mean ~0, std ~1):\n",
          pd.DataFrame(X_train_p, columns=cols).describe().round(2).T[["mean", "std", "min", "max"]])
    print("Missing values after preprocessing:", int(np.isnan(X_test_p).sum()))
