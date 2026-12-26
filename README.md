# Social Media Sentiment Analysis

A term project for the **COMP 4350 Introduction to Machine Learning** course. The project idea was provided by the lecturer. It focuses on sentiment analysis: classifying social media posts as **positive**, **negative** or **neutral**. The dataset is synthetic and was prepared by me.

The project covers the full machine learning workflow: problem definition, dataset design, preprocessing, algorithm selection, evaluation, hyperparameter tuning and time/space complexity analysis.

<p align="center">
  <img width="700" alt="Baseline vs tuned models" src="https://github.com/user-attachments/assets/56e69732-a874-4cac-be2e-b7caa8c2cd04" />
</p>

## Problem

Given six numerical features extracted from a social media post, predict its sentiment. This is a **supervised, multi-class classification** problem: the label is one of three discrete categories, so regression is not suitable.

| Feature | Description |
|---|---|
| `text_length` | Number of characters in the post |
| `positive_keyword_count` | Number of positive keywords (*great, love, recommend …*) |
| `negative_keyword_count` | Number of negative keywords (*awful, hate, useless …*) |
| `exclamation_count` | Number of exclamation marks *(added feature)* |
| `negation_count` | Number of negation words (*not, never, nobody …*) *(added feature)* |
| `followers_count` | Follower count of the posting user |
| **`sentiment`** | **Label: Positive / Negative / Neutral** |

The given features were text length, presence of keywords and followers count. "Presence of keywords" was split into positive and negative counts, because a single yes/no feature cannot separate positive posts from negative ones. Exclamation count and negation count were added as common sentiment signals.

## Dataset

No suitable dataset was available, so a synthetic dataset of **1,000 English posts** was generated (`random seed = 42`, fully reproducible).

- **Text first, features second:** the raw text of each post is generated from templates, and the features are then **extracted from the text**, as in a real system.
- **Intentionally imbalanced:** Neutral 442 (44.2%), Positive 350 (35.0%), Negative 208 (20.8%), reflecting real social media, where most posts are neutral.
- **Realistic noise:** sarcasm (~10% of negative posts, e.g. *"Oh great, the app crashed again."*), implicit complaints without keywords, mixed and negated sentiment, 4% label noise, 3% missing follower counts and 1% extreme outliers.

<p align="center">
  <img width="480" alt="Class distribution" src="https://github.com/user-attachments/assets/2a970fab-7192-474c-ab49-de1ec69edf5e" />
  <img width="400" alt="Feature correlation matrix" src="https://github.com/user-attachments/assets/aefa1c7b-3c8a-48c2-9e2b-842f78708079" />
</p>

## Preprocessing

All steps are combined with the classifier in a scikit-learn `Pipeline`, so their parameters are learned **only from the training data** (also inside every cross-validation fold). This prevents data leakage.

1. **Stratified 70/30 train/test split** (700 / 300 posts), done before any other step.
2. **Median imputation** for missing `followers_count` values (median ≈ 860, while the mean ≈ 95,500 because of outliers).
3. **log(1 + x) transformation** of `followers_count` (skewness 11.24 → 1.26). Outliers are kept, not removed.
4. **Standardization** of all features with `StandardScaler`.

## Models

| Model | Why it was chosen |
|---|---|
| **Logistic Regression** (multinomial) | Simple, interpretable linear baseline; keyword counts relate almost linearly to sentiment |
| **Random Forest** | Captures non-linear interactions (e.g. a long post without keywords is usually a complaint, a short one is neutral); robust to outliers and label noise |

Both models were evaluated with 5-fold stratified cross-validation and tuned with `GridSearchCV`, optimizing **macro-F1** (chosen over accuracy because of the class imbalance). Naive Bayes, KNN, SVM and Gradient Boosting were considered; Gradient Boosting was also tested and did not improve the results.

## Results

Test set (300 posts), tuned models:

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.850 | **0.883** |
| Macro precision | 0.844 | **0.892** |
| Macro recall | 0.816 | **0.849** |
| **Macro-F1** | 0.826 | **0.863** |
| Negative recall | 0.645 | 0.677 |
| Training time | **≈ 10 ms** | ≈ 150 ms |
| Model size | **≈ 1 KB** | ≈ 430 KB |

**The tuned Random Forest was selected as the final model.**

<p align="center">
  <img width="800" alt="Confusion matrices of the tuned models" src="https://github.com/user-attachments/assets/cd755b6f-4657-4051-b7e1-fa67a874bc06" />
</p>

<p align="center">
  <img width="800" alt="ROC curves of the tuned models" src="https://github.com/user-attachments/assets/2d48bd52-2b6f-4f79-a914-61ec14357ef4" />
</p>

<p align="center">
  <img width="560" alt="Random Forest feature importance" src="https://github.com/user-attachments/assets/8fcb2ea4-8760-44fa-895b-557a144cfbe0" />
</p>

### Key findings

- **Random Forest wins every quality metric.** Logistic Regression barely changed across all values of C, so the gap comes from the model structure, not from tuning.
- **Tuning removed overfitting.** The baseline Random Forest had a training F1 of 1.000 vs. a CV F1 of 0.838. Limiting `max_depth` to 5 closed the gap (0.875 vs. 0.858) and reduced the model size by about 80%.
- **Class weighting is a trade-off.** `class_weight='balanced'` raised Negative recall (0.68 → 0.73) but dropped Negative precision (0.93 → 0.76), so it was not selected.
- **Negative is the hardest class.** Most remaining errors are sarcastic posts that contain positive keywords, which keyword-count features cannot detect.

## Time and space complexity

| | Logistic Regression | Random Forest |
|---|---|---|
| Training | O(I · n · d · K) | O(T · m · n log n) |
| Prediction (per sample) | O(d · K) | O(T · D) |
| Model size | O(d · K) | O(T · 2^D) |

*n = samples, d = features, K = classes, I = iterations, T = trees, m = features per split, D = max depth*

## How to run

The whole project is a single notebook. It generates the dataset, saves it as Excel and runs every step.

1. Open `Social_Media_Sentiment_Analysis.ipynb` in [Google Colab](https://colab.research.google.com/) (**File → Upload notebook**).
2. Run **Runtime → Run all** (about 2–3 minutes; most of it is the Random Forest grid search).

To run locally:

```bash
pip install numpy pandas scikit-learn matplotlib openpyxl jupyter
jupyter notebook Social_Media_Sentiment_Analysis.ipynb
```

## Repository contents

| File | Description |
|---|---|
| `Social_Media_Sentiment_Analysis.ipynb` | Full code: dataset generation, EDA, preprocessing, models, tuning, evaluation |
| `social_media_sentiment_dataset.xlsx` | Generated dataset (sheets: *Dataset*, *Data Dictionary*) |
| `23070001057_dilanisik_termproject.pdf` | Project report |

## Limitations and future work

- The dataset is synthetic and template-based; results on real social media data would likely be lower.
- Keyword and character counts cannot capture meaning, so sarcasm is not detected.
- Future work: testing on a real labeled dataset, using text representations such as TF-IDF or transformer models (e.g. BERT), and adjusting the decision threshold of the Negative class.

## Tech stack

Python · NumPy · pandas · scikit-learn · matplotlib · openpyxl · Google Colab
