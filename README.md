# kaggle-spam-ham

Email spam/ham classification using a bag-of-words + SVM pipeline. Submitted to the Kaggle competition **[CS189 HW1 Spam Spring 2024](https://www.kaggle.com/competitions/cs189-hw1-spam-spring-2024)**, an adaptation of the classical Berkeley CS189 Machine Learning problem set.

## Competition context

The dataset is the canonical SpamAssassin-style corpus: raw email bodies labeled as `spam` or `ham`. Public leaderboard is scored on classification accuracy against a held-out test set; the private split (final standing) is only revealed after submissions close. The competition page exists to give students a real-world feedback loop instead of grading a static notebook.

## Approach

Two complementary notebooks, both ending in an SVM classifier:

1. **`spam_ham_detector_npz-v3.ipynb`** — Operates on pre-extracted feature vectors (`spam-data.npz`). Skips text preprocessing and goes straight to model selection and hyperparameter search.
2. **`spam_ham_detector-feature_engineering-v3.ipynb`** — Builds the feature pipeline end-to-end from raw `ham/` and `spam/` emails:
   - Tokenization (word + n-gram)
   - Vocabulary construction with `min_df` / `max_df` / `max_features` filters
   - TF-IDF weighting (down-weights common tokens)
   - Train/validation split with leakage controls
   - Linear and RBF kernel SVMs, with `C` and `gamma` searched on a held-out fold

## Submissions in this repo

| File | Notebook | Model |
|---|---|---|
| `submission_npz_tuned_rbf_C78.53_2026-05-03-18-06.csv` | npz | RBF SVM, C=78.53 |
| `submission_raw_tuned_rbf_C13.15_2026-05-03-17-41.csv` | feature engineering | RBF SVM, C=13.15 |
| `submission_tuned_2026-05-03-13-41.csv` | npz | tuned baseline |

## Reproducing

The raw `ham/`, `spam/`, and `test/` directories plus `spam-data.npz` are gitignored due to size. Download them from the [competition data tab](https://www.kaggle.com/competitions/cs189-hw1-spam-spring-2024/data) and place them at the repo root:

```
HW1/
  ham/       # 2,500 ham emails
  spam/      # 1,200 spam emails
  test/      # 1,000 unlabeled test emails
  spam-data.npz   # pre-extracted features
```

Then run either notebook end-to-end. Predictions are written as a Kaggle-format submission CSV (`Id,Category`).

## Key takeaways

- TF-IDF + RBF SVM consistently beat count features + linear SVM on this dataset.
- The npz pipeline trains in seconds and is a strong baseline; the raw pipeline only catches up after careful vocabulary filtering and `C` tuning.
- Public/private leaderboard gap was small (well-calibrated CV), suggesting the validation split didn't leak.

## Stack

`scikit-learn`, `numpy`, `pandas`, `jupyter`.
