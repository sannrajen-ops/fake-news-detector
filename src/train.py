"""
train.py - Train, compare and save the fake news detection model
================================================================

What this script does, step by step:
    1. Loads the labelled news dataset (REAL / FAKE articles).
    2. Splits it into a training set (80%) and a test set (20%).
       The test set is locked away and only used at the very end, so the
       accuracy we report is on articles the model has NEVER seen.
    3. Compares 4 machine-learning algorithms using 5-fold cross-validation.
    4. Trains the chosen model (Logistic Regression) and evaluates it.
    5. Saves the trained model, the metrics and 3 charts for the report.

Usage:
    python src/train.py                                   # sample dataset
    python src/train.py --data data/WELFake_Dataset.csv   # real dataset
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib                     # saves/loads the trained model to a file
import matplotlib
matplotlib.use("Agg")             # draw charts to files (no screen needed)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Let Python find preprocess.py, which sits in the same folder as this file
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import load_dataset, normalise_labels  # noqa: E402

# Project root folder (one level above src/)
ROOT = Path(__file__).resolve().parent.parent


# ======================================================================
# FUNCTION: make_vectorizer()
# ----------------------------------------------------------------------
# Create the TF-IDF vectorizer, which turns text into numbers.
#
# TF-IDF = Term Frequency x Inverse Document Frequency.
#   - A word that appears often in ONE article gets a higher score (TF).
#   - A word that appears in almost EVERY article (like "the") gets a lower
#     score (IDF), because it doesn't help tell articles apart.
#
# Settings:
#   ngram_range=(1, 2)    use single words AND two-word phrases,
#                         e.g. "secret" and "secret plan"
#   min_df=5              ignore words seen in fewer than 5 articles (too rare to trust)
#   max_df=0.9            ignore words in more than 90% of articles (too common)
#   sublinear_tf=True     use 1 + log(count), so a word repeated 10 times
#                         doesn't count 10x more than a word used once
#   stop_words="english"  drop filler words like "the", "is", "and"
#   max_features=50000    keep at most 50,000 words/phrases
# ======================================================================
def make_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, sublinear_tf=True,
                           stop_words="english", max_features=50000)


# The 4 algorithms we compare. Each is a "recipe" (lambda) that builds a fresh model.
CANDIDATES = {
    # Learns a weight for every word; outputs a probability. Easy to explain.
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, C=1.0),
    # Classic text classifier based on word probabilities. Very fast.
    "Naive Bayes": lambda: MultinomialNB(alpha=0.5),
    # Finds the widest boundary between REAL and FAKE. Strong, but no probability.
    "Linear SVM": lambda: LinearSVC(C=0.5),
    # Learns article by article; often used for streaming news. No probability.
    "Passive Aggressive": lambda: PassiveAggressiveClassifier(max_iter=1000, random_state=42),
}

# The model we deploy. Chosen because it ties for best accuracy AND gives
# (a) a probability score managers can set thresholds on, and
# (b) a word-by-word explanation for every prediction.
DEPLOYED = "Logistic Regression"


# ======================================================================
# FUNCTION: main()
# ----------------------------------------------------------------------
# The main training program. Runs the whole process from start to finish:
#     1. Read the command-line options (which dataset to use).
#     2. Load and clean the data.
#     3. Split it into 80% training and 20% test data.
#     4. Compare 4 algorithms with 5-fold cross-validation.
#     5. Train the chosen model (Logistic Regression) and measure it.
#     6. Save the model, metrics.json and the 3 charts.
# Input : nothing (options come from the command line)
# Output: files in models/ and reports/
# ======================================================================
def main():
    # ---- 1. Read command-line options -------------------------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sample_news.csv"),
                    help="CSV file with a label column and title/text columns")
    ap.add_argument("--label-one-is", default="fake", choices=["fake", "real"],
                    help="what the label 1 means in your dataset")
    args = ap.parse_args()

    # ---- 2. Load and clean the data ---------------------------------------
    df = load_dataset(args.data)
    df["label"] = normalise_labels(df["label"], args.label_one_is)
    print(f"Loaded {len(df)} articles: {df['label'].value_counts().to_dict()}")

    # ---- 3. Split into training (80%) and test (20%) sets ------------------
    # stratify keeps the same REAL/FAKE ratio in both sets.
    # random_state=42 makes the split identical every time (reproducible).
    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    # ---- 4. Compare the 4 algorithms with 5-fold cross-validation ---------
    # Cross-validation splits the TRAINING data into 5 parts, trains on 4 and
    # tests on the 5th, five times over. The average is a fairer score than a
    # single lucky (or unlucky) split.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison = {}
    for name, make in CANDIDATES.items():
        # A Pipeline chains the steps: text -> TF-IDF numbers -> classifier
        pipe = Pipeline([("tfidf", make_vectorizer()), ("clf", make())])
        t0 = time.time()
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)      # train on all the training data
        pred = pipe.predict(X_test)     # predict the unseen test articles
        comparison[name] = {
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_std": round(float(cv_f1.std()), 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
            "train_seconds": round(time.time() - t0, 2),
        }
        print(f"{name:22s} CV F1 {cv_f1.mean():.3f} ± {cv_f1.std():.3f} | test acc "
              f"{comparison[name]['test_accuracy']:.3f}")

    # ---- 5. Train and evaluate the deployed model --------------------------
    model = Pipeline([("tfidf", make_vectorizer()), ("clf", CANDIDATES[DEPLOYED]())])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    # Confusion matrix: rows = actual label, columns = predicted label
    #                predicted REAL   predicted FAKE
    #   actual REAL   correct          false alarm
    #   actual FAKE   missed fake      caught fake
    labels = ["REAL", "FAKE"]
    cm = confusion_matrix(y_test, pred, labels=labels)

    # Key metrics, focused on the FAKE class (what we want to catch):
    #   precision = of the items we flagged as FAKE, how many really were fake?
    #   recall    = of all the truly FAKE items, how many did we catch?
    #   f1        = a single score balancing precision and recall
    metrics = {
        "dataset": Path(args.data).name,
        "n_articles": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "deployed_model": DEPLOYED,
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision_fake": round(precision_score(y_test, pred, pos_label="FAKE"), 4),
        "recall_fake": round(recall_score(y_test, pred, pos_label="FAKE"), 4),
        "f1_fake": round(f1_score(y_test, pred, pos_label="FAKE"), 4),
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        "model_comparison": comparison,
        "report": classification_report(y_test, pred, output_dict=True),
    }

    # ---- 6. Save everything -------------------------------------------------
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "fake_news_model.joblib")   # the trained model
    out = ROOT / "reports"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))  # numbers for the report
    save_figures(model, comparison, cm, labels, out / "figures")      # charts for the report
    print(classification_report(y_test, pred))
    print("Saved model to models/fake_news_model.joblib and results to reports/")


# ======================================================================
# FUNCTION: save_figures(model, comparison, cm, labels, folder)
# ----------------------------------------------------------------------
# Draw the 3 charts used in the README, report and slides.
# ======================================================================
def save_figures(model, comparison, cm, labels, folder):

    # --- Chart 1: model comparison (cross-validated F1 score per algorithm) ---
    names = list(comparison)
    vals = [comparison[n]["cv_f1_mean"] for n in names]
    errs = [comparison[n]["cv_f1_std"] for n in names]   # error bars = variation across folds
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, vals, xerr=errs, color="#4C72B0")
    ax.set_xlim(min(vals) - 0.05, 1.0)
    ax.set_xlabel("Cross-validated F1 score (macro)")
    ax.set_title("Model comparison")
    for i, v in enumerate(vals):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center")   # print the score beside each bar
    fig.tight_layout()
    fig.savefig(folder / "model_comparison.png", dpi=150)
    plt.close(fig)

    # --- Chart 2: confusion matrix (where the model is right and wrong) ---
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    for i in range(2):
        for j in range(2):
            # white text on dark cells, black text on light cells
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- Chart 3: the words that most influence the model ---
    # Logistic Regression learns one weight per word/phrase.
    # A positive weight pushes towards one class and a negative weight towards the other.
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    feats = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]  # positive = pushes towards clf.classes_[1]
    # classes_ are sorted alphabetically (FAKE, REAL), so flip the sign
    # if needed so that "positive = FAKE" in the chart.
    sign = 1 if clf.classes_[1] == "FAKE" else -1
    coefs = coefs * sign
    top_fake = np.argsort(coefs)[-10:]   # 10 strongest FAKE signals
    top_real = np.argsort(coefs)[:10]    # 10 strongest REAL signals
    idx = np.concatenate([top_real, top_fake])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(feats[idx], coefs[idx], color=["#55A868"] * 10 + ["#C44E52"] * 10)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("← signals REAL        signals FAKE →")
    ax.set_title("Words that most influence the prediction")
    fig.tight_layout()
    fig.savefig(folder / "top_words.png", dpi=150)
    plt.close(fig)


# Run main() only when this file is executed directly (not when imported)
if __name__ == "__main__":
    main()
