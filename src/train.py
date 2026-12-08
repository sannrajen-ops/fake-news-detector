"""
Train and compare models, then save the deployed model and evaluation outputs.

Usage:
    python src/train.py                              # uses data/sample_news.csv
    python src/train.py --data data/WELFake_Dataset.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import load_dataset, normalise_labels  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def make_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, sublinear_tf=True,
                           stop_words="english", max_features=50000)


CANDIDATES = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, C=1.0),
    "Naive Bayes": lambda: MultinomialNB(alpha=0.5),
    "Linear SVM": lambda: LinearSVC(C=0.5),
    "Passive Aggressive": lambda: PassiveAggressiveClassifier(max_iter=1000, random_state=42),
}
DEPLOYED = "Logistic Regression"  # chosen for explainability + calibrated probabilities


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sample_news.csv"))
    ap.add_argument("--label-one-is", default="fake", choices=["fake", "real"])
    args = ap.parse_args()

    df = load_dataset(args.data)
    df["label"] = normalise_labels(df["label"], args.label_one_is)
    print(f"Loaded {len(df)} articles: {df['label'].value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison = {}
    for name, make in CANDIDATES.items():
        pipe = Pipeline([("tfidf", make_vectorizer()), ("clf", make())])
        t0 = time.time()
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        comparison[name] = {
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_std": round(float(cv_f1.std()), 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
            "train_seconds": round(time.time() - t0, 2),
        }
        print(f"{name:22s} CV F1 {cv_f1.mean():.3f} ± {cv_f1.std():.3f} | test acc "
              f"{comparison[name]['test_accuracy']:.3f}")

    # Deployed model
    model = Pipeline([("tfidf", make_vectorizer()), ("clf", CANDIDATES[DEPLOYED]())])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    labels = ["REAL", "FAKE"]
    cm = confusion_matrix(y_test, pred, labels=labels)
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

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "fake_news_model.joblib")
    out = ROOT / "reports"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_figures(model, comparison, cm, labels, out / "figures")
    print(classification_report(y_test, pred))
    print("Saved model to models/fake_news_model.joblib and results to reports/")


def save_figures(model, comparison, cm, labels, folder):
    # 1. Model comparison
    names = list(comparison)
    vals = [comparison[n]["cv_f1_mean"] for n in names]
    errs = [comparison[n]["cv_f1_std"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, vals, xerr=errs, color="#4C72B0")
    ax.set_xlim(min(vals) - 0.05, 1.0)
    ax.set_xlabel("Cross-validated F1 score (macro)")
    ax.set_title("Model comparison")
    for i, v in enumerate(vals):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center")
    fig.tight_layout()
    fig.savefig(folder / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrix
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Most influential words
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    feats = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]  # positive = pushes towards classes_[1]
    sign = 1 if clf.classes_[1] == "FAKE" else -1
    coefs = coefs * sign
    top_fake = np.argsort(coefs)[-10:]
    top_real = np.argsort(coefs)[:10]
    idx = np.concatenate([top_real, top_fake])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(feats[idx], coefs[idx], color=["#55A868"] * 10 + ["#C44E52"] * 10)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("← signals REAL        signals FAKE →")
    ax.set_title("Words that most influence the prediction")
    fig.tight_layout()
    fig.savefig(folder / "top_words.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
