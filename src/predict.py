"""
Load the trained model and classify new text.

Usage:
    python src/predict.py "SHOCKING: secret plan exposed, share before deleted!!!"
"""
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import clean_text  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fake_news_model.joblib"


@lru_cache(maxsize=1)
def load_model(path: str = str(MODEL_PATH)):
    if not Path(path).exists():
        raise FileNotFoundError("Model not found. Run: python src/train.py")
    return joblib.load(path)


def predict(text: str, top_n: int = 6) -> dict:
    """Return label, confidence and the words that drove the decision."""
    model = load_model()
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Please enter some text")
    proba = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    fake_p = float(proba[classes.index("FAKE")])
    label = "FAKE" if fake_p >= 0.5 else "REAL"

    # Explanation: contribution of each word = tf-idf value x model weight
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([cleaned])
    sign = 1 if clf.classes_[1] == "FAKE" else -1
    contrib = x.multiply(clf.coef_[0] * sign).toarray()[0]
    feats = vec.get_feature_names_out()
    nz = np.nonzero(contrib)[0]
    order = nz[np.argsort(-np.abs(contrib[nz]))][:top_n]
    reasons = [{"word": feats[i], "direction": "FAKE" if contrib[i] > 0 else "REAL",
                "weight": round(float(contrib[i]), 3)} for i in order]

    return {"label": label, "fake_probability": round(fake_p, 4),
            "confidence": round(max(fake_p, 1 - fake_p), 4), "reasons": reasons}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    r = predict(" ".join(sys.argv[1:]))
    print(f"Prediction: {r['label']}  (confidence {r['confidence']:.0%})")
    for w in r["reasons"]:
        print(f"  {w['word']:<20} -> {w['direction']}")
