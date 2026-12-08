"""
predict.py - Use the trained model to check new news text
=========================================================

Loads the saved model (models/fake_news_model.joblib) and classifies any text
as REAL or FAKE, with a confidence score and the words that drove the decision.

Usage from the command line:
    python src/predict.py "SHOCKING: secret plan exposed, share before deleted!!!"

Usage from other Python code (the web app does this):
    from predict import predict
    result = predict("some news text")
"""
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

# Let Python find preprocess.py in the same folder
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import clean_text  # noqa: E402

# Where train.py saved the model
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fake_news_model.joblib"


# ======================================================================
# FUNCTION: load_model(path)
# ----------------------------------------------------------------------
# Load the trained model file. Raises a helpful error if it's missing.
# ======================================================================
@lru_cache(maxsize=1)   # load the model from disk only once, then reuse it (faster)
def load_model(path: str = str(MODEL_PATH)):
    if not Path(path).exists():
        raise FileNotFoundError("Model not found. Run: python src/train.py")
    return joblib.load(path)


# ======================================================================
# FUNCTION: predict(text, top_n)
# ----------------------------------------------------------------------
# Classify one piece of news text.
#
# Returns a dictionary like:
#     {
#       "label": "FAKE",               # the verdict
#       "fake_probability": 0.905,     # 0 = surely real, 1 = surely fake
#       "confidence": 0.905,           # how sure the model is of its verdict
#       "reasons": [                   # words that influenced the decision
#           {"word": "forward", "direction": "FAKE", "weight": 0.21}, ...
#       ]
#     }
# ======================================================================
def predict(text: str, top_n: int = 6) -> dict:
    model = load_model()

    # Clean the text the SAME way as during training (very important!)
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Please enter some text")

    # Ask the model for probabilities, e.g. [0.9 for FAKE, 0.1 for REAL]
    proba = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    fake_p = float(proba[classes.index("FAKE")])
    label = "FAKE" if fake_p >= 0.5 else "REAL"   # 50% is the decision line

    # ----- Explanation: why did the model decide this? -----
    # The pipeline has two steps: "tfidf" (text -> numbers) and "clf" (the classifier).
    # Each word's contribution = its TF-IDF value in THIS text x the weight the
    # model learned for that word. Bigger contribution = more influence.
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([cleaned])                       # TF-IDF values for this text
    sign = 1 if clf.classes_[1] == "FAKE" else -1      # make positive = FAKE
    contrib = x.multiply(clf.coef_[0] * sign).toarray()[0]
    feats = vec.get_feature_names_out()                # the word/phrase for each column
    nz = np.nonzero(contrib)[0]                        # only words present in the text
    order = nz[np.argsort(-np.abs(contrib[nz]))][:top_n]   # strongest influence first
    reasons = [{"word": feats[i], "direction": "FAKE" if contrib[i] > 0 else "REAL",
                "weight": round(float(contrib[i]), 3)} for i in order]

    return {"label": label, "fake_probability": round(fake_p, 4),
            "confidence": round(max(fake_p, 1 - fake_p), 4), "reasons": reasons}


# Command-line use: python src/predict.py "your text"
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)       # no text given: show the usage instructions
        sys.exit(1)
    r = predict(" ".join(sys.argv[1:]))
    print(f"Prediction: {r['label']}  (confidence {r['confidence']:.0%})")
    for w in r["reasons"]:
        print(f"  {w['word']:<20} -> {w['direction']}")
