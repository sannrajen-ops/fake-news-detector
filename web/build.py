"""
Build the self-contained browser demo (docs/index.html) from the trained model.

Run after training:  python src/train.py && python web/build.py
The page runs the same TF-IDF + Logistic Regression model entirely in the browser,
so it can be hosted for free on GitHub Pages (Settings -> Pages -> main branch, /docs).
"""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent.parent


# ======================================================================
# FUNCTION: export_model()
# ----------------------------------------------------------------------
# Reads the trained Python model and pulls out the numbers the browser needs.
# For every word/phrase the model knows, it saves:
#     idf    -> how rare/important the word is (from TF-IDF)
#     weight -> how strongly the word pushes towards FAKE (+) or REAL (-)
# Also saves the intercept (starting score) and the stop-word list.
# Output: a dictionary that becomes web/model.json
# ======================================================================
def export_model():
    model = joblib.load(ROOT / "models" / "fake_news_model.joblib")
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    sign = 1 if clf.classes_[1] == "FAKE" else -1  # make positive weight = FAKE
    terms = {t: [round(float(vec.idf_[i]), 5), round(float(clf.coef_[0][i] * sign), 5)]
             for i, t in enumerate(vec.get_feature_names_out())}
    return {"terms": terms, "intercept": float(clf.intercept_[0] * sign), "stop": sorted(ENGLISH_STOP_WORDS)}


# ======================================================================
# FUNCTION: main()
# ----------------------------------------------------------------------
# Builds the live demo web page (docs/index.html):
#     1. Exports the model numbers (export_model) to web/model.json.
#     2. Reads the page design (web/template.html) and the browser
#        predictor code (web/predictor.js).
#     3. Pastes the model and predictor into the page, making ONE
#        self-contained file that works offline and on GitHub Pages.
# Output: docs/index.html
# ======================================================================
def main():
    m = export_model()
    (ROOT / "web" / "model.json").write_text(json.dumps(m, separators=(",", ":")))
    html = (ROOT / "web" / "template.html").read_text(encoding="utf-8")
    predictor = (ROOT / "web" / "predictor.js").read_text(encoding="utf-8")
    html = (html.replace("__MODEL__", json.dumps(m, separators=(",", ":")))
                .replace("__PREDICTOR__", predictor)
                .replace("__VOCAB__", f"{len(m['terms']):,}"))
    out = ROOT / "docs" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
