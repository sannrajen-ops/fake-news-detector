"""
test_model.py - Automated tests for the Fake News Detector
==========================================================

These tests check that each part of the project works. Run them with:
    pytest -q

If all 6 pass, the cleaning, the model, error handling and the web API all work.
Run them again after any change to the code or after retraining.
"""
import sys
from pathlib import Path

import pytest

# Let the tests import code from src/ and app/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from preprocess import clean_text, normalise_labels  # noqa: E402
from predict import predict  # noqa: E402


# ======================================================================
# FUNCTION: test_clean_text_removes_urls_and_punctuation()
# ----------------------------------------------------------------------
# Links and punctuation are removed, text is lowercased, '!' is kept.
# ======================================================================
def test_clean_text_removes_urls_and_punctuation():
    assert clean_text("Visit https://x.com NOW!!") == "visit now!!"


# ======================================================================
# FUNCTION: test_normalise_labels()
# ----------------------------------------------------------------------
# Different label styles (words, 1/0) all become REAL/FAKE.
# ======================================================================
def test_normalise_labels():
    import pandas as pd
    out = normalise_labels(pd.Series(["real", "FAKE", 1, 0]), label_one_is="fake")
    assert list(out) == ["REAL", "FAKE", "FAKE", "REAL"]


# ======================================================================
# FUNCTION: test_predict_obvious_fake()
# ----------------------------------------------------------------------
# A typical sensational viral message should be flagged as FAKE.
# ======================================================================
def test_predict_obvious_fake():
    r = predict("SHOCKING secret cover-up EXPOSED, share before it gets deleted!!! wake up people")
    assert r["label"] == "FAKE"
    assert 0 <= r["fake_probability"] <= 1   # a probability must be between 0 and 1


# ======================================================================
# FUNCTION: test_predict_obvious_real()
# ----------------------------------------------------------------------
# A typical attributed, factual news report should be classed as REAL.
# ======================================================================
def test_predict_obvious_real():
    r = predict("The Reserve Bank of India said on Friday that inflation changed by 2 percent, "
                "according to an official statement released in Mumbai.")
    assert r["label"] == "REAL"


# ======================================================================
# FUNCTION: test_predict_empty_raises()
# ----------------------------------------------------------------------
# Empty input should give a clear error instead of a meaningless prediction.
# ======================================================================
def test_predict_empty_raises():
    with pytest.raises(ValueError):
        predict("   ")


# ======================================================================
# FUNCTION: test_api()
# ----------------------------------------------------------------------
# The web page loads, the API returns a verdict, and empty input returns error 400.
# ======================================================================
def test_api():
    from app import app
    client = app.test_client()                      # a fake browser for testing
    assert client.get("/").status_code == 200       # home page loads
    res = client.post("/api/predict", json={"text": "BREAKING secret plan EXPOSED!!!"})
    assert res.status_code == 200 and res.get_json()["label"] in ("REAL", "FAKE")
    assert client.post("/api/predict", json={"text": ""}).status_code == 400
