import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from preprocess import clean_text, normalise_labels  # noqa: E402
from predict import predict  # noqa: E402


def test_clean_text_removes_urls_and_punctuation():
    assert clean_text("Visit https://x.com NOW!!") == "visit now!!"


def test_normalise_labels():
    import pandas as pd
    out = normalise_labels(pd.Series(["real", "FAKE", 1, 0]), label_one_is="fake")
    assert list(out) == ["REAL", "FAKE", "FAKE", "REAL"]


def test_predict_obvious_fake():
    r = predict("SHOCKING secret cover-up EXPOSED, share before it gets deleted!!! wake up people")
    assert r["label"] == "FAKE"
    assert 0 <= r["fake_probability"] <= 1


def test_predict_obvious_real():
    r = predict("The Reserve Bank of India said on Friday that inflation changed by 2 percent, "
                "according to an official statement released in Mumbai.")
    assert r["label"] == "REAL"


def test_predict_empty_raises():
    with pytest.raises(ValueError):
        predict("   ")


def test_api():
    from app import app
    client = app.test_client()
    assert client.get("/").status_code == 200
    res = client.post("/api/predict", json={"text": "BREAKING secret plan EXPOSED!!!"})
    assert res.status_code == 200 and res.get_json()["label"] in ("REAL", "FAKE")
    assert client.post("/api/predict", json={"text": ""}).status_code == 400
