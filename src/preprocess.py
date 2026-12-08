"""Text cleaning and dataset loading."""
import re

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_ALPHA_RE = re.compile(r"[^a-z0-9!\s]")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, remove URLs and punctuation (keeps '!' - a useful fake-news signal)."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV with a 'label' column and 'text' and/or 'title' columns.

    Labels may be REAL/FAKE, real/fake, or 1/0 (1 = FAKE, as in the WELFake dataset;
    use --label-one-is real in train.py if your dataset is the other way round).
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "label" not in cols:
        raise ValueError("CSV must contain a 'label' column")
    title = df[cols["title"]].fillna("") if "title" in cols else ""
    text = df[cols["text"]].fillna("") if "text" in cols else ""
    df = pd.DataFrame({"content": (title + " " + text), "label": df[cols["label"]]})
    df["content"] = df["content"].map(clean_text)
    df = df[df["content"].str.len() > 0].drop_duplicates("content")
    return df.reset_index(drop=True)


def normalise_labels(series: pd.Series, label_one_is: str = "fake") -> pd.Series:
    """Return labels as 'REAL' / 'FAKE' strings."""
    def conv(v):
        s = str(v).strip().lower()
        if s in ("real", "true"):
            return "REAL"
        if s in ("fake", "false"):
            return "FAKE"
        if s in ("1", "0"):
            one = label_one_is.upper()
            zero = "REAL" if one == "FAKE" else "FAKE"
            return one if s == "1" else zero
        raise ValueError(f"Unknown label: {v}")
    return series.map(conv)
