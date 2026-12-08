"""
preprocess.py - Text cleaning and dataset loading
=================================================

This module prepares raw news text before the AI model sees it.

Why this matters: a machine-learning model cannot read words the way a human
does. It only sees patterns. If "BREAKING", "Breaking" and "breaking" were
treated as three different words, the model would learn three weak signals
instead of one strong one. Cleaning the text makes the patterns consistent.

Functions in this file:
    clean_text()        -> cleans one piece of text
    load_dataset()      -> reads a CSV file of labelled news articles
    normalise_labels()  -> converts labels like 1/0 or real/fake into REAL/FAKE
"""
import re

import pandas as pd

# ---------------------------------------------------------------------------
# Regular expressions (text patterns), compiled once so they run faster.
# ---------------------------------------------------------------------------
# Matches web links such as https://example.com or www.example.com
URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Matches any character that is NOT a lowercase letter, a digit, "!" or a space.
# We keep "!" on purpose: fake news often uses lots of exclamation marks!!!
NON_ALPHA_RE = re.compile(r"[^a-z0-9!\s]")
# Matches one or more spaces/tabs/new lines, so we can squash them into one space.
SPACE_RE = re.compile(r"\s+")


# ======================================================================
# FUNCTION: clean_text(text)
# ----------------------------------------------------------------------
# Clean a piece of news text so the model sees consistent words.
#
# Steps:
#     1. Convert everything to lowercase ("SHOCKING" -> "shocking").
#     2. Remove web links (they are different in every article and add noise).
#     3. Replace punctuation and symbols with spaces (but keep "!").
#     4. Collapse repeated spaces into a single space and trim the ends.
#
# Example:
#     >>> clean_text("Visit https://x.com NOW!!")
#     'visit now!!'
# ======================================================================
def clean_text(text: str) -> str:
    text = str(text).lower()            # step 1: lowercase
    text = URL_RE.sub(" ", text)        # step 2: remove links
    text = NON_ALPHA_RE.sub(" ", text)  # step 3: remove punctuation (keep "!")
    return SPACE_RE.sub(" ", text).strip()  # step 4: tidy spaces


# ======================================================================
# FUNCTION: load_dataset(path)
# ----------------------------------------------------------------------
# Load a CSV file of labelled news articles and return a clean table.
#
# The CSV must have:
#     - a 'label' column (REAL/FAKE, real/fake, or 1/0), and
#     - a 'title' column and/or a 'text' column.
#
# Column names are matched without caring about capital letters, so
# 'Title', 'TEXT' and 'Label' also work. This lets the same code read the
# project's sample data AND public datasets such as WELFake or ISOT.
#
# Returns a table with two columns:
#     content -> title + text, cleaned
#     label   -> the original label (converted later by normalise_labels)
# ======================================================================
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Map lowercase column names to the real names, e.g. {"title": "Title"}
    cols = {c.lower(): c for c in df.columns}
    if "label" not in cols:
        raise ValueError("CSV must contain a 'label' column")

    # Use the title and/or text if they exist; fill empty cells with ""
    title = df[cols["title"]].fillna("") if "title" in cols else ""
    text = df[cols["text"]].fillna("") if "text" in cols else ""

    # Combine headline and body: headlines carry strong signals
    # (e.g. "SHOCKING", "BREAKING"), so we use both.
    df = pd.DataFrame({"content": (title + " " + text), "label": df[cols["label"]]})
    df["content"] = df["content"].map(clean_text)

    # Remove empty rows and exact duplicates. Duplicates would let the same
    # article appear in both training and testing, which inflates accuracy.
    df = df[df["content"].str.len() > 0].drop_duplicates("content")
    return df.reset_index(drop=True)


# ======================================================================
# FUNCTION: normalise_labels(series, label_one_is)
# ----------------------------------------------------------------------
# Convert any label style into the two words 'REAL' and 'FAKE'.
#
# Different datasets store labels differently:
#     - "REAL"/"FAKE" or "real"/"fake"  (our sample data)
#     - "true"/"false"
#     - 1/0  (WELFake uses 1 = fake; some datasets use 1 = real)
#
# label_one_is tells us what "1" means in your dataset ("fake" or "real").
# ======================================================================
def normalise_labels(series: pd.Series, label_one_is: str = "fake") -> pd.Series:
    # ======================================================================
    # FUNCTION: conv(v)   (helper used only inside normalise_labels)
    # ----------------------------------------------------------------------
    # Converts ONE label value into "REAL" or "FAKE".
    # Input : v -> a single label, e.g. "real", "FAKE", "true", 1 or 0
    # Output: "REAL" or "FAKE"
    # Raises an error for anything it doesn't recognise, so bad data is caught early.
    # ======================================================================
    def conv(v):
        s = str(v).strip().lower()
        if s in ("real", "true"):
            return "REAL"
        if s in ("fake", "false"):
            return "FAKE"
        if s in ("1", "0"):
            one = label_one_is.upper()                 # what "1" means
            zero = "REAL" if one == "FAKE" else "FAKE"  # "0" is the opposite
            return one if s == "1" else zero
        raise ValueError(f"Unknown label: {v}")
    return series.map(conv)
