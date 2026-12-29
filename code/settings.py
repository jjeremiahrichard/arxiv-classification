"""Paths and fixed choices shared by the six scripts."""

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


# Section 1: Locate the project folders

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


# Section 2: Set categories, seed, and collection dates

CATEGORIES = ["cs.CL", "cs.CV", "cs.RO", "cs.CR"]

SEED = 304

START = "202607010000"
END = "202608312359"


# Section 3: Create missing folders

for folder in [RAW, CLEAN, LOGS, RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)


# Section 4: Define model names and word rules

MODELS = [
    "Logistic regression",
    "Classification tree",
    "Random forest",
    "Boosted trees",
    "Neural network",
]

# Keep the existing token rule so the model features stay consistent.
TOKEN_PATTERN = r"\b[^\W\d_]{2,}\b"

STOP_WORDS = "english"


# Section 5: Learn TF-IDF features from training papers

def fit_tfidf(train_text):
    fitted = TfidfVectorizer(
        lowercase=True,
        stop_words=STOP_WORDS,
        token_pattern=TOKEN_PATTERN,
        min_df=3,
        max_df=0.7,
        max_features=3500,
    )

    matrix = fitted.fit_transform(train_text)

    return matrix, fitted


# Section 6: Apply the learned features to other papers

def apply_tfidf(fitted, new_text):
    return fitted.transform(new_text)