"""Refit the selected IEMS 304 baseline from authorized, local splits."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def read_table(root, name):
    frame = pd.read_csv(root / name, dtype={"paper_id": str}).set_index("paper_id")
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"Duplicate or missing paper IDs in {name}")
    return frame


def documents(frame):
    return frame.title + " " + frame.abstract


def evaluate(root):
    papers = read_table(root, "data/clean/collected.csv")
    external = read_table(root, "data/clean/external.csv")
    split = read_table(root, "results/split.csv")
    folds = read_table(root, "results/folds.csv")
    if set(split.index) != set(papers.index) or not papers.index.intersection(external.index).empty:
        raise ValueError("Split IDs do not match or external IDs overlap")
    if set(split.split) != {"train", "test"} or split.split.isna().any():
        raise ValueError("Unexpected split labels")
    if set(folds.index) != set(split.index[split.split == "train"]):
        raise ValueError("Fold membership differs from the training partition")
    train = papers.loc[folds.index]
    test = papers.loc[split.index[split.split == "test"]]
    if (len(train), len(test), len(external)) != (5817, 1454, 871):
        raise ValueError("Expected the original three evaluation partitions")

    features = TfidfVectorizer(stop_words="english", token_pattern=r"\b[^\W\d_]{2,}\b",
                               min_df=3, max_df=0.7, max_features=3500)
    model = LogisticRegression(C=1, solver="lbfgs", max_iter=1500)
    model.fit(features.fit_transform(documents(train)), train.label)
    for name, frame in [("test", test), ("external", external)]:
        predicted = model.predict(features.transform(documents(frame)))
        score = f1_score(frame.label, predicted, average="macro")
        print(name, len(frame), f"{score:.10f}", f"({score:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Local IEMS 304 project directory")
    evaluate(parser.parse_args().project)
