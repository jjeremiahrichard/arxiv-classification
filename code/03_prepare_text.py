# Section 1: Import packages and load the cleaned collected papers

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold

from settings import CATEGORIES, CLEAN, RESULTS, SEED, STOP_WORDS, TOKEN_PATTERN, fit_tfidf


if __name__ == "__main__":

    # Read the collected papers saved by 02_clean_data.py.
    # Keep paper IDs as text.
    papers = pd.read_csv(CLEAN / "collected.csv", dtype={"paper_id": str})

    # Stop if the same paper ID appears more than once.
    assert papers["paper_id"].is_unique


    # Section 2: Choose approximately 80% of each category for training

    # Initially mark every paper as a test paper.
    papers["split"] = "test"

    for category in CATEGORIES:

        # Select the papers belonging to this category.
        category_rows = papers["label"].eq(category)
        group = papers.loc[category_rows]

        # Calculate how many papers to use for training.
        training_count = round(0.8 * len(group))

        # Randomly choose that many papers.
        # The fixed seed makes the selection repeatable.
        selected = group.sample(n=training_count, random_state=SEED)

        # Change the selected papers from "test" to "train".
        papers.loc[selected.index, "split"] = "train"


    # Section 3: Copy the training papers into their own table

    training_rows = papers["split"].eq("train")
    training_papers = papers.loc[training_rows].copy()


    # Section 4: Assign training papers to five validation folds

    # Zero means a fold has not been assigned yet.
    training_papers["fold"] = 0

    # Keep category proportions similar across the five folds.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    category_labels = training_papers["label"]
    fold_splits = folds.split(training_papers, category_labels)

    # Each split provides training positions and validation positions.
    # The underscore ignores the training positions here.
    # Script 04 will train on all rows outside the validation fold.
    for fold_number, (_, validation_positions) in enumerate(fold_splits, start=1):

        # Convert row positions into the table's row labels.
        validation_rows = training_papers.index[validation_positions]

        # Record which validation fold contains these papers.
        training_papers.loc[validation_rows, "fold"] = fold_number

    # Confirm that every training paper received a fold from 1 to 5.
    assert training_papers["fold"].between(1, 5).all()


    # Section 5: Save the training/test split and fold assignments

    papers[["paper_id", "label", "split"]].to_csv(RESULTS / "split.csv", index=False)

    training_papers[["paper_id", "fold"]].to_csv(RESULTS / "folds.csv", index=False)

    # Count papers from each category within each fold.
    fold_counts = pd.crosstab(training_papers["label"], training_papers["fold"])

    # Display categories in the project's usual order.
    fold_counts = fold_counts.reindex(CATEGORIES)

    fold_counts.to_csv(RESULTS / "fold_counts.csv")


    # Section 6: Combine training titles and abstracts

    # Each document contains one paper's title followed by its abstract.
    documents = training_papers["title"] + " " + training_papers["abstract"]


    # Section 7: Calculate TF-IDF features for the training summary

    # matrix holds the numerical word weights.
    # fitted holds the vocabulary and learned IDF weights.
    matrix, fitted = fit_tfidf(documents)

    # These features summarize the full training set.
    # Script 04 separately fits text features within each training fold.


    # Section 8: Count how many training papers contain each word

    # This counter uses the same word rules but does not prune the vocabulary.
    # binary=True records presence rather than repeated occurrences.
    unpruned = CountVectorizer(lowercase=True, stop_words=STOP_WORDS,
                               token_pattern=TOKEN_PATTERN, binary=True)

    # Rows represent papers; columns represent words.
    # An entry is 1 when that paper contains that word.
    presence = unpruned.fit_transform(documents)

    # Add down each column to count papers containing each word.
    column_totals = presence.sum(axis=0)

    # Convert the one-row result into a flat array.
    document_counts = column_totals.A1


    # Section 9: Choose a word to illustrate document frequency and IDF

    # Get the words retained in the TF-IDF vocabulary.
    terms = fitted.get_feature_names_out()

    example_term = "robot"

    # Use the first retained word if "robot" is absent.
    if example_term not in fitted.vocabulary_:
        example_term = terms[0]

    # Find this word's column in each vocabulary.
    example_column = fitted.vocabulary_[example_term]
    unpruned_column = unpruned.vocabulary_[example_term]

    # Count how many training papers contain the example word.
    example_df = document_counts[unpruned_column]


    # Section 10: Summarize the size and sparsity of the TF-IDF matrix

    document_total, feature_total = matrix.shape

    # Calculate the number of possible paper-word entries.
    matrix_cells = document_total * feature_total

    # nnz counts entries with a nonzero weight.
    nonzero_percent = 100 * matrix.nnz / matrix_cells

    # Save vocabulary size, words appearing in only one paper,
    # and the example word's document frequency and IDF.
    summary = pd.DataFrame([{"documents": document_total, "features": feature_total,
                             "nonzero_pct": nonzero_percent,
                             "unpruned_terms": len(document_counts),
                             "singletons": sum(document_counts == 1),
                             "example_term": example_term, "example_df": example_df,
                             "example_idf": fitted.idf_[example_column]}])

    summary.to_csv(RESULTS / "text_summary.csv", index=False)


    # Section 11: Find the ten highest average word weights per category

    rows = []

    for category in CATEGORIES:

        # Select this category's training papers in the numerical matrix.
        matches = training_papers["label"].eq(category).to_numpy()
        category_matrix = matrix[matches]

        # Calculate each word's average weight across these papers.
        mean_weights = category_matrix.mean(axis=0)
        averages = mean_weights.A1

        # Sort word-column positions from lowest to highest average weight.
        sorted_columns = averages.argsort()

        # Select the ten highest and put the largest first.
        highest_ten = sorted_columns[-10:]
        top_columns = list(reversed(highest_ten))

        # Record each selected word, its rank, and its average weight.
        for rank, column in enumerate(top_columns, start=1):
            rows.append(dict(label=category, rank=rank, term=terms[column], mean=averages[column]))

    pd.DataFrame(rows).to_csv(RESULTS / "top_tfidf.csv", index=False)

    print(summary.to_string(index=False))