# Section 1: Import packages

import json

import joblib
import matplotlib

# Save figures without opening a plot window.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import plot_tree

from settings import CATEGORIES, FIGURES, MODELS, RESULTS, ROOT


# Section 2: Choose where to save the report tables

tables = ROOT / "report" / "tables"


# Section 3: Define how to save one LaTeX table

def save_table(data, name, caption, index=False, decimals=4):
    """Write one captioned and labeled LaTeX table."""

    # Convert the table into LaTeX.
    # escape=True handles special characters in the table contents.
    # decimals controls the number of decimal places for floating-point values.
    latex = data.to_latex(index=index, escape=True, float_format=f"%.{decimals}f",
                          caption=caption, label=f"tab:{name}", position="htbp")

    # Save the table as a separate .tex file.
    (tables / f"{name}.tex").write_text(latex, encoding="utf-8")


if __name__ == "__main__":

    # Section 4: Create the folder for report tables

    tables.mkdir(parents=True, exist_ok=True)


    # Section 5: Make the paper-count table

    counts = pd.read_csv(RESULTS / "collected_counts.csv", index_col=0)
    external_counts = pd.read_csv(RESULTS / "external_counts.csv", index_col=0)

    # Add the external paper counts beside the collected paper counts.
    counts["External usable"] = external_counts["usable"]

    # Give the columns readable report headings.
    counts.columns = ["API query", "Before sampling", "After sampling", "External usable"]

    save_table(counts, "counts", "Counts by category. API counts include cross-listings.", index=True)


    # Section 6: Make the table of highest average TF-IDF words

    top_terms = pd.read_csv(RESULTS / "top_tfidf.csv")

    # Make each category a column and each rank a row.
    top_terms = top_terms.pivot(index="rank", columns="label", values="term")

    # Keep the categories in the project's usual order.
    top_terms = top_terms.reindex(columns=CATEGORIES)

    save_table(top_terms, "top_tfidf", "Highest mean training TF-IDF weights.", index=True)


    # Section 7: Make the logistic-regression word table

    logistic_terms = pd.read_csv(RESULTS / "logistic_terms.csv")

    # Number the saved words within each category, starting at 1.
    logistic_terms["rank"] = logistic_terms.groupby("label").cumcount() + 1

    # Format each coefficient to two decimal places in parentheses.
    coefficient_text = logistic_terms["coefficient"].map(" ({:.2f})".format)

    # Put the word and coefficient together in one table entry.
    logistic_terms["term"] = logistic_terms["term"] + coefficient_text

    logistic_terms = logistic_terms.pivot(index="rank", columns="label", values="term")
    logistic_terms = logistic_terms.reindex(columns=CATEGORIES)

    save_table(logistic_terms, "logistic_terms", "Largest logistic-regression coefficients.", index=True)


    # Section 8: Make the random-forest word-importance table

    forest_terms = pd.read_csv(RESULTS / "forest_terms.csv")

    save_table(forest_terms, "forest_terms", "Largest forest impurity importances.")


    # Section 9: Load performance scores and selected model settings

    metrics = pd.read_csv(RESULTS / "metrics.csv")
    selection = pd.read_csv(RESULTS / "selection.csv")

    # Use model names as row labels.
    selection = selection.set_index("model")
    selection = selection.reindex(MODELS)


    # Section 10: Make the table of selected tuning settings

    selected_settings = []

    for name, row in selection.iterrows():

        # Convert the saved parameter text back into a dictionary.
        parameters = json.loads(row["parameters"])

        setting_parts = []

        for parameter, value in parameters.items():
            setting_parts.append(f"{parameter} = {value}")

        # Join settings into one readable entry.
        setting = ", ".join(setting_parts)

        selected_settings.append({"Model": name, "Setting": setting})

    settings_table = pd.DataFrame(selected_settings)

    save_table(settings_table, "selected", "Selected settings from five-fold cross-validation.")


    # Section 11: Arrange accuracy and F1 scores by model and dataset

    # Each model becomes a row.
    # Training, test, and external datasets become columns.
    accuracy = metrics.pivot(index="model", columns="dataset", values="accuracy")
    accuracy = accuracy.reindex(MODELS)

    f1 = metrics.pivot(index="model", columns="dataset", values="macro_f1")
    f1 = f1.reindex(MODELS)


    # Section 12: Make the internal-performance table

    # Combine training accuracy, cross-validation results, and test scores.
    performance = pd.DataFrame({"Train acc.": accuracy["train"], "CV F1": selection["cv_mean"],
                                "CV SD": selection["cv_sd"], "Test acc.": accuracy["test"],
                                "Test F1": f1["test"]})

    performance.index.name = None

    save_table(performance, "performance", "Internal performance, reported as proportions.", index=True)


    # Section 13: Make the model-timing table

    timing = selection[["tuning_seconds", "fit_seconds"]].copy()

    timing.columns = ["Tuning", "Final fit"]
    timing.index.name = None

    save_table(timing, "timing", "Model fitting and validation time in seconds.", index=True, decimals=2)


    # Section 14: Make the external-performance table

    detail = pd.read_csv(RESULTS / "per_category.csv")

    # Select the category scores for the external papers.
    external = detail.loc[detail["dataset"].eq("external")]

    # Put each category's recall in its own column.
    recall = external.pivot(index="model", columns="label", values="recall")
    recall = recall.reindex(index=MODELS, columns=CATEGORIES)

    # Add overall external accuracy and macro-F1 at the beginning.
    recall.insert(0, "Macro-F1", f1["external"])
    recall.insert(0, "Accuracy", accuracy["external"])

    recall.index.name = None

    save_table(recall, "external", "External accuracy, macro-F1, and category recall.", index=True)


    # Section 15: Make one internal test confusion table per model

    confusion = pd.read_csv(RESULTS / "confusion.csv")

    for number, name in enumerate(MODELS, start=1):

        # Select this model's internal test confusion counts.
        rows = confusion.loc[confusion["model"].eq(name) & confusion["dataset"].eq("test")]

        # Rows show actual categories; columns show predicted categories.
        matrix = rows.pivot(index="true", columns="predicted", values="count")
        matrix = matrix.reindex(index=CATEGORIES, columns=CATEGORIES)

        # Retrieve precision and recall for the same model and dataset.
        category_metrics = detail.loc[detail["model"].eq(name) & detail["dataset"].eq("test")]

        category_metrics = category_metrics.set_index("label")
        category_metrics = category_metrics.reindex(CATEGORIES)

        # Add the category scores beside the confusion counts.
        matrix["Precision"] = category_metrics["precision"]
        matrix["Recall"] = category_metrics["recall"]

        save_table(matrix, f"test{number}",
                   f"{name} on the internal test set. Rows are true categories, columns are predictions. "
                   "Precision and recall are shown for the category named in each row.", index=True)


    # Section 16: Load the trained classification tree

    bundle = joblib.load(RESULTS / "final_models.joblib")

    tree = bundle["models"]["Classification tree"]
    terms = bundle["fitted"].get_feature_names_out()

    # Confirm that each model input has a matching word name.
    assert tree.n_features_in_ == len(terms)


    # Section 17: Draw the root and its immediate children

    fig, ax = plt.subplots(figsize=(9, 4.5))

    nodes = plot_tree(tree, feature_names=terms, class_names=CATEGORIES, max_depth=1,
              filled=True, impurity=False, proportion=True, fontsize=15, ax=ax)


    # Section 18: Shorten node labels and adjust branch-label spacing

    for node in nodes:

        # Separate the annotation into individual lines.
        lines = node.get_text().splitlines()
        kept = []

        # Remove the long list of class proportions to reduce crowding.
        for line in lines:
            if not line.startswith("value ="):
                kept.append(line)

        node.set_text("\n".join(kept))

        # Move True and False labels away from the root box.
        label = node.get_text().strip()

        if label == "True" or label == "False":
            x, y = node.get_position()

            if label == "True":
                x -= 0.12
            else:
                x += 0.12

            node.set_position((x, y))
            node.set_fontsize(12)


    # Section 19: Save the tree figure and close it

    fig.savefig(FIGURES / "tree.pdf", bbox_inches="tight")

    plt.close(fig)