# Section 1: Import packages

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from settings import CATEGORIES, CLEAN, MODELS, RESULTS, SEED, apply_tfidf


if __name__ == "__main__":

    # Section 2: Load the five trained models

    # Confirm that tuning produced a selection for every model.
    selection = pd.read_csv(RESULTS / "selection.csv")
    assert selection["model"].tolist() == MODELS

    # Load the models and text transformations saved by script 04.
    bundle = joblib.load(RESULTS / "final_models.joblib")
    assert list(bundle["models"]) == MODELS


    # Section 3: Load the collected papers and their train/test assignments

    split = pd.read_csv(RESULTS / "split.csv", dtype={"paper_id": str})
    papers = pd.read_csv(CLEAN / "collected.csv", dtype={"paper_id": str})

    # Match each paper to its saved assignment.
    # Require one matching row per paper.
    papers = split.merge(papers, on=["paper_id", "label"], validate="one_to_one")


    # Section 4: Load external papers and check dataset separation

    external = pd.read_csv(CLEAN / "external.csv", dtype={"paper_id": str})

    # External papers must not overlap the collected papers.
    assert not set(external.paper_id).intersection(papers.paper_id)

    # Confirm that the saved models used the expected training papers.
    training_rows = papers["split"].eq("train")
    training_ids = papers.loc[training_rows, "paper_id"]

    assert set(bundle["training_ids"]) == set(training_ids)


    # Section 5: Retrieve the fitted text transformations

    # These were learned in script 04.
    fitted_tfidf = bundle["fitted"]
    fitted_svd = bundle["reducer"]
    fitted_scaler = bundle["scaler"]
    fitted_models = bundle["models"]


    # Section 6: Create lists for evaluation results

    metrics = []
    details = []
    predictions = []
    confusions = []

    # Convert predicted category numbers back into category names.
    category_names = np.array(CATEGORIES)


    # Section 7: Evaluate training, test, and external papers separately

    for set_name in ["train", "test", "external"]:

        # Choose which papers to evaluate during this pass.
        if set_name == "external":
            data = external
        else:
            matching_split = papers["split"].eq(set_name)
            data = papers.loc[matching_split]


        # Section 7.1: Convert the selected papers into numerical features

        documents = data["title"] + " " + data["abstract"]

        # Reuse the training vocabulary and IDF weights.
        matrix = apply_tfidf(fitted_tfidf, documents)

        # Reuse the fitted SVD and scaler for neural-network inputs.
        components = fitted_svd.transform(matrix)
        reduced = fitted_scaler.transform(components)

        # Read the papers' known categories.
        true_labels = data["label"].to_numpy()


        # Section 7.2: Generate predictions from each trained model

        for name, model in fitted_models.items():

            # The neural network uses the reduced and scaled features.
            # The other models use the TF-IDF matrix.
            if name == "Neural network":
                inputs = reduced
            else:
                inputs = matrix

            predicted_numbers = model.predict(inputs)
            predicted_labels = category_names[predicted_numbers]


            # Section 7.3: Calculate overall and per-category scores

            precision, recall, f1, support = precision_recall_fscore_support(
                true_labels, predicted_labels, labels=CATEGORIES, zero_division=0)

            # Accuracy is the fraction of papers classified correctly.
            accuracy = accuracy_score(true_labels, predicted_labels)

            # Macro-F1 averages the four category F1 scores equally.
            macro_f1 = f1.mean()

            metrics.append({
                "model": name,
                "dataset": set_name,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "count": len(true_labels),
            })


            # Section 7.4: Record the confusion matrix and category scores

            confusion = confusion_matrix(true_labels, predicted_labels, labels=CATEGORIES)

            # Every evaluated paper must appear in the confusion matrix.
            assert confusion.sum() == len(data)

            # Rows are actual categories; columns are predicted categories.
            for i, category in enumerate(CATEGORIES):

                # Save precision, recall, and the actual category count.
                details.append(dict(model=name, dataset=set_name, label=category,
                                    precision=precision[i], recall=recall[i], support=support[i]))

                # Save every actual/predicted category combination.
                for j, predicted_category in enumerate(CATEGORIES):
                    confusions.append(dict(model=name, dataset=set_name, true=category,
                                           predicted=predicted_category, count=confusion[i, j]))


            # Section 7.5: Record each paper's prediction

            rows = data[["paper_id", "title", "abstract", "label"]].copy()

            rows["predicted"] = predicted_labels
            rows["dataset"] = set_name
            rows["model"] = name

            predictions.append(rows)


    # Section 8: Save all evaluation results

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)

    pd.DataFrame(details).to_csv(RESULTS / "per_category.csv", index=False)
    pd.DataFrame(confusions).to_csv(RESULTS / "confusion.csv", index=False)

    # Combine the prediction tables into one table.
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(RESULTS / "predictions.csv", index=False)


    # Section 9: Retrieve word names and the models used for interpretation

    terms = bundle["fitted"].get_feature_names_out()

    logistic = bundle["models"]["Logistic regression"]
    forest = bundle["models"]["Random forest"]

    # Confirm that the word names match the models' feature counts.
    assert len(terms) == logistic.coef_.shape[1] == len(forest.feature_importances_)


    # Section 10: Find ten words with the largest logistic coefficients per category

    rows = []

    for i, label_number in enumerate(logistic.classes_):

        # Retrieve this category's word coefficients.
        coefficients = logistic.coef_[i]

        # Sort from largest coefficient to smallest.
        # Stable sorting preserves the existing order when values tie.
        ordered_columns = np.argsort(-coefficients, kind="stable")
        top_columns = ordered_columns[:10]

        for column in top_columns:
            rows.append(dict(label=CATEGORIES[label_number], term=terms[column],
                             coefficient=logistic.coef_[i, column]))

    pd.DataFrame(rows).to_csv(RESULTS / "logistic_terms.csv", index=False)


    # Section 11: Find fifteen words with the largest forest importances

    importances = forest.feature_importances_

    ordered_columns = np.argsort(-importances, kind="stable")
    top_columns = ordered_columns[:15]

    forest_terms = pd.DataFrame({
        "term": terms[top_columns],
        "importance": importances[top_columns],
    })

    forest_terms.to_csv(RESULTS / "forest_terms.csv", index=False)


    # Section 12: Identify the model with the highest internal test macro-F1

    test = metrics.loc[metrics["dataset"].eq("test")]

    ranked_models = test.sort_values("macro_f1", ascending=False, kind="stable")

    recommendation = ranked_models.head(1)
    recommendation.to_csv(RESULTS / "recommended.csv", index=False)


    # Section 13: Find incorrectly classified internal test papers

    # Keep predictions where the actual and predicted categories differ.
    wrong = predictions.loc[predictions["dataset"].eq("test") &
                            predictions["label"].ne(predictions["predicted"])]


    # Section 14: Sample up to ten mistakes from the recommended model

    recommended_model = recommendation["model"].iloc[0]

    errors = wrong.loc[wrong["model"].eq(recommended_model)]
    errors = errors.sort_values("paper_id")

    review_count = min(10, len(errors))

    # Use a fixed seed so the selected mistakes are repeatable.
    sampled_errors = errors.sample(n=review_count, random_state=SEED)
    sampled_errors = sampled_errors.sort_values("paper_id")

    sampled_errors.to_csv(RESULTS / "error_review.csv", index=False)


    # Section 15: Save test mistakes from the three models in Problem 3

    interpreted_models = ["Logistic regression", "Classification tree", "Random forest"]

    wrong.loc[wrong["model"].isin(interpreted_models)].to_csv(
        RESULTS / "three_model_errors.csv", index=False)


    # Section 16: Display the evaluation scores

    print(metrics.to_string(index=False))