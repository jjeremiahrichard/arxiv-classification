# Section 1: Import packages and define the model choices
import json
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from settings import CATEGORIES, CLEAN, RESULTS, SEED, apply_tfidf, fit_tfidf

threadpool_limits(limits=2)


def fit_with_convergence_check(model, matrix, labels):
    """Fit an optimizer-based model and return it, retrying once if needed."""
    # Record fit warnings so we can print them and retry on convergence warnings.
    for attempt in range(2):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(matrix, labels)
        needs_more_iterations = False
        for message in messages:
            if issubclass(message.category, ConvergenceWarning):
                needs_more_iterations = True
            print(message.message, flush=True)
        if not needs_more_iterations:
            return model
        if attempt == 0:
            model.set_params(max_iter=3 * model.max_iter)
            if isinstance(model, MLPClassifier):
                model.set_params(max_fun=3 * model.max_fun)
    raise RuntimeError("Model did not converge after a larger iteration allowance.")


def reduce_training(matrix):
    """Learn a compact dense representation and scale its columns."""
    reducer = TruncatedSVD(n_components=80, random_state=SEED)
    dense = reducer.fit_transform(matrix)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(dense)
    return scaled, reducer, scaler


if __name__ == "__main__":
    # Section 2: Set aside each fold and prepare its text
    papers = pd.read_csv(CLEAN / "collected.csv", dtype={"paper_id": str})
    folds = pd.read_csv(RESULTS / "folds.csv", dtype={"paper_id": str})
    split = pd.read_csv(RESULTS / "split.csv", dtype={"paper_id": str})
    training_rows = split["split"].eq("train")
    training_ids = split.loc[training_rows, "paper_id"]
    assert set(folds["paper_id"]) == set(training_ids)
    train = folds.merge(papers, on="paper_id", validate="one_to_one")
    docs = train["title"] + " " + train["abstract"]
    category_numbers = {}
    for number, category in enumerate(CATEGORIES):
        category_numbers[category] = number
    labels = train["label"].map(category_numbers).to_numpy()
    text_folds = []
    network_folds = []
    tfidf_time = 0
    reduction_time = 0
    # Each entry stores one fold's matrices and labels in the same row order.
    # The fold number marks validation rows. All other rows train the transforms.
    for fold_number in range(1, 6):
        validation_rows = train["fold"].eq(fold_number).to_numpy()
        # The tilde flips each True/False entry to select the other rows.
        fold_training_text = docs[~validation_rows]
        fold_validation_text = docs[validation_rows]
        training_labels = labels[~validation_rows]
        validation_labels = labels[validation_rows]

        tick = perf_counter()
        training_matrix, fitted = fit_tfidf(fold_training_text)
        validation_matrix = apply_tfidf(fitted, fold_validation_text)
        tfidf_time += perf_counter() - tick

        # SVD makes 80 dense features. Scaling learns their center and spread.
        tick = perf_counter()
        reduced_training, reducer, scaler = reduce_training(training_matrix)
        validation_components = reducer.transform(validation_matrix)
        reduced_validation = scaler.transform(validation_components)
        reduction_time += perf_counter() - tick

        text_folds.append({
            "training_matrix": training_matrix,
            "validation_matrix": validation_matrix,
            "training_labels": training_labels,
            "validation_labels": validation_labels,
        })
        network_folds.append({
            "training_matrix": reduced_training,
            "validation_matrix": reduced_validation,
            "training_labels": training_labels,
            "validation_labels": validation_labels,
        })

    # Section 3: Set up the tables for recording scores
    scores = []
    summary = []
    selection = {}
    # Each model tests its original candidates first. Any extension is based on
    # the initial winner only. A strict improvement is needed to replace a winner.


    # Section 4: Problem 3(a)–(b) — Logistic regression
    name = "Logistic regression"
    tuning_start = perf_counter()
    initial_values = [0.3, 1, 3]
    candidate_values = initial_values
    best_mean_macro_f1 = -1
    for stage in ["initial", "extension"]:
        for candidate_strength in candidate_values:
            candidate_start = perf_counter()
            parameters = json.dumps({"C": candidate_strength})
            fold_scores = []

            for fold_number, fold in enumerate(text_folds, start=1):
                training_matrix = fold["training_matrix"]
                validation_matrix = fold["validation_matrix"]
                training_labels = fold["training_labels"]
                validation_labels = fold["validation_labels"]

                model = LogisticRegression(C=candidate_strength, solver="lbfgs", max_iter=1500)
                model = fit_with_convergence_check(model, training_matrix, training_labels)
                predicted_labels = model.predict(validation_matrix)

                # Macro-F1 gives each of the four categories equal weight.
                macro_f1 = f1_score(
                    validation_labels, predicted_labels,
                    labels=range(4), average="macro", zero_division=0,
                )
                fold_scores.append(macro_f1)
                scores.append({
                    "model": name,
                    "parameters": parameters,
                    "fold": fold_number,
                    "macro_f1": macro_f1,
                })

            mean_macro_f1 = np.mean(fold_scores)
            standard_deviation = np.std(fold_scores, ddof=1)
            candidate_result = {
                "model": name,
                "parameters": parameters,
                "cv_mean": mean_macro_f1,
                "cv_sd": standard_deviation,
                "stage": stage,
                "candidate_seconds": perf_counter() - candidate_start,
            }
            summary.append(candidate_result)
            print(name, parameters, "Mean CV macro-F1:", round(mean_macro_f1, 5))

            if mean_macro_f1 > best_mean_macro_f1:
                best_mean_macro_f1 = mean_macro_f1
                best_strength = candidate_strength
                selection[name] = candidate_result.copy()
        if stage == "initial":
            candidate_values = []
            if best_strength == initial_values[0]:
                candidate_values.append(0.1)
            elif best_strength == initial_values[-1]:
                candidate_values.append(10)
    selection[name]["tuning_seconds"] = perf_counter() - tuning_start


    # Section 5. Problems 3(a) and 3(b) — Tune the classification tree
    model_name = "Classification tree"
    tuning_start = perf_counter()
    initial_depths = [8, 16, 32]
    candidate_depths = initial_depths
    best_mean_macro_f1 = -1

    for stage in ["initial", "extension"]:
        for candidate_depth in candidate_depths:
            candidate_start = perf_counter()
            parameters = json.dumps({"max_depth": candidate_depth})
            fold_scores = []

            for fold_number, fold in enumerate(text_folds, start=1):
                training_matrix = fold["training_matrix"]
                validation_matrix = fold["validation_matrix"]
                training_labels = fold["training_labels"]
                validation_labels = fold["validation_labels"]

                tree = DecisionTreeClassifier(
                    max_depth=candidate_depth,
                    min_samples_leaf=3,
                    random_state=SEED,
                )
                tree.fit(training_matrix, training_labels)
                predicted_labels = tree.predict(validation_matrix)

                # Macro-F1 gives each of the four categories equal weight.
                macro_f1 = f1_score(
                    validation_labels, predicted_labels,
                    labels=range(4), average="macro", zero_division=0,
                )
                fold_scores.append(macro_f1)
                scores.append({
                    "model": model_name,
                    "parameters": parameters,
                    "fold": fold_number,
                    "macro_f1": macro_f1,
                })

            mean_macro_f1 = np.mean(fold_scores)
            standard_deviation = np.std(fold_scores, ddof=1)
            candidate_result = {
                "model": model_name,
                "parameters": parameters,
                "cv_mean": mean_macro_f1,
                "cv_sd": standard_deviation,
                "stage": stage,
                "candidate_seconds": perf_counter() - candidate_start,
            }
            summary.append(candidate_result)
            print("Tree depth:", candidate_depth, "Mean CV macro-F1:", round(mean_macro_f1, 5))

            # Keep the earlier depth if the mean scores are tied.
            if mean_macro_f1 > best_mean_macro_f1:
                best_mean_macro_f1 = mean_macro_f1
                best_depth = candidate_depth
                selection[model_name] = candidate_result.copy()

        # Try one extra depth if the original winner was at either end.
        if stage == "initial":
            candidate_depths = []
            if best_depth == initial_depths[0]:
                candidate_depths = [4]
            elif best_depth == initial_depths[-1]:
                candidate_depths = [48]

    selection[model_name]["tuning_seconds"] = perf_counter() - tuning_start
    print("Selected tree depth:", best_depth)


    best_tree_depth = best_depth

    # Section 6: Problem 3(a)–(b) — Random forest
    name = "Random forest"
    tuning_start = perf_counter()
    initial_values = [30, 60, 120]
    candidate_values = initial_values
    best_mean_macro_f1 = -1
    for stage in ["initial", "extension"]:
        for candidate_term_count in candidate_values:
            candidate_start = perf_counter()
            parameters = json.dumps({"max_features": candidate_term_count})
            fold_scores = []

            for fold_number, fold in enumerate(text_folds, start=1):
                training_matrix = fold["training_matrix"]
                validation_matrix = fold["validation_matrix"]
                training_labels = fold["training_labels"]
                validation_labels = fold["validation_labels"]

                model = RandomForestClassifier(
                    max_features=candidate_term_count, n_estimators=120,
                    min_samples_leaf=2, random_state=SEED, n_jobs=2,
                )
                model.fit(training_matrix, training_labels)
                predicted_labels = model.predict(validation_matrix)

                # Macro-F1 gives each of the four categories equal weight.
                macro_f1 = f1_score(
                    validation_labels, predicted_labels,
                    labels=range(4), average="macro", zero_division=0,
                )
                fold_scores.append(macro_f1)
                scores.append({
                    "model": name,
                    "parameters": parameters,
                    "fold": fold_number,
                    "macro_f1": macro_f1,
                })

            mean_macro_f1 = np.mean(fold_scores)
            standard_deviation = np.std(fold_scores, ddof=1)
            candidate_result = {
                "model": name,
                "parameters": parameters,
                "cv_mean": mean_macro_f1,
                "cv_sd": standard_deviation,
                "stage": stage,
                "candidate_seconds": perf_counter() - candidate_start,
            }
            summary.append(candidate_result)
            print(name, parameters, "Mean CV macro-F1:", round(mean_macro_f1, 5))

            if mean_macro_f1 > best_mean_macro_f1:
                best_mean_macro_f1 = mean_macro_f1
                best_term_count = candidate_term_count
                selection[name] = candidate_result.copy()
        if stage == "initial":
            candidate_values = []
            if best_term_count == initial_values[0]:
                candidate_values.append(15)
            elif best_term_count == initial_values[-1]:
                candidate_values.append(200)
    selection[name]["tuning_seconds"] = perf_counter() - tuning_start


    # Section 7: Problem 4(a) — Boosted trees
    name = "Boosted trees"
    tuning_start = perf_counter()
    initial_values = [2, 4, 6]
    candidate_values = initial_values
    best_mean_macro_f1 = -1
    for stage in ["initial", "extension"]:
        for candidate_depth in candidate_values:
            candidate_start = perf_counter()
            parameters = json.dumps({"max_depth": candidate_depth})
            fold_scores = []

            for fold_number, fold in enumerate(text_folds, start=1):
                training_matrix = fold["training_matrix"]
                validation_matrix = fold["validation_matrix"]
                training_labels = fold["training_labels"]
                validation_labels = fold["validation_labels"]

                model = XGBClassifier(
                    max_depth=candidate_depth, n_estimators=90, learning_rate=0.15,
                    objective="multi:softprob", num_class=4, tree_method="hist",
                    random_state=SEED, n_jobs=2,
                )
                model.fit(training_matrix, training_labels)
                predicted_labels = model.predict(validation_matrix)

                # Macro-F1 gives each of the four categories equal weight.
                macro_f1 = f1_score(
                    validation_labels, predicted_labels,
                    labels=range(4), average="macro", zero_division=0,
                )
                fold_scores.append(macro_f1)
                scores.append({
                    "model": name,
                    "parameters": parameters,
                    "fold": fold_number,
                    "macro_f1": macro_f1,
                })

            mean_macro_f1 = np.mean(fold_scores)
            standard_deviation = np.std(fold_scores, ddof=1)
            candidate_result = {
                "model": name,
                "parameters": parameters,
                "cv_mean": mean_macro_f1,
                "cv_sd": standard_deviation,
                "stage": stage,
                "candidate_seconds": perf_counter() - candidate_start,
            }
            summary.append(candidate_result)
            print(name, parameters, "Mean CV macro-F1:", round(mean_macro_f1, 5))

            if mean_macro_f1 > best_mean_macro_f1:
                best_mean_macro_f1 = mean_macro_f1
                best_boosted_depth = candidate_depth
                selection[name] = candidate_result.copy()
        if stage == "initial":
            candidate_values = []
            if best_boosted_depth == initial_values[0]:
                candidate_values.append(1)
            elif best_boosted_depth == initial_values[-1]:
                candidate_values.append(8)
    selection[name]["tuning_seconds"] = perf_counter() - tuning_start


    # Section 8: Problem 4(b) — Neural network
    name = "Neural network"
    tuning_start = perf_counter()
    hidden_unit_values = [32, 64]
    weight_decay_values = [0.001, 0.03]
    # Build the pairs in trial order. Each pair is (hidden units, weight decay).
    initial_candidates = []
    for candidate_hidden_units in hidden_unit_values:
        for candidate_weight_decay in weight_decay_values:
            initial_candidates.append((candidate_hidden_units, candidate_weight_decay))

    candidate_values = initial_candidates
    best_mean_macro_f1 = -1
    for stage in ["initial", "extension"]:
        for candidate_hidden_units, candidate_weight_decay in candidate_values:
            candidate_start = perf_counter()
            parameters = json.dumps({"hidden": candidate_hidden_units,
                                     "alpha": candidate_weight_decay})
            fold_scores = []

            for fold_number, fold in enumerate(network_folds, start=1):
                training_matrix = fold["training_matrix"]
                validation_matrix = fold["validation_matrix"]
                training_labels = fold["training_labels"]
                validation_labels = fold["validation_labels"]

                model = MLPClassifier(
                    hidden_layer_sizes=(candidate_hidden_units,), alpha=candidate_weight_decay,
                    activation="relu", solver="lbfgs", max_iter=600, max_fun=30000, random_state=SEED,
                )
                model = fit_with_convergence_check(model, training_matrix, training_labels)
                predicted_labels = model.predict(validation_matrix)

                # Macro-F1 gives each of the four categories equal weight.
                macro_f1 = f1_score(
                    validation_labels, predicted_labels,
                    labels=range(4), average="macro", zero_division=0,
                )
                fold_scores.append(macro_f1)
                scores.append({
                    "model": name,
                    "parameters": parameters,
                    "fold": fold_number,
                    "macro_f1": macro_f1,
                })

            mean_macro_f1 = np.mean(fold_scores)
            standard_deviation = np.std(fold_scores, ddof=1)
            candidate_result = {
                "model": name,
                "parameters": parameters,
                "cv_mean": mean_macro_f1,
                "cv_sd": standard_deviation,
                "stage": stage,
                "candidate_seconds": perf_counter() - candidate_start,
            }
            summary.append(candidate_result)
            print(name, parameters, "Mean CV macro-F1:", round(mean_macro_f1, 5))

            if mean_macro_f1 > best_mean_macro_f1:
                best_mean_macro_f1 = mean_macro_f1
                best_hidden_units = candidate_hidden_units
                best_weight_decay = candidate_weight_decay
                selection[name] = candidate_result.copy()
        if stage == "initial":
            candidate_values = []
            # Change one setting at a time, with hidden units tested first.
            if best_hidden_units == 32:
                candidate_values.append((16, best_weight_decay))
            elif best_hidden_units == 64:
                candidate_values.append((96, best_weight_decay))
            if best_weight_decay == 0.001:
                candidate_values.append((best_hidden_units, 0.0001))
            elif best_weight_decay == 0.03:
                candidate_values.append((best_hidden_units, 0.3))
    selection[name]["tuning_seconds"] = perf_counter() - tuning_start

    # Section 9: Save the fold and candidate scores
    pd.DataFrame(scores).to_csv(RESULTS / "cv_folds.csv", index=False)
    pd.DataFrame(summary).to_csv(RESULTS / "cv_candidates.csv", index=False)

    # Section 10: Fit the five winners on all training papers
    tick = perf_counter()
    full_matrix, fitted = fit_tfidf(docs)
    full_tfidf_seconds = perf_counter() - tick
    tick = perf_counter()
    reduced, reducer, scaler = reduce_training(full_matrix)
    full_reduction_seconds = perf_counter() - tick
    models = {}

    tick = perf_counter()
    logistic = LogisticRegression(C=best_strength, solver="lbfgs", max_iter=1500)
    logistic = fit_with_convergence_check(logistic, full_matrix, labels)
    selection["Logistic regression"]["fit_seconds"] = perf_counter() - tick
    models["Logistic regression"] = logistic

    tick = perf_counter()
    tree = DecisionTreeClassifier(
        max_depth=best_tree_depth, min_samples_leaf=3, random_state=SEED,
    )
    tree.fit(full_matrix, labels)
    selection["Classification tree"]["fit_seconds"] = perf_counter() - tick
    models["Classification tree"] = tree

    tick = perf_counter()
    forest = RandomForestClassifier(
        max_features=best_term_count, n_estimators=120,
        min_samples_leaf=2, random_state=SEED, n_jobs=2,
    )
    forest.fit(full_matrix, labels)
    selection["Random forest"]["fit_seconds"] = perf_counter() - tick
    models["Random forest"] = forest

    tick = perf_counter()
    boosted = XGBClassifier(
        max_depth=best_boosted_depth, n_estimators=90, learning_rate=0.15,
        objective="multi:softprob", num_class=4, tree_method="hist",
        random_state=SEED, n_jobs=2,
    )
    boosted.fit(full_matrix, labels)
    selection["Boosted trees"]["fit_seconds"] = perf_counter() - tick
    models["Boosted trees"] = boosted

    tick = perf_counter()
    network = MLPClassifier(
        hidden_layer_sizes=(best_hidden_units,), alpha=best_weight_decay,
        activation="relu", solver="lbfgs", max_iter=600, max_fun=30000, random_state=SEED,
    )
    network = fit_with_convergence_check(network, reduced, labels)
    selection["Neural network"]["fit_seconds"] = perf_counter() - tick
    models["Neural network"] = network
    pd.DataFrame(selection.values()).to_csv(RESULTS / "selection.csv", index=False)
    pd.DataFrame([dict(fold_tfidf=tfidf_time, fold_reduction=reduction_time,
                       full_tfidf=full_tfidf_seconds, full_reduction=full_reduction_seconds)]).to_csv(
                           RESULTS / "preprocessing_seconds.csv", index=False)
    joblib.dump(dict(fitted=fitted, reducer=reducer, scaler=scaler, models=models,
                     training_ids=train["paper_id"].tolist()), RESULTS / "final_models.joblib")
