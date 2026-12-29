# Section 1: Import packages and define cleaning choices

import json
import re

import pandas as pd
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from settings import CATEGORIES, CLEAN, END, RAW, RESULTS, SEED, START


# Require at least 30 words in a cleaned abstract.
MIN_WORDS = 30

# Recognize common missing-value codes.
MISSING = ["", "na", "n/a", "null", "none", "?"]


# Define the math markers found in LaTeX text.
# These patterns are unchanged from your current cleaning rules.
math_pairs = [
    ("$$", "$$", ".*?"),
    ("$", "$", "[^$]*"),
    (r"\(", r"\)", ".*?"),
    (r"\[", r"\]", ".*?"),
]

math_patterns = []

for opening, closing, between in math_pairs:
    pattern = re.escape(opening) + between + re.escape(closing)
    math_patterns.append(pattern)

MATH = "|".join(math_patterns)

# Recognize a LaTeX command name after a backslash.
COMMAND = r"\\[A-Za-z]+"


# Section 2: Define functions that clean one piece of text


# Remove website links.
def remove_website_links(text):
    for prefix in ["https://", "http://", "www."]:
        start = text.find(prefix)

        while start != -1:
            end = start + len(prefix)

            while end < len(text):
                character = text[end]

                if character.isspace() or character in "{}<>":
                    break

                end += 1

            if end > start + len(prefix):
                text = text[:start] + " " + text[end:]

            start = text.find(prefix, start + 1)

    return text


# Remove LaTeX math, command names, and braces.
def remove_latex(text):
    text = re.sub(MATH, " ", text)
    text = re.sub(COMMAND, "", text)

    text = text.replace("{", "")
    text = text.replace("}", "")

    return text


# Clean one title or abstract.
def clean_text(text):
    text = remove_website_links(text)
    text = remove_latex(text)

    words = text.split()
    text = " ".join(words)

    return text


# Check whether a character belongs to a word.
def is_word_character(character):
    if character.isalnum():
        return True

    if character == "_":
        return True

    return False


# Check for statements that a paper was withdrawn.
def is_withdrawn(text):
    text = text.lower()

    phrases = [
        "withdrawn by the author",
        "withdrawn by its author",
        "withdrawn by the authors",
        "withdrawn by its authors",
    ]

    documents = ["paper", "submission", "article", "manuscript"]
    wordings = ["has been withdrawn", "is withdrawn", "was withdrawn"]

    for document in documents:
        for wording in wordings:
            phrase = "this " + document + " " + wording
            phrases.append(phrase)

    for phrase in phrases:
        start = text.find(phrase)

        while start != -1:
            end = start + len(phrase)

            # Check that the phrase starts at a word boundary.
            if start == 0:
                starts_word = True
            else:
                previous_character = text[start - 1]
                starts_word = not is_word_character(previous_character)

            # Check that the phrase ends at a word boundary.
            if end == len(text):
                ends_word = True
            else:
                next_character = text[end]
                ends_word = not is_word_character(next_character)

            if starts_word and ends_word:
                return True

            start = text.find(phrase, end)

    return False


# Section 3: Define functions that clean IDs and category names


# Find the version number at the end of a paper ID.
def version_suffix(paper_id):
    paper_id = paper_id.lower()

    base, separator, suffix = paper_id.rpartition("v")

    if separator and suffix.isdecimal():
        return suffix

    return ""


# Remove URL prefixes and version numbers from a paper ID.
def standard_id(paper_id):
    paper_id = paper_id.strip()
    paper_id = paper_id.lower()

    prefixes = [
        "http://arxiv.org/abs/",
        "https://arxiv.org/abs/",
        "http://www.arxiv.org/abs/",
        "https://www.arxiv.org/abs/",
        "arxiv:",
    ]

    for prefix in prefixes:
        if paper_id.startswith(prefix):
            paper_id = paper_id[len(prefix):]
            paper_id = paper_id.lstrip()
            break

    suffix = version_suffix(paper_id)

    if suffix:
        characters_to_remove = len(suffix) + 1
        paper_id = paper_id[:-characters_to_remove]

    return paper_id


# Check the expected ID format, such as 2503.01089.
def valid_id(paper_id):
    month, dot, number = paper_id.partition(".")

    valid_month = len(month) == 4 and month.isdecimal()
    valid_number = len(number) == 5 and number.isdecimal()

    if valid_month and valid_number:
        return True

    return False


# Extract a category code from a label such as Robotics (cs.RO).
def category_in_parentheses(category):
    before_name, opening, code = category.rpartition("(")

    if opening and code.endswith(")"):
        code = code[:-1]

        prefix, dot, subject = code.partition(".")

        valid_prefix = prefix.isascii() and prefix.isalpha()
        valid_subject = subject.isascii() and subject.isalpha()

        if dot and valid_prefix and valid_subject:
            return code

    return None


# Section 4: Define checks for text problems


# Check for extra spaces, tabs, or line breaks.
def has_extra_whitespace(text):
    words = text.split()
    cleaned_spacing = " ".join(words)

    if text != cleaned_spacing:
        return True

    return False


# Build a table showing the problems found in each paper.
def text_flags(data):
    flags = pd.DataFrame(index=data.index)


    # Section 4.1: Check for missing titles

    missing_titles = []

    for title in data["title_raw"]:
        title = title.strip()
        title = title.lower()

        if title in MISSING:
            missing_titles.append(True)
        elif title == "untitled":
            missing_titles.append(True)
        else:
            missing_titles.append(False)

    flags["missing_title"] = missing_titles


    # Section 4.2: Check for missing abstracts

    missing_abstracts = []

    for abstract in data["abstract_raw"]:
        abstract = abstract.strip()
        abstract = abstract.lower()

        if abstract in MISSING:
            missing_abstracts.append(True)
        else:
            missing_abstracts.append(False)

    flags["missing_abstract"] = missing_abstracts


    # Section 4.3: Check for titles left empty after cleaning

    empty_titles = []

    for title in data["title"]:
        if title == "":
            empty_titles.append(True)
        else:
            empty_titles.append(False)

    flags["empty_clean_title"] = empty_titles


    # Section 4.4: Check cleaned abstract lengths

    short_abstracts = []

    for row in data.index:
        abstract = data.loc[row, "abstract"]
        missing_abstract = flags.loc[row, "missing_abstract"]

        words = abstract.split()
        word_count = len(words)

        if missing_abstract:
            short_abstracts.append(False)
        elif word_count < MIN_WORDS:
            short_abstracts.append(True)
        else:
            short_abstracts.append(False)

    flags["short_abstract"] = short_abstracts


    # Section 4.5: Combine titles and abstracts for the remaining checks

    combined_texts = []

    for row in data.index:
        title = data.loc[row, "title_raw"]
        abstract = data.loc[row, "abstract_raw"]

        combined_text = title + " " + abstract
        combined_texts.append(combined_text)


    # Section 4.6: Check for withdrawal notices

    withdrawal_notices = []

    for text in combined_texts:
        withdrawn = is_withdrawn(text)
        withdrawal_notices.append(withdrawn)

    flags["withdrawal_notice"] = withdrawal_notices


    # Section 4.7: Check for LaTeX math or commands

    latex_found = []

    for text in combined_texts:
        without_math = re.sub(MATH, " ", text)
        without_commands = re.sub(COMMAND, "", text)

        if text != without_math:
            latex_found.append(True)
        elif text != without_commands:
            latex_found.append(True)
        else:
            latex_found.append(False)

    flags["LaTeX"] = latex_found


    # Section 4.8: Check for website links

    links_found = []

    for text in combined_texts:
        without_links = remove_website_links(text)

        if text != without_links:
            links_found.append(True)
        else:
            links_found.append(False)

    flags["URL"] = links_found


    # Section 4.9: Check spacing in titles and abstracts

    whitespace_found = []

    for row in data.index:
        title = data.loc[row, "title_raw"]
        abstract = data.loc[row, "abstract_raw"]

        title_has_extra_spacing = has_extra_whitespace(title)
        abstract_has_extra_spacing = has_extra_whitespace(abstract)

        if title_has_extra_spacing:
            whitespace_found.append(True)
        elif abstract_has_extra_spacing:
            whitespace_found.append(True)
        else:
            whitespace_found.append(False)

    flags["whitespace"] = whitespace_found

    return flags


# Section 5: Define how to save the audit files

def save_audit(data, flags, exclusions, name):
    # Save the original information, problem flags, and final decisions.
    audit = pd.concat([data, flags], axis=1)
    audit["decision"] = exclusions

    audit_file = RESULTS / f"{name}_audit.csv"
    audit.to_csv(audit_file, index=False)

    # Save the number of papers affected by each problem.
    issue_counts = flags.sum()
    issue_counts = issue_counts.rename("affected_rows")

    issues_file = RESULTS / f"{name}_issues.csv"
    issue_counts.to_csv(issues_file)

    # Save the number of papers receiving each decision.
    decision_counts = exclusions.value_counts()
    decision_counts = decision_counts.rename("rows")

    decisions_file = RESULTS / f"{name}_decisions.csv"
    decision_counts.to_csv(decisions_file)


if __name__ == "__main__":

    # Section 6: Load the supplied external papers

    external_path = RAW / "arxiv_external_messy.csv"

    with external_path.open(encoding="utf-8-sig") as stream:
        print("Export note:", stream.readline().strip())
        print("Header:", stream.readline().strip())

    external = pd.read_csv(
        external_path,
        skiprows=1,
        dtype=str,
        keep_default_na=False
    )

    external = external.rename(
        columns={
            "title": "title_raw",
            "abstract": "abstract_raw",
            "submitted": "submitted_raw",
        }
    )


    # Section 7: Clean the external IDs, titles, and abstracts

    external["paper_id_raw"] = external["paper_id"]

    external["paper_id"] = external["paper_id_raw"].map(standard_id)
    external["title"] = external["title_raw"].map(clean_text)
    external["abstract"] = external["abstract_raw"].map(clean_text)


    # Section 8: Standardize the external category names

    # Use the first listed category as the primary category.
    listed_categories = external["category"].str.split(";")

    first_label = listed_categories.str[0]
    first_label = first_label.str.strip()

    code_in_parentheses = first_label.map(category_in_parentheses)

    primary = code_in_parentheses.fillna(first_label)
    primary = primary.str.lower()

    # Match lowercase codes to the category names used in this project.
    label_names = {}

    for category in CATEGORIES:
        label_names[category.lower()] = category

    recognized_labels = primary.map(label_names)

    external["label"] = recognized_labels.fillna(primary)


    # Section 9: Standardize the external submission dates

    submitted_text = external["submitted_raw"].str.strip()

    dates = pd.to_datetime(
        submitted_text,
        format="mixed",
        errors="coerce",
        utc=True
    )

    external["submitted"] = dates.dt.strftime("%Y-%m-%d")


    # Section 10: Record problems in the external papers

    flags = text_flags(external)

    # Check for spaces around paper IDs.
    stripped_ids = external["paper_id_raw"].str.strip()

    flags["id_whitespace"] = (
        external["paper_id_raw"] != stripped_ids
    )

    # Check for URL or arXiv prefixes.
    lowercase_ids = external["paper_id_raw"].str.lower()

    flags["id_prefix"] = lowercase_ids.str.startswith(
        ("http://", "https://", "arxiv:")
    )

    # Check for version numbers.
    version_numbers = stripped_ids.map(version_suffix)

    flags["id_version"] = version_numbers != ""

    # Check whether the cleaned IDs have the expected format.
    valid_ids = external["paper_id"].map(valid_id)

    flags["bad_id"] = valid_ids == False

    # Check category formatting.
    flags["multiple_categories"] = external["category"].str.contains(
        ";",
        regex=False
    )

    flags["long_category"] = code_in_parentheses.notna()

    stripped_categories = external["category"].str.strip()

    flags["category_whitespace"] = (
        external["category"] != stripped_categories
    )

    lowercase_labels = first_label.str.lower()
    recognized_category = lowercase_labels.isin(label_names)
    exact_category = first_label.isin(CATEGORIES)
    category_needs_case_change = exact_category == False

    flags["category_case"] = (
        recognized_category & category_needs_case_change
    )

    flags["missing_category"] = lowercase_labels.isin(MISSING)

    category_is_allowed = external["label"].isin(CATEGORIES)
    category_is_present = flags["missing_category"] == False
    category_is_outside = category_is_allowed == False

    flags["outside_category"] = (
        category_is_outside & category_is_present
    )

    # Check date formatting and the external evaluation period.
    readable_dates = dates.notna()
    changed_dates = (
        external["submitted_raw"] != external["submitted"]
    )

    flags["date_format"] = readable_dates & changed_dates
    flags["invalid_date"] = dates.isna()

    within_period = external["submitted"].between(
        "2026-09-01",
        "2026-10-31"
    )

    outside_period = within_period == False

    flags["outside_period"] = readable_dates & outside_period

    # Mark every copy of a repeated valid ID.
    repeated_ids = external["paper_id"].duplicated(keep=False)

    flags["duplicate_id"] = valid_ids & repeated_ids


    # Section 11: Assign removal reasons to external papers

    reasons = pd.Series("kept", index=external.index)

    exclusion_order = [
        "bad_id",
        "missing_category",
        "outside_category",
        "invalid_date",
        "outside_period",
        "missing_title",
        "empty_clean_title",
        "missing_abstract",
        "short_abstract",
        "withdrawal_notice",
    ]

    # Each paper receives the first applicable removal reason.
    for row in external.index:
        for issue in exclusion_order:
            if flags.loc[row, issue]:
                reasons.loc[row] = issue
                break


    # Section 12: Remove conflicting labels and repeated external IDs

    eligible_rows = reasons == "kept"
    good = external.loc[eligible_rows]

    # Find IDs assigned more than one category among eligible copies.
    conflicts = good.groupby("paper_id")["label"].nunique()

    conflicting_rows = conflicts > 1
    conflicting_ids = conflicts.index[conflicting_rows]

    flags["conflicting_labels"] = external["paper_id"].isin(
        conflicting_ids
    )

    for row in external.index:
        if reasons.loc[row] == "kept":
            if flags.loc[row, "conflicting_labels"]:
                reasons.loc[row] = "conflicting_labels"

    # Keep the longest eligible abstract when an ID repeats.
    eligible_rows = reasons == "kept"
    good = external.loc[eligible_rows].copy()

    abstract_words = good["abstract"].str.split()
    good["words"] = abstract_words.str.len()

    good = good.sort_values(
        "words",
        ascending=False,
        kind="stable"
    )

    duplicate_rows = good["paper_id"].duplicated()
    duplicate_indexes = good.index[duplicate_rows]

    for row in duplicate_indexes:
        reasons.loc[row] = "duplicate_id"


    # Section 13: Read the saved pages of collected papers

    window = RAW / f"{START}_{END}"

    records = []
    complete = True

    for category in CATEGORIES:
        offset = 0

        while True:
            path = window / f"{category}_{offset:06d}.json"

            if not path.exists():
                complete = False
                break

            saved_json = path.read_text(encoding="utf-8")
            page = json.loads(saved_json)

            records.extend(page["records"])
            offset += len(page["records"])

            if offset >= page["total"]:
                break


    # Section 14: Remove external papers that overlap collected papers

    collected_ids = set()

    if records:
        raw_records = pd.DataFrame(records)

        nonmissing_ids = raw_records["id"].fillna("")
        standardized_ids = nonmissing_ids.map(standard_id)

        collected_ids = set(standardized_ids)

    flags["collected_overlap"] = external["paper_id"].isin(
        collected_ids
    )

    for row in external.index:
        if reasons.loc[row] == "kept":
            if flags.loc[row, "collected_overlap"]:
                reasons.loc[row] = "collected_overlap"


    # Section 15: Save the cleaned external papers and audit

    save_audit(external, flags, reasons, "external")

    eligible_rows = reasons == "kept"
    usable_external = external.loc[eligible_rows]

    external_output = CLEAN / "external.csv"
    usable_external.to_csv(external_output, index=False)

    counts = usable_external["label"].value_counts()
    counts = counts.reindex(CATEGORIES, fill_value=0)
    counts = counts.rename("usable")

    counts_file = RESULTS / "external_counts.csv"
    counts.to_csv(counts_file)

    print("External usable:", counts.to_dict(), flush=True)

    if not complete:
        raise SystemExit(
            "External audit saved. Finish collecting all four categories "
            "to finalize the overlap check and clean the collected data."
        )


    # Section 16: Prepare the collected paper table

    DetectorFactory.seed = SEED

    collected = pd.DataFrame(records)

    collected = collected.rename(
        columns={
            "title": "title_raw",
            "abstract": "abstract_raw",
            "primary_category": "label",
        }
    )

    text_columns = [
        "title_raw",
        "abstract_raw",
        "comment",
        "journal_ref",
        "id",
    ]

    for column in text_columns:
        collected[column] = collected[column].fillna("")


    # Section 17: Standardize collected IDs and order their versions

    collected["paper_id"] = collected["id"].map(standard_id)

    version = collected["id"].map(version_suffix)
    version = version.replace("", "0")

    collected["version"] = version.astype(int)

    # Put the newest version of each paper first.
    collected = collected.sort_values(
        ["paper_id", "version", "query_category", "start_index"],
        ascending=[True, False, True, True],
        kind="stable"
    )


    # Section 18: Clean collected titles and abstracts

    collected["title"] = collected["title_raw"].map(clean_text)
    collected["abstract"] = collected["abstract_raw"].map(clean_text)


    # Section 19: Record problems in the collected papers

    flags = text_flags(collected)

    flags["duplicate_id"] = collected["paper_id"].duplicated()

    category_is_allowed = collected["label"].isin(CATEGORIES)
    flags["outside_category"] = category_is_allowed == False

    valid_ids = collected["paper_id"].map(valid_id)
    flags["bad_id"] = valid_ids == False

    # A withdrawal notice may also appear in the comment field.
    comment_withdrawals = collected["comment"].map(is_withdrawn)

    for row in collected.index:
        if comment_withdrawals.loc[row]:
            flags.loc[row, "withdrawal_notice"] = True


    # Section 20: Assign removal reasons to collected papers

    reasons = pd.Series("kept", index=collected.index)

    exclusion_order = [
        "bad_id",
        "duplicate_id",
        "outside_category",
        "missing_title",
        "empty_clean_title",
        "missing_abstract",
        "short_abstract",
        "withdrawal_notice",
    ]

    for row in collected.index:
        for issue in exclusion_order:
            if flags.loc[row, issue]:
                reasons.loc[row] = issue
                break


    # Section 21: Check the language of eligible collected abstracts

    collected["language"] = ""
    collected["language_score"] = float("nan")

    eligible_rows = reasons == "kept"
    eligible_abstracts = collected.loc[eligible_rows, "abstract"]

    for row, abstract in eligible_abstracts.items():
        try:
            detected_languages = detect_langs(abstract)
            best = detected_languages[0]

            collected.loc[row, "language"] = best.lang
            collected.loc[row, "language_score"] = best.prob

        except LangDetectException:
            collected.loc[row, "language"] = "unknown"


    # Section 22: Remove abstracts strongly identified as non-English

    language_review = []
    likely_non_english = []

    for row in collected.index:
        language = collected.loc[row, "language"]
        score = collected.loc[row, "language_score"]

        if language != "" and language != "en":
            language_review.append(True)

            if score >= 0.99:
                likely_non_english.append(True)
            else:
                likely_non_english.append(False)

        else:
            language_review.append(False)
            likely_non_english.append(False)

    flags["language_review"] = language_review
    flags["likely_non_english"] = likely_non_english

    for row in collected.index:
        if reasons.loc[row] == "kept":
            if flags.loc[row, "likely_non_english"]:
                reasons.loc[row] = "likely_non_english"


    # Section 23: Check repeated titles and identical paper text

    eligible_rows = reasons == "kept"
    usable = collected.loc[eligible_rows].copy()

    # Ignore capitalization when comparing titles and abstracts.
    title_key = usable["title"].str.casefold()
    abstract_key = usable["abstract"].str.casefold()

    repeated_title_rows = title_key.duplicated(keep=False)
    repeated_title_indexes = usable.index[repeated_title_rows]

    flags["repeated_title"] = collected.index.isin(
        repeated_title_indexes
    )

    # Remove a later copy only when both title and abstract match.
    text_pairs = pd.DataFrame(
        {
            "title": title_key,
            "abstract": abstract_key,
        }
    )

    duplicate_text = text_pairs.duplicated()
    duplicate_indexes = usable.index[duplicate_text]

    for row in duplicate_indexes:
        reasons.loc[row] = "identical_title_and_abstract"

    eligible_rows = reasons == "kept"
    usable = collected.loc[eligible_rows].copy()

    abstract_words = usable["abstract"].str.split()
    usable["words"] = abstract_words.str.len()


    # Section 24: Sample up to 2,000 collected papers per category

    sample_parts = []

    for category in CATEGORIES:
        matching_category = usable["label"] == category
        group = usable.loc[matching_category]

        sample_size = min(2000, len(group))

        chosen = group.sample(
            n=sample_size,
            random_state=SEED
        )

        sample_parts.append(chosen)

    sample = pd.concat(sample_parts)
    sample = sample.sort_values("paper_id")


    # Section 25: Save collected paper counts and abstract lengths

    raw_counts = collected["query_category"].value_counts()
    usable_counts = usable["label"].value_counts()
    sample_counts = sample["label"].value_counts()

    counts = pd.DataFrame(
        {
            "raw_query": raw_counts,
            "before_sample": usable_counts,
            "after_sample": sample_counts,
        }
    )

    counts = counts.reindex(CATEGORIES)
    counts = counts.fillna(0)
    counts = counts.astype(int)

    counts_file = RESULTS / "collected_counts.csv"
    counts.to_csv(counts_file)

    abstract_quartiles = usable["words"].quantile(
        [0.25, 0.5, 0.75]
    )

    quartiles_file = RESULTS / "abstract_quartiles.csv"
    abstract_quartiles.to_csv(quartiles_file)

    save_audit(collected, flags, reasons, "collected")

    print(counts)


    # Section 26: Check and save the final collected sample

    smallest_category = counts["after_sample"].min()

    if smallest_category < 1000:
        raise SystemExit(
            "Fewer than 1,000 usable papers in a category. "
            "Expand the shared API window."
        )

    assert sample["paper_id"].is_unique

    sampled_ids = set(sample["paper_id"])
    external_ids = set(usable_external["paper_id"])

    overlapping_ids = sampled_ids.intersection(external_ids)

    assert len(overlapping_ids) == 0

    sample_file = CLEAN / "collected.csv"
    sample.to_csv(sample_file, index=False)