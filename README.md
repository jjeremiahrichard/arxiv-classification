# Classifying arXiv papers from titles and abstracts

**Private IEMS 304 coursework.** For personal review only. Do not share the code, data files or results with other students.

Logistic regression scored **91.35% internal macro-F1** and **91.58% external macro-F1**. It led the five models on both evaluation sets. Macro-F1 gives each subject equal weight, so a strong result in one large category cannot dominate the average.

[Portfolio case study](https://jjeremiahrichard.github.io/-Engineering-Portfolio/projects/arxiv/)

## What I built

I collected July and August 2026 records from the arXiv API, cleaned the titles and abstracts, and assigned papers to four subject areas. The categories were computational linguistics, computer vision, robotics and cryptography and security. Northwestern supplied a separate external dataset.

A robotics paper about perception can look like a vision paper. To measure how well each model handled that overlap, I held out 1,454 of the 7,271 collected papers and used five stratified folds within the remaining 5,817 for tuning. I fit TF-IDF separately on each fold’s training documents so validation papers could not affect the vocabulary. I reserved the 871 external papers for evaluation.

## Project files

|Stage|Implementation|
|---|---|
|Acquisition|[Collect and cache arXiv records](code/01_collect_data.py)|
|Cleaning|[Check IDs, reconcile categories and remove overlaps](code/02_clean_data.py)|
|Text preparation|[Assign splits and folds and summarize the vocabulary](code/03_prepare_text.py)|
|Training|[Tune and refit five models](code/04_tune_models.py)|
|Evaluation|[Score held-out papers and review errors](code/05_evaluate_models.py)|
|Reporting|[Generate tables and plot the tree](code/06_make_report_outputs.py)|
|Shared settings|[Paths, categories, seed and vocabulary rules](code/settings.py)|

## Saved results

|Model|Internal macro-F1|External macro-F1|
|---|---:|---:|
|Logistic regression|91.35%|91.58%|
|Classification tree|77.94%|79.61%|
|Random forest|91.09%|90.01%|
|Boosted trees|90.98%|89.71%|
|Neural network|90.53%|90.06%|

The table comes from the [saved metrics](reference/metrics.csv). The [classification tree figure](reference/tree.pdf) shows the decision rules. I verified accuracy and macro-F1 against saved predictions for all five models on the training, internal test and external sets. Only logistic regression was refit during this review. It matched both reported scores. The internal gap between logistic regression and random forest was only 0.26 percentage points. A single split cannot establish that ranking on future papers.

## Run the original pipeline privately

Use a fresh working copy and Python 3.14.4. Install the packages in `requirements.txt`. Place the authorized external file at `data/raw/arxiv_external_messy.csv`. For an offline run, restore the original `data/raw/202607010000_202608312359/` directory with its cached JSON pages. Run these commands from the project root.

```sh
python -m pip install -r requirements.txt
python code/02_clean_data.py
python code/03_prepare_text.py
python code/04_tune_models.py
python code/05_evaluate_models.py
python code/06_make_report_outputs.py
```

For a fresh collection, run `python code/01_collect_data.py` before step 02. This contacts the arXiv API and the returned records may differ from the archive. Steps 05 and 06 read the model bundle created locally by step 04. Compare the new `results/metrics.csv` against the saved copy in `reference/`.

## Reproduce the selected model locally

The review script uses Python 3.14.4 and the original authorized inputs. Point it at the directory containing data/clean/collected.csv, data/clean/external.csv, results/split.csv and results/folds.csv.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python evaluate.py ~/IEMS304_Final_Project
```

The script checks paper IDs, split membership and sample counts. It joins titles and abstracts, removes English stop words and keeps up to 3,500 terms that occur in at least three and at most 70% of training documents. It fits the selected logistic model with C=1. Only the fitted vocabulary transforms the held-out text. Expected output is 91.35% for test and 91.58% for external.

Keep the selection fixed when checking results. Repeated tuning against either evaluation set would bias the estimate. ID checks cannot rule out related papers with different IDs.

The seven source files in `code/` are unchanged. The standalone [review script](evaluate.py) is separate. Raw records, row-level predictions, authorized course inputs and trained models remain outside this repository.

## Citations

Refer to [citations.txt](citations.txt).
