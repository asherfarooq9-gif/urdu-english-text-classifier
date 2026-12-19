# Getting real numbers: using real Urdu data

> The repository ships only a **100-headline toy set** (`data/toy/`). Every number produced
> from it is a **smoke test, not a benchmark**. This page tells the owner how to produce real
> results. Nothing here was run against real data: the development sandbox had no access to
> dataset hosts.

## 1. Choose a dataset (you must check each yourself)

I could not browse or verify any of these from the sandbox. Treat them as **search leads, not
endorsements**; confirm availability, licence and label set before use.

| Need | Search for | Watch out for |
|---|---|---|
| Urdu news topic labels | "Urdu news classification dataset" (Kaggle / Hugging Face / GitHub), "Urdu news headlines categories" | label sets differ (often also *health*, *world*, *science*); licences vary and many are scraped news with unclear rights |
| Roman Urdu | "Roman Urdu sentiment dataset", "Roman Urdu text dataset" | usually **sentiment**, not topic; no standard spelling; small |
| Urdu sentiment | "Urdu sentiment corpus" | **not a topic task**: you would need to change `LABELS` in `src/urduclf/labels.py` and retrain; do not mix with topic results |
| Urdu news + summaries | BBC Urdu portion of multilingual summarisation corpora | licence is often non-commercial; topics must be derived from metadata, which adds noise |

Record for each dataset: URL, date downloaded, licence, and the paper/citation. Put the licence
in `meta.json` (below). If the licence forbids redistribution, keep the data **out of git**
(`data/` is not gitignored by default: add the folder to `.gitignore`).

## 2. Convert to the JSONL schema

Schema, one object per line, UTF-8: `{"id": "...", "text": "...", "label": "politics"}`.
Allowed labels: `business, entertainment, politics, sports, technology`.

```bash
python scripts/csv_to_jsonl.py raw.csv data/real_urdu \
  --text-col headline --label-col category \
  --map "sport=sports" --map "science-technology=technology" --drop world --drop health
```

The script maps labels, **drops rows with unmapped labels (and counts them)**, removes
duplicates (after the same normalisation the model uses) **before** a seeded, stratified
train/dev/test split, and writes `train.jsonl`, `dev.jsonl`, `test.jsonl`. Then create
`data/real_urdu/meta.json`:

```json
{"name": "<dataset name + version>", "kind": "real", "license": "<SPDX or text>",
 "note": "<URL, download date, citation>"}
```

With `kind: real` reports stop printing the toy-data warning, so only set it for data you
actually obtained from a real source.

## 3. Checks to run before training

```bash
urduclf validate-data --data-dir data/real_urdu     # exit code 1 on any ERROR
```

It checks: schema and label set; empty text after normalisation; duplicate ids; **exact
duplicates across splits (leakage)**; **near-duplicates across splits** (same words in a
different order); a minimum count per class; a class-imbalance warning.

Manual checks the tool cannot do:

1. **Licence**: is use and (if you publish results) redistribution permitted?
2. **Label balance and meaning**: read 30 random rows per class. Are labels what you think?
   Scraped category tags are often noisy (e.g. a cricket-politics story tagged "sports").
3. **Source leakage**: if all "sports" rows come from one outlet and all "politics" from
   another, the model may learn the outlet's boilerplate (bylines, "تفصیلات"), not the topic.
   Split by source/date if the metadata exists; the random split here would hide it.
4. **Near-duplicate wire stories** across outlets that the tool cannot see (different wording).
5. **Native review**: have an Urdu speaker review a sample of both text and labels.

## 4. Commands that produce real numbers

```bash
urduclf evaluate --data-dir data/real_urdu --folds 5 --boot 1000 --report reports/real_eval.md
urduclf train    --data-dir data/real_urdu --out models/real.joblib
urduclf errors   --data-dir data/real_urdu --model models/real.joblib --split test
```

`evaluate` prints macro-F1, per-class precision/recall, the confusion matrix, 95% bootstrap
CIs, per-script slices and calibration error, for cross-validation on train and for the
held-out split. Read **macro-F1 and its CI**, not accuracy. Choose `--threshold` for
abstention from the coverage/accuracy trade-off it prints, using the **dev** split (never test).

Optional transformer (needs `pip install torch transformers`, GPU recommended; **not run
here**): write `transformer.json` with `model_id` and a pinned `revision`, then
`python -m urduclf.transformer --config transformer.json --data-dir data/real_urdu`.
Compare against the baseline on the same split; expect it to help most on Urdu-script text,
and check it does not lose on Roman Urdu. Do not state any expected number until you measure it.
