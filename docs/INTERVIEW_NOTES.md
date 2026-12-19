# Interview notes

## Ten likely questions

1. **Why NFKC and the ي/ی, ك/ک, ه/ہ mapping?** Same-looking letters have different code points
   across keyboards; without folding, one word becomes two features. NFKC also folds PDF
   presentation forms. I keep ھ because it is a distinct Urdu letter. (`preprocess.py`)
2. **What is the ZWNJ problem?** Urdu text uses ZWNJ to break joining inside a word. I turn it
   into a space so tokens match ones seen elsewhere; it is a policy flag, not a fact.
3. **Why character n-grams as well as words?** Spelling and spacing variation in Urdu, no
   spelling standard in Roman Urdu. Spaces between Urdu letters are squeezed so "ہو گا" and
   "ہوگا" give identical character features.
4. **How do you tell Urdu, English and Roman Urdu apart?** Script is deterministic. Roman Urdu
   vs English is a function-word heuristic and is flagged `heuristic`; I have not benchmarked it.
5. **Why logistic regression / SVM, not BERT?** Small sparse data, CPU, debuggability. A
   transformer script exists but is untested here; I would only claim an improvement after
   measuring it on the same split.
6. **How are probabilities calibrated and why?** Sigmoid calibration with internal CV, so the
   abstention threshold means something. On the toy set it is unreliable (ECE 0.25), and I say so.
7. **How is evaluation done?** Macro-F1 (headline), per-class P/R, confusion matrix, 95%
   bootstrap CI, per-script slices, ECE. Out-of-fold probabilities via stratified CV.
8. **What do your toy results mean?** Almost nothing: 100 headlines I wrote, CV macro-F1
   ≈ 0.39 with CI [0.28, 0.48], held-out 20 items. They prove the pipeline runs end to end.
9. **How do you stop leakage?** Dedup before splitting (`csv_to_jsonl.py`), and `validate-data`
   fails on exact or reordered-word duplicates across splits.
10. **How is the API protected?** API key (constant-time), body-size cap, text-length cap,
    refuse non-loopback bind without a key, abstention, no raw-text logging.

## Five things to understand before listing it on a CV

1. **The dataset is toy and the Urdu text is not native-reviewed.** Do not quote the toy
   numbers as accuracy. Run `docs/REAL_DATA.md` and quote real numbers with CIs.
2. **The transformer fine-tune has never been run.** Say "implemented, unit-tested logic,
   training loop untested" unless you run it on Colab first.
3. **What TF-IDF, n-grams, regularisation and calibration each do** (be able to draw it).
4. **Why macro-F1 + bootstrap CI + abstention** instead of just accuracy.
5. **Joblib/pickle risk and what the checksum does and does not give you.**
