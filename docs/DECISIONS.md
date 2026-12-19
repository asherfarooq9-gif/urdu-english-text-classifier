# Design decisions (and the trade-offs behind them)

1. **NFKC, not NFC.** NFC only merges canonically equivalent sequences. Real scraped Urdu also
   contains Arabic *presentation forms* (copy-pasted from PDFs) and compatibility characters;
   NFKC folds them to ordinary letters. Cost: it is lossy for things like superscripts, which
   do not matter for topics. Raw text is never overwritten.
2. **Map Arabic letter variants to Urdu ones (ي→ی, ك→ک, ه→ہ) but keep ھ.** Arabic keyboards
   emit different code points for look-alike letters, which would split one word into two
   vocabulary entries. Do-chashmi he (ھ) is a real Urdu letter, so it is *not* merged.
3. **ZWNJ becomes a space (configurable).** Urdu typists use ZWNJ between word parts. Splitting
   yields words that exist elsewhere in the data; deleting would invent rare fused tokens.
   Other invisible characters (ZWSP, bidi marks, BOM, tatweel) are simply removed.
4. **Two feature views: words + characters.** Urdu spacing is inconsistent ("ہوگا"/"ہو گا"), and
   Roman Urdu has no standard spelling. Character n-grams (with spaces between Urdu letters
   squeezed out) are robust to both; word n-grams add precise vocabulary. Cost: a larger
   sparse matrix; fine for headlines.
5. **Classical linear model first.** On small, sparse text a TF-IDF + linear model is a strong,
   fast, debuggable baseline. A transformer must beat it on the *same split* to justify its
   cost; the repo makes that comparison possible but I have not run it.
6. **Calibrated probabilities + abstention.** Raw SVM scores are not probabilities, and logistic
   regression's are not guaranteed calibrated. Sigmoid calibration with internal CV gives
   usable confidences; the API answers `null` below a threshold. Trade-off: some coverage lost
   for fewer confidently wrong answers. With the toy data the calibration is unreliable
   (measured ECE 0.25 on the 20-item split): it needs real data to mean anything.
7. **Language ID is script-first, Roman Urdu is an explicit heuristic.** Script is exact;
   Roman-Urdu-vs-English is two small word lists and is labelled `heuristic: true` everywhere.
   It is only used for reporting slices and API metadata, never as a model input.
8. **Evaluation reports uncertainty.** Bootstrap CIs on every headline number, slices below
   n=10 flagged, single-class gold sets reported as "undefined" instead of a perfect score.
9. **Model files are pickles, so loading is gated by a checksum.** joblib loading executes
   code. A SHA-256 sidecar catches corruption and accidental swaps; it does *not* stop an
   attacker who can write both files. The only defence is to load models you trained.
10. **API hardening.** Key check before reading the body; constant-time compare on bytes;
    streaming body cap (413) independent of Content-Length; refuse non-loopback bind without a
    key; raw text never logged. Not included: rate limiting, TLS (put a reverse proxy in front).
11. **Transformer script is optional and unrun.** torch is a multi-GB dependency and the
    sandbox could not download weights, so the training loop is untested; its pure logic is
    unit-tested. `model_id` and `revision` are required (no default checkpoint, reproducible download).
12. **Toy data is labelled in the data itself** (`meta.json` kind=toy) so every report carries
    the warning automatically instead of relying on someone remembering to add it.
