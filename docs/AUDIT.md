# Audit of the original (2022 course project) evaluation

Scope: the code, logs and saved outputs in `legacy/` (unchanged copy of the original repository) and the project
report in `legacy/Reports & Presentations/`. Everything below is either read directly from those files or measured
by `nup/audit_legacy.py` (numbers in `results/audit_legacy.json`). Where something could not be verified because the
data/pickles were never committed, it says so.

**Bottom line.** The reported BLEU scores (MSR 53.4, PAWS 7.3, QQP 7.3) are not paraphrase-quality measurements and
should not be cited. They compare a model's output with BART's *denoised reconstruction of a corrupted copy of the
input*, on the first 500 of several thousand test items, with the test file doubling as the validation set. No human
paraphrase was used anywhere. The QQP figure is not supported by the saved output.

## 1. What the BLEU numbers were computed against

* `prepare_dataset.py` reads a single sentence column of each corpus (`--col`), corrupts it four ways and stores
  `source_sentences` (each source repeated 4x) and `corrupted_sentences`. The paraphrase partner column and the
  paraphrase labels of MSRP/PAWS/QQP are never read.
* BART (`test.py` only loads it; the generation script is not in the repo) turns each corrupted sentence into a
  reconstruction; these are the `*_gt_*.pkl` files, called "ground truth" in the code and report.
* `{msr,paws,qqp}_inference.py`: for each test item the model decodes the *uncorrupted source* (batch size 1, greedy,
  max 60 tokens); `target_list` = the pseudo ground truth for that item; `bleu_score` (torchtext) is called on the
  cumulative lists after every item, and printed. The loop stops at `num_samples = 500`.
  The number in the README/report is the last printed cumulative value. Check on the saved outputs:
  `legacy/outputs_msr/test_texts_273.txt` ends at 53.439 after pair 500, `legacy/outputs_paws/test_texts_64.txt`
  ends at 7.313 after pair 500.
* Consequences: (a) the reference is a *machine reconstruction of the same sentence*, so BLEU mostly measures how
  well the student reproduces BART's reconstruction of the input, not paraphrasing; (b) 500 entries are only the
  first 125 distinct test sentences (4 corruptions each; the saved files show `Pair : 1/6556` for MSR and
  `1/31992` for PAWS, i.e. 7.6% and 1.6% of the test entries were scored); (c) one pseudo target per item, no
  human reference, no length or copy control.

## 2. MSRP train/test, validation, and overlap

* The report counts "5,803 train + test" rows for MSRP (official sizes: 4,076 train + 1,725 test = 5,801) and
  states `Train+Test` vocabulary = train vocabulary (21,608), which is what one gets when the vocabulary was built on
  train and test together. `make_vocab_new.py` indeed loads the train *and* test source/target pickles when building
  `all_word2int.pickle`; the vocabulary actually used by training (`word2int.pickle`, `make_vocab.py`) loads
  `source0/1_sent.pkl` files whose provenance is not documented, so test inclusion for that file cannot be verified.
* `train_msr.py`/`train_paws.py` use `msr_src_test.pkl` / `paws_src_test.pkl` as the **validation loader**
  (`valid_loader = load_data(data_2 ...)`, `data_2` is the test pair). Inference then evaluates the same file.
  The MSR "best checkpoint 278" is exactly the epoch with the lowest logged "validation" loss
  (`legacy/train_msr_valid_loss.txt`: 10.986 at epoch 278, minimum of 426 epochs), i.e. the checkpoint was selected
  on the test set. For PAWS the report's checkpoint 72 is not the minimum of the logged loss (minimum 138.5 at
  epoch 81, the last one; epoch 72 has 142.5), so how it was chosen cannot be reconstructed.
* Test items also overlap the training sentences in the data itself. Re-measured on the official MSRP files:
  4.9% of the MSRP test sentence-1 strings (normalised) also occur in the official train set, and 195 normalised
  train sentences equal some dev/test sentence. PAWS-wiki official dev/test have 0% exact overlap with train in the
  sentence-1 column. The old code had no deduplication, so the MSRP model (425 epochs, ~20k pairs) could memorise
  those.
* `train_valid_loss.txt`/`outputs/` (an earlier run on MSR) scored 47.6-48.2 BLEU with the same protocol.

## 3. Effect of upper-casing and punctuation removal; other preprocessing defects

* All text goes through `.upper()` and `RegexpTokenizer(r'\w+')`: case and all punctuation are removed, "1,200"
  becomes "1 200", "company's" becomes "COMPANY S". BLEU is computed on this normalised token stream.
  This removes the easy punctuation matches and case errors that standard BLEU counts, so the numbers are not
  comparable with any sacreBLEU number in the literature (effect direction is not uniform; it was not isolated
  here because the original pickles are unavailable).
* Out-of-vocabulary words are mapped to id 2, which is also `<PAD>`. They are masked in attention and ignored by
  the label-smoothing loss, and they print as `<PAD>` in the references. In the saved outputs, 40% of the 500
  MSR and 57% of the 500 PAWS reference lines contain `<PAD>` (measured with a regex over the files), so the
  student is scored against references with holes.
* QQP: the saved target lines decode to unrelated rare words (e.g. "DAGESTAN LAWTEY UDR VADOD ..."), which means
  the integer ids of the data and the `int2word` used at decoding came from different vocabularies. The saved QQP
  file (`legacy/outputs_qqp/test_texts_0.txt`) ends at BLEU **0.0**, not 7.31. The report's QQP value 7.31 coincides
  with the PAWS value 7.312, and the QQP model was trained for one epoch. The QQP number is not reproducible from
  the artefacts.
* `loss_backprop.py` is called with `ntokens = tgt[:, :-1].shape[1]` (sequence length, not token count), so logged
  losses are not per-token values (hence values like 138) and are not comparable across batches or datasets.
* Corruption code: positions drawn with `np.random.choice(..., replace=True)` (duplicates, fewer corruptions than
  intended), infilling does not skip the tokens covered by a span (`i += span` inside a `for` loop has no effect),
  and the README says "gamma distribution" while the code uses Poisson(2). Vocabulary and `*.pickle` files were
  committed instead of regenerated.

## 4. Is the PAWS vs MSR gap explained by a copy-the-input baseline?

No. Under the old protocol, measured on the same kind of 500 entries (first 125 official test sentences, BART-large
pseudo targets regenerated with the new pipeline, old normalisation: upper-case, `\w+` tokens, no smoothing):

| | legacy-protocol BLEU of "output = input" vs pseudo target | sacreBLEU of "output = input" vs HUMAN reference (full test) |
|---|---|---|
| MSRP | 71.8 | 47.7 |
| PAWS | 69.5 | 66.0 |

(Assumption: the original used column 1 of the test files; the entry counts 6,556 and 31,992 match
sentence-1 only after the >5-word filter. torchtext BLEU was approximated with sacreBLEU `tokenize=none`,
no smoothing, which implements the same formula.)

* A trivial copy would have scored about 70 BLEU on both datasets in the old protocol, i.e. both reported
  scores are far *below* copying, and the two copy scores are almost equal. PAWS references are even more
  copy-like than MSRP against human references (66 vs 48), because PAWS pairs are word-swap/back-translation
  adversaries of the input.
* The 46-point MSR-vs-PAWS gap is therefore not a property of the data. It matches the training state: the PAWS
  model was stopped at ~80 epochs with train/valid loss still falling (report: "further training is expected to
  help", loss file above), whereas the MSR model ran 425 epochs on a small corpus with test-based checkpoint
  selection and mass memorisation of near-duplicate news sentences. The data and logs allow no stronger
  attribution (the PAWS vocabulary also has the OOV-as-PAD problem; the effect on the gap was not isolated).

## 5. What a correct evaluation looks like

Score against human reference paraphrases, report the copy-input baseline and self-BLEU next to every number,
select on a held-out dev set, run the test set once, use the full test set. That is what `docs/PROTOCOL.md`
and `results/RESULTS.md` do; the new numbers are expected to be, and are, very different from the 2022 figures.
