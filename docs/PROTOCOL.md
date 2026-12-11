# Evaluation protocol and deviations from the original (2020/2022) project

Why this exists: the original project reported BLEU against *pseudo targets* with test data used for model selection.
See `AUDIT.md` for the findings. This document specifies the corrected protocol that every number in
`results/RESULTS.md` follows.

## Data and splits (all official, nothing tuned on test)

| Dataset | Source | Train (unlabelled sentences only) | Validation (selection) | Test (final, touched once) |
|---|---|---|---|---|
| MSRP | `nyu-mll/glue` `mrpc` = official MSRP (Dolan & Brockett 2005) | sentences of GLUE-train (3,668 pairs) | GLUE-validation (408 pairs = 10% of official MSRP train): used as sentences for the pseudo-pair loss | official MSRP test, label=1 pairs (1,146 after removing exact duplicates of the source) |
| PAWS-wiki | `google-research-datasets/paws` `labeled_final` (Zhang et al. 2019) | official train | official dev | official test, label=1 pairs (3,063 unique sources) |
| QQP | `nyu-mll/glue` `qqp` (Wang et al. 2019, GLUE; Quora Question Pairs) | GLUE train questions, random 150,000 of the leak-free pool | 2,000 duplicate pairs from GLUE-validation | 5,000 other duplicate pairs from GLUE-validation (deterministic md5 ordering, seed 0) |

* QQP has no official paraphrase-generation split and GLUE test labels are hidden, so the GLUE-validation duplicate
  pairs are split into dev/test as above. This is the only locally defined split; it is deterministic and rebuilt by
  `nup.data`. It is not identical to the splits used in published QQP paraphrase-generation papers, so absolute
  numbers are not comparable to them.
* References: for each test pair (label = 1) the source is sentence 1 and the **single human reference** is sentence 2.
  Pairs whose reference equals the source after normalisation are dropped. Test sources are unique.
* Leakage control (`nup.data`, asserted in code): any training sentence whose normalised form (lower-case,
  alphanumerics only) equals any dev/test source *or reference* is removed (MSRP: 195, QQP: 8,598, PAWS: 0 sentences).
  Dev and test sources are disjoint. Test sentences are never used for tokenizer training, vocabulary, pseudo-label
  generation, model selection or early stopping.
* Texts are used as distributed. MSRP (GLUE) and PAWS are pre-tokenised (space before punctuation) and PAWS is
  lower-cased; the original upper-casing and punctuation stripping are gone. sacreBLEU therefore scores
  pre-tokenised text as is; hypothesis and reference share the style, so the comparison is internally consistent,
  but absolute numbers are not comparable to BLEU computed on detokenised text.

## Method

1. Corruption (`nup.corrupt`, whitespace tokens, 20% of tokens): token masking, token deletion, text infilling
   (Poisson(2) span lengths, a span becomes one `<mask>`, length 0 inserts a mask) and rotation around a random token.
   Positions are sampled without replacement; the old code sampled with replacement and its infilling loop did not skip
   covered tokens.
2. Pseudo targets (`nup.pseudo`): `facebook/bart-large` (Hugging Face; the same checkpoint family as fairseq `bart.large`
   used originally; chosen over base because denoising quality of the teacher is the method's only supervision),
   fp16, greedy decoding (beam search would be ~2x slower; the pseudo-label budget was ~800k generations).
   Four pairs per sentence; pairs whose target is identical to the source are dropped (they teach copying).
3. Student (`nup.model`, `nup.train`): from-scratch encoder-decoder Transformer, 6+6 layers, d=512, 8 heads, ff=2048,
   pre-norm, shared embeddings, sentencepiece unigram vocabulary (8k MSRP, 16k PAWS/QQP) trained on that dataset's
   *train* pairs only, label smoothing 0.1, Adam(0.9, 0.98), linear warm-up then inverse-sqrt decay, fp16 autocast,
   token-bucketed batches. Dropout 0.1 (0.3 for MSRP, which has ~27k pseudo pairs).
4. Model selection: lowest negative log-likelihood on **pseudo pairs built from dev sentences** (no human reference is
   used for selection or early stopping); early stopping patience in `scripts/make_tasks.py`; maximum wall-clock cap per
   run. Each dataset is trained with 3 seeds (0, 1, 2); the pseudo-labels and tokenizer are shared across seeds, so
   the reported std covers model initialisation, data order and dropout only, not pseudo-label noise.
5. Decoding: greedy, max length 1.5x source + 10 subwords. No beam search (a deviation; likely costs a little BLEU).

## Metrics (`nup.metrics`)

* **BLEU**: sacreBLEU 2.4.3 corpus BLEU against the human reference (13a tokenisation, case-sensitive, exp smoothing;
  signature stored in each result JSON).
* **self-BLEU**: sacreBLEU of the output against the *input*. High means the system copies. This is a copy-ness
  diagnostic, not a quality score.
* **iBLEU** = alpha * BLEU(out, ref) - (1 - alpha) * BLEU(out, input) with **alpha = 0.9** (Sun & Zhou 2012).
  Other papers use 0.8; compare only with the same alpha.
* exact-copy rate (output == input) and hypothesis/reference length ratio.

## Baselines (same scoring)

* copy-input: output = input. Because paraphrase references overlap heavily with their inputs, this is a strong
  BLEU baseline and the right yardstick; any system must be read relative to it, together with its self-BLEU.
* BART-large zero-shot denoising: the teacher applied to corrupted test inputs (mean over the 4 corruptions;
  per-corruption numbers are in the JSON).
* UPPER REFERENCE, uses human paraphrase labels: `facebook/bart-base` fine-tuned on human positive pairs of the
  training split (MSRP 2,311 pairs, PAWS 21,581, QQP 71,368 after leakage removal), epochs 10/4/2, lr 5e-5,
  checkpoint chosen by human-pair dev loss, beam 4. One seed. It is not a competitor, because it uses supervision
  that the method does not.

## Known limitations

* Greedy decoding, one reference per source, single teacher, QQP sampled to 150k sources for cost reasons.
* The teacher is not trained to paraphrase: its outputs are mostly near-copies or noisy infills (see the examples in
  README), so the student is expected to be close to copy-input in BLEU and to differ mainly through hallucinated
  infills. Low iBLEU relative to copy-input should be read as a property of the method, not as a bug.
* Std over 3 seeds excludes pseudo-label variance.
* QQP split is local (see above). MSRP dev is small (408 pairs).
* A single human reference understates BLEU for all systems; BLEU between a paraphrase and its reference is a weak
  proxy for paraphrase quality. No human evaluation was done.

## Deviations from the original project (summary)

| Original | Now |
|---|---|
| BLEU against BART pseudo targets of test sentences | BLEU against human reference paraphrases |
| validation = test file; checkpoint chosen by test loss | validation = held-out dev; test used once |
| MSRP train+test pooled in vocabulary construction; vocab built on all splits | tokenizer on train pseudo pairs only |
| upper-cased, `\w+` tokens, punctuation removed, OOV -> PAD | raw text, sentencepiece, no OOV problem |
| BLEU = running torchtext BLEU on the first 500 of 6,556/31,992 outputs | full test set, sacreBLEU |
| QQP: 1 epoch, scores unverifiable | early-stopped to convergence or time cap |
| word-level vocab, batch 64 DataParallel, fairseq BART | sentencepiece, token batches, HF BART-large |
| single run | 3 seeds, baselines |
