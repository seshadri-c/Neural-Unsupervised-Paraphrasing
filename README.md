# Neural Unsupervised Paraphrasing

Paraphrase generation without human paraphrase labels. Source sentences are corrupted four ways (masking, deletion,
text infilling, rotation), a pretrained BART-large denoises them into pseudo targets, and a Transformer is trained
from scratch on (source, pseudo target) pairs. Original course project: Introduction to NLP (CS7.401, Spring 2022),
IIIT Hyderabad. This version (December 2026) is a clean rebuild with a corrected evaluation.

![Pipeline](docs/pipeline.png)

## Read this first: the 2022 numbers were from a weak protocol

The original report gave BLEU 53.4 (MSR), 7.3 (PAWS), 7.3 (QQP). Those were computed against BART's own
reconstructions of the input (not human paraphrases), on the first 500 test entries, with the test file also used for
checkpoint selection; the QQP figure is not supported by the saved output. See `docs/AUDIT.md`. They should not be cited.
The measured numbers below replace them.

Technical report (4 pages): [docs/REPORT.pdf](docs/REPORT.pdf).

## Results (human references, full test sets, 3 seeds)

Protocol in `docs/PROTOCOL.md`: official PAWS-wiki and MSRP splits, a locally defined QQP split from GLUE-validation
duplicates (not comparable to published QQP splits), sacreBLEU against one human reference, self-BLEU = BLEU of the
output against the input (copy-ness), iBLEU with alpha = 0.9. Ours = mean +- std over 3 seeds (population std; the
pseudo-labels and tokenizer are shared across seeds). Model selection on validation pseudo-pair loss only; greedy decoding.

## MSRP (official test, 1,146 positive pairs)

| System | BLEU | self-BLEU | iBLEU | exact-copy rate | len ratio |
|---|---|---|---|---|---|
| copy-input (baseline) | 47.681 | 100.0 | 32.913 | 1.0 | 1.001 |
| BART-large zero-shot denoise (teacher, mean of 4 corruptions) | 34.079 | 69.453 | 23.726 | 0.02 | 1.02 |
| **ours: pseudo-label Transformer, 3 seeds** | 44.19 +- 0.74 | 92.53 +- 1.73 | 30.52 +- 0.50 | 0.49 +- 0.07 | 1.01 +- 0.01 |
| UPPER REFERENCE (uses human pairs): supervised BART-base | 46.291 | 90.378 | 32.624 | 0.5454 | 0.955 |

Per-seed test BLEU / self-BLEU / iBLEU: s0: 45.238/94.958/31.218; s1: 43.636/91.066/30.166; s2: 43.687/91.563/30.162

## PAWS-wiki (official test, positive pairs)

| System | BLEU | self-BLEU | iBLEU | exact-copy rate | len ratio |
|---|---|---|---|---|---|
| copy-input (baseline) | 65.999 | 100.0 | 49.399 | 1.0 | 1.0 |
| BART-large zero-shot denoise (teacher, mean of 4 corruptions) | 46.222 | 67.951 | 34.805 | 0.024 | 1.022 |
| **ours: pseudo-label Transformer, 3 seeds** | 57.86 +- 1.54 | 87.08 +- 2.51 | 43.36 +- 1.14 | 0.29 +- 0.15 | 1.05 +- 0.01 |
| UPPER REFERENCE (uses human pairs): supervised BART-base | 66.193 | 82.769 | 51.296 | 0.2974 | 0.984 |

Per-seed test BLEU / self-BLEU / iBLEU: s0: 56.413/84.741/42.297; s1: 57.164/85.951/42.852; s2: 59.994/90.558/44.939

## QQP (GLUE-validation-derived test)

| System | BLEU | self-BLEU | iBLEU | exact-copy rate | len ratio |
|---|---|---|---|---|---|
| copy-input (baseline) | 29.191 | 100.0 | 16.272 | 1.0 | 1.004 |
| BART-large zero-shot denoise (teacher, mean of 4 corruptions) | 21.026 | 67.714 | 12.152 | 0.133 | 0.994 |
| **ours: pseudo-label Transformer, 3 seeds** | 18.06 +- 0.12 | 59.76 +- 0.37 | 10.28 +- 0.07 | 0.03 +- 0.01 | 1.36 +- 0.01 |
| UPPER REFERENCE (uses human pairs): supervised BART-base | 30.225 | 63.236 | 20.879 | 0.2706 | 0.886 |

Per-seed test BLEU / self-BLEU / iBLEU: s0: 17.903/59.249/10.188; s1: 18.087/59.93/10.286; s2: 18.201/60.105/10.37


**How to read this.** A system that copies its input beats ours on BLEU in all three datasets, because human
paraphrases overlap heavily with the input. Our student is a noisy near-copy model: on MSRP and PAWS it is about 3
to 8 BLEU below copy-input, on QQP about 11 below, with lower self-BLEU (it edits more) but also hallucinated
edits (teacher infills such as "Let us know!"). iBLEU (alpha=0.9) also ranks copy-input above it. The supervised
BART-base upper reference (which uses human pairs) is the only system that comes close to copy-input
(it beats it on PAWS and QQP and is 1.4 BLEU below it on MSRP). The unsupervised pipeline therefore does not yet produce paraphrases better than the input under these
metrics; the value of this release is a correct, reproducible protocol and honest baselines. No human evaluation was done.

## Limitations

* One human reference per source, greedy decoding, single teacher (BART-large, greedy), QQP trained on a 150k-question
  sample; seed std excludes pseudo-label variance.
* QQP split is local (GLUE validation duplicates: 2,000 dev / 5,000 test); MSRP dev is small (408 pairs).
* MSRP/GLUE and PAWS texts are pre-tokenised, PAWS is lower-cased; sacreBLEU numbers are not comparable to BLEU on detokenised text.
* The pseudo pairs drop exact copies but many remain near-copies; the student copies the input in 3-58% of cases
  (see `exact-copy rate`).

## Repository layout

```
nup/            corrupt.py, pseudo.py (BART), data.py (splits + leakage removal), model.py, train.py,
                evaluate_model.py, baselines.py, metrics.py, audit_legacy.py
scripts/        prepare_data.sh, make_tasks.py, worker.py (cluster runner), run_all.sh, aggregate.py,
                evaluate_checkpoint.sh, translate.py, stage_checkpoints.py
tests/          CPU unit tests          results/   JSON per run, RESULTS.md, train logs, test outputs
docs/           PROTOCOL.md, AUDIT.md, ENVIRONMENT.md, pip_freeze.txt
checkpoints/    README.md, SHA256SUMS, model cards (weights are not committed)
legacy/         the original 2022 code, logs, outputs and report, unchanged
```

## Quickstart

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m pytest -q tests
bash scripts/prepare_data.sh                # downloads MSRP/PAWS/QQP from the HF hub, builds leak-free splits (datasets are not redistributed)
bash scripts/run_all.sh work                # pseudo-labels, tokenizers, 3 seeds x 3 datasets, baselines (sequential; ~1.5 GPU-days on one RTX 2080 Ti)
python scripts/aggregate.py results         # regenerates results/RESULTS.md
```
The reported runs used the same commands (`scripts/make_tasks.py`) executed by 4 parallel GPU workers (`scripts/worker.py`),
with MSRP rerun with a 200-epoch cap after a first 30-epoch run had not converged; `run_all.sh` itself was not run end-to-end.
Evaluate a checkpoint: `bash scripts/evaluate_checkpoint.sh qqp 0 nup_qqp_seed0.pt spm_qqp.model`.
Paraphrase text: `python scripts/translate.py nup_qqp_seed0.pt spm_qqp.model "How do I learn Python fast?"`.
Vocabularies, pseudo-labels and outputs are regenerated by the scripts; no pickles are committed.

## Checkpoints

Seed 0 / 1 / 2 per dataset, fp16 weights, plus one sentencepiece model per dataset. Hashes in `checkpoints/SHA256SUMS`,
model cards in `checkpoints/*.md`. Weights are not in git; links are placeholders until upload.

| file | size MB | sha256 | dataset | seed | link |
|---|---|---|---|---|---|
| nup_msrp_seed0.pt | 97 | `6a4da659c6691ae0c7b027e0ddf8ab4f3768e22ce729625f9e1a401953caeaf4` | msrp | 0 | [release](https://github.com/seshadri-c/Neural-Unsupervised-Paraphrasing/releases/tag/v2.0-checkpoints) |
| nup_msrp_seed1.pt | 97 | `7dd6792e7a5f96451415e6948d5386863160802a9935c36a7f9b9a1b4667bcab` | msrp | 1 | hash only (not uploaded) |
| nup_msrp_seed2.pt | 97 | `8a736b076e190e7d65fcdd3086a0dcba3e6317c4d64d75e545a21d2921412ecd` | msrp | 2 | hash only (not uploaded) |
| nup_paws_seed0.pt | 105 | `05659864871a78875e2c638edfb3ac387c1378a5e7b9ba1d2ae1f54d9b70b9e1` | paws | 0 | [release](https://github.com/seshadri-c/Neural-Unsupervised-Paraphrasing/releases/tag/v2.0-checkpoints) |
| nup_paws_seed1.pt | 105 | `b579dc392976493f1c956b9cfe3486ee98e7553b8e9fc88866a450bd1317de38` | paws | 1 | hash only (not uploaded) |
| nup_paws_seed2.pt | 105 | `1237924d80187e8cbba1b4da61fb5d5756e32817675c00af38f4a89c9ed1770b` | paws | 2 | hash only (not uploaded) |
| nup_qqp_seed0.pt | 105 | `62318726e99b213c410b0588535486214b61997e226cb2e3f01886d12e4eb772` | qqp | 0 | [release](https://github.com/seshadri-c/Neural-Unsupervised-Paraphrasing/releases/tag/v2.0-checkpoints) |
| nup_qqp_seed1.pt | 105 | `5763b7c1115b685502816fc883070ec30683d5e1e780f76d185e1ae9a7155692` | qqp | 1 | hash only (not uploaded) |
| nup_qqp_seed2.pt | 105 | `2e3be598bd027e160dc5565bf1dbf0862d933244a376a7566beeb1b7bbd5a4b6` | qqp | 2 | hash only (not uploaded) |

## Data and licences

MSRP, PAWS and QQP are research datasets with their own licences/terms; they are downloaded by script and not
redistributed here (QQP: Quora terms; PAWS: Google Research; MSRP: Microsoft Research). Models: `facebook/bart-large`
(teacher) and `facebook/bart-base` (supervised reference) are used under their Hugging Face licences (Apache-2.0).
Code in this repository: see the repository licence.

## References

Lewis et al. 2020, BART. Dolan and Brockett 2005, MSRP. Zhang et al. 2019, PAWS. Wang et al. 2019, GLUE (QQP, MRPC).
Sun and Zhou 2012, iBLEU. Post 2018, sacreBLEU. Hegde and Patil 2020, Unsupervised paraphrase generation using
pre-trained language models (the idea this project follows).

## Licence

Code: MIT (see [LICENSE](LICENSE)). Datasets and pretrained models used here keep their own licences; no dataset is redistributed. Trained weights follow the terms of the data they were trained on (see the checkpoint cards).
