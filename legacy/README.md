# Neural Unsupervised Paraphrasing

Paraphrase generation without human-annotated paraphrase pairs. Source sentences are corrupted in four ways, a pretrained BART model denoises them to produce pseudo ground-truth paraphrases, and a sequence-to-sequence Transformer is then trained from scratch on the resulting (source, pseudo-paraphrase) pairs. Course project for Introduction to NLP (CS7.401, Spring 2022) at IIIT Hyderabad.

![Pipeline](docs/pipeline.png)

## Problem statement

Given a sentence S, learn a transformation P such that P(S) = T, where T is a paraphrase of S with the same meaning but a different surface form, without relying on labelled paraphrase data.

## Method

1. **Corruption** (`prepare_dataset.py`): every source sentence is corrupted by four strategies: token masking, token deletion, text infilling (span lengths from a gamma distribution, value 2) and document rotation.
2. **Pseudo ground truth:** the corrupted sentences are fed to a pretrained BART model (loaded from fairseq / Hugging Face, in eval mode), which reconstructs them. The denoised outputs are used as targets, paired with the original source sentence.
3. **Transformer from scratch:** a standard encoder-decoder Transformer (N=6 layers, d_model=512, d_ff=2048, 8 heads, dropout 0.1; `make_transformer_model.py`, `transformer/`) is trained on the pairs with teacher forcing, source/target padding and subsequent masks, label smoothing, KL-divergence loss and the Noam learning-rate schedule (4000 warm-up steps). Training used 4 GPUs with `nn.DataParallel`, batch size 64.

## Datasets

| Dataset | Train sentences | Valid / Test | Vocab |
|---|---|---|---|
| QQP (Quora Question Pairs) | 404,290 | no official split | 73,948 |
| PAWS-wiki-final | 49,401 | 8,000 / 8,000 | 35,583 |
| MSRP (Microsoft Research Paraphrase Corpus) | 5,803 (train + test) | split available | 21,608 |

## Results

Numbers as reported in the project report:

| Dataset | Test BLEU | Best checkpoint |
|---|---|---|
| MSR Paraphrase | 53.439 | 278 |
| PAWS | 7.312 | 72 |
| QQP | 7.31 (after a single epoch only) | - |

Training and validation loss for MSR (left) and PAWS (right); the PAWS loss was still decreasing when training stopped, so further training is expected to help:

![Train and validation loss on MSR and PAWS](docs/train_valid_loss_msr_paws.png)

Example MSR outputs from the report (uppercased, punctuation removed by the preprocessing):

- Target: `FEDERAL AGENTS SAID YESTERDAY THEY ARE INVESTIGATING THEFT OF 1 200 OF AN EXPLOSIVE CHEMICAL FROM`
- Predicted: `FEDERAL AGENTS SAID YESTERDAY THEY ARE INVESTIGATING THE THEFT OF A TOTAL OF 1 200 POUNDS`

QQP could only be trained for one epoch because of time and compute limits. The report also notes that the PAWS BLEU line is written as "MSR Paraphrase" in the text, but it sits in the PAWS results section with PAWS checkpoint 72.

## Repository structure

```
prepare_dataset.py        corrupt source sentences (4 strategies) and save source / corrupted files
test.py                   BART (fairseq) loading / sanity checks
make_vocab.py, make_vocab_new.py   word <-> integer vocabularies (*.pickle)
data_loader*.py           batching, padding and masks for MSR / PAWS / QQP
make_transformer_model.py, transformer/   encoder-decoder Transformer
label_smoothing.py, loss_backprop.py, optimizer.py   label smoothing, loss, Noam optimiser
train.py, train_msr.py, train_paws.py, train_qqp.py   training scripts per dataset
msr_inference.py, paws_inference.py, qqp_inference.py  decoding and sample outputs
*_train.sh                job scripts that launch the training scripts (add your own scheduler directives / environment)
make_plot.py, *_train_loss.png, *_valid_loss.txt       loss curves and their raw values
outputs*/                 saved test predictions
Reports & Presentations/  project report and slides
docs/                     figures used in this README
```

## How to run

The repo has no requirements file; the steps below are inferred from the scripts.

```bash
pip install torch pandas numpy tqdm matplotlib fairseq   # BART via torch.hub (pytorch/fairseq, bart.large)
# 1. corrupt a dataset (tab-separated file, sentence column given by --col)
python prepare_dataset.py -d <dataset.tsv> -s <source_out> -c <corrupted_out> --col <n>
# 2. run BART on the corrupted sentences to create pseudo targets (see test.py for loading BART)
# 3. build vocabularies and train, e.g. for MSR
python make_vocab.py
python train_msr.py          # or train_paws.py / train_qqp.py
python msr_inference.py      # decode test sentences
```

The BART generation step is not provided as a standalone script, and data and vocab paths inside the scripts are relative (`data/prepared_data/...`), and checkpoints are written to `./checkpoints` and `./checkpoints_backup`; adjust them if your layout differs.

## Report and slides

- [Project report (PDF)](https://github.com/seshadri-c/Neural-Unsupervised-Paraphrasing/blob/main/Reports%20%26%20Presentations/IIITH_NLP_Project.pdf)
- [Presentation (PDF)](https://github.com/seshadri-c/Neural-Unsupervised-Paraphrasing/blob/main/Reports%20%26%20Presentations/Neural%20Unsupervised%20Paraphrasing.pdf)
- [Presentation (PPTX)](https://github.com/seshadri-c/Neural-Unsupervised-Paraphrasing/blob/main/Reports%20%26%20Presentations/Neural%20Unsupervised%20Paraphrasing.pptx)

## Authors

Seshadri Mazumder, IIIT Hyderabad, with Zeeshan Khan and K. N. Amruth Sagar (team "Confidant-tri-gram"; instructor Prof. Manish Srivastava).

More work: [seshadri-c.github.io](https://seshadri-c.github.io)
