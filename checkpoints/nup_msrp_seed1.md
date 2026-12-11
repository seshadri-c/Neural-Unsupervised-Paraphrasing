# Model card: nup_msrp_seed1

- Task: sentence paraphrase generation (English). Transformer encoder-decoder (6+6 layers, d=512, 8 heads, ff=2048,
  pre-norm, shared embeddings), trained from scratch on (source, BART-large denoised pseudo-target) pairs. No human paraphrase labels.
- Training data: MSRP official train sentences only (leakage-filtered against dev/test); tokenizer: sentencepiece unigram (spm_msrp.model).
- Seed 1; stopped by: early_stop; best validation pseudo-pair NLL 1.1735; train pairs 26691.
- Test (human references, sacreBLEU): BLEU 43.636, self-BLEU 91.066, iBLEU(alpha=0.9) 30.166.
- Limitations: low absolute BLEU; outputs often copy or lightly edit the input (see self-BLEU); trained on small/narrow domains
  (news / Wikipedia / Quora); weights stored in fp16; not for production use.
- Licences of data used: see README (MSRP, PAWS, QQP are research-only datasets; not redistributed here).
- Evaluate: `python -m nup.evaluate_model --dataset msrp --seed 1 ...` (see README).
