# Model card: nup_qqp_seed1

- Task: sentence paraphrase generation (English). Transformer encoder-decoder (6+6 layers, d=512, 8 heads, ff=2048,
  pre-norm, shared embeddings), trained from scratch on (source, BART-large denoised pseudo-target) pairs. No human paraphrase labels.
- Training data: QQP official train sentences only (leakage-filtered against dev/test); tokenizer: sentencepiece unigram (spm_qqp.model).
- Seed 1; stopped by: early_stop; best validation pseudo-pair NLL 0.8782; train pairs 537273.
- Test (human references, sacreBLEU): BLEU 18.087, self-BLEU 59.93, iBLEU(alpha=0.9) 10.286.
- Limitations: low absolute BLEU; outputs often copy or lightly edit the input (see self-BLEU); trained on small/narrow domains
  (news / Wikipedia / Quora); weights stored in fp16; not for production use.
- Licences of data used: see README (MSRP, PAWS, QQP are research-only datasets; not redistributed here).
- Evaluate: `python -m nup.evaluate_model --dataset qqp --seed 1 ...` (see README).
