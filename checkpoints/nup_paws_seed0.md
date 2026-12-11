# Model card: nup_paws_seed0

- Task: sentence paraphrase generation (English). Transformer encoder-decoder (6+6 layers, d=512, 8 heads, ff=2048,
  pre-norm, shared embeddings), trained from scratch on (source, BART-large denoised pseudo-target) pairs. No human paraphrase labels.
- Training data: PAWS official train sentences only (leakage-filtered against dev/test); tokenizer: sentencepiece unigram (spm_paws.model).
- Seed 0; stopped by: early_stop; best validation pseudo-pair NLL 1.0824; train pairs 156647.
- Test (human references, sacreBLEU): BLEU 56.413, self-BLEU 84.741, iBLEU(alpha=0.9) 42.297.
- Limitations: low absolute BLEU; outputs often copy or lightly edit the input (see self-BLEU); trained on small/narrow domains
  (news / Wikipedia / Quora); weights stored in fp16; not for production use.
- Licences of data used: see README (MSRP, PAWS, QQP are research-only datasets; not redistributed here).
- Evaluate: `python -m nup.evaluate_model --dataset paws --seed 0 ...` (see README).
