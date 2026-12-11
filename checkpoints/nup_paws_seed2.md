# Model card: nup_paws_seed2

- Task: sentence paraphrase generation (English). Transformer encoder-decoder (6+6 layers, d=512, 8 heads, ff=2048,
  pre-norm, shared embeddings), trained from scratch on (source, BART-large denoised pseudo-target) pairs. No human paraphrase labels.
- Training data: PAWS official train sentences only (leakage-filtered against dev/test); tokenizer: sentencepiece unigram (spm_paws.model).
- Seed 2; stopped by: early_stop; best validation pseudo-pair NLL 1.0915; train pairs 156647.
- Test (human references, sacreBLEU): BLEU 59.994, self-BLEU 90.558, iBLEU(alpha=0.9) 44.939.
- Limitations: low absolute BLEU; outputs often copy or lightly edit the input (see self-BLEU); trained on small/narrow domains
  (news / Wikipedia / Quora); weights stored in fp16; not for production use.
- Licences of data used: see README (MSRP, PAWS, QQP are research-only datasets; not redistributed here).
- Evaluate: `python -m nup.evaluate_model --dataset paws --seed 2 ...` (see README).
