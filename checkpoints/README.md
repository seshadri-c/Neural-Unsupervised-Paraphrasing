# Checkpoints

Weights are not committed. Upload locations: hash only (not uploaded).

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

Tokenizers: `spm_<dataset>.model` (one per dataset, shared by seeds). Verify with `sha256sum -c SHA256SUMS`.
Evaluate a checkpoint: place it as `<WORK>/runs/<dataset>_s<seed>/best.pt` and `<WORK>/spm/<dataset>.model`, then run
`python -m nup.evaluate_model --dataset <d> --data_root <DATA> --work <WORK> --seed <s> --out out.json`.
