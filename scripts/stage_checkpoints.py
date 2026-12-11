"""Copy best.pt of every run into <out>, write SHA256SUMS, per-checkpoint model cards and checkpoints/README.md.
usage: python scripts/stage_checkpoints.py WORK OUT_DIR"""
import hashlib
import json
import os
import shutil
import sys

work, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


rows, sums = [], []
for run in sorted(os.listdir(os.path.join(work, "runs"))):
    d = os.path.join(work, "runs", run)
    ck = os.path.join(d, "best.pt")
    if not os.path.exists(ck):
        continue
    ds, seed = run.rsplit("_s", 1)
    name = f"nup_{ds}_seed{seed}"
    shutil.copy(ck, os.path.join(out, name + ".pt"))
    shutil.copy(os.path.join(work, "spm", ds + ".model"), os.path.join(out, f"spm_{ds}.model"))
    h = sha(os.path.join(out, name + ".pt"))
    sums.append(f"{h}  {name}.pt")
    log = json.load(open(os.path.join(d, "train_log.json")))
    res_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", f"ours_{ds}_s{seed}.json")
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}
    t = res.get("test", {})
    card = f"""# Model card: {name}

- Task: sentence paraphrase generation (English). Transformer encoder-decoder (6+6 layers, d=512, 8 heads, ff=2048,
  pre-norm, shared embeddings), trained from scratch on (source, BART-large denoised pseudo-target) pairs. No human paraphrase labels.
- Training data: {ds.upper()} official train sentences only (leakage-filtered against dev/test); tokenizer: sentencepiece unigram (spm_{ds}.model).
- Seed {seed}; stopped by: {log['stopped_by']}; best validation pseudo-pair NLL {log['best_valid_nll']:.4f}; train pairs {log['train_pairs']}.
- Test (human references, sacreBLEU): BLEU {t.get('BLEU')}, self-BLEU {t.get('self_BLEU')}, iBLEU(alpha=0.9) {t.get('iBLEU')}.
- Limitations: low absolute BLEU; outputs often copy or lightly edit the input (see self-BLEU); trained on small/narrow domains
  (news / Wikipedia / Quora); weights stored in fp16; not for production use.
- Licences of data used: see README (MSRP, PAWS, QQP are research-only datasets; not redistributed here).
- Evaluate: `python -m nup.evaluate_model --dataset {ds} --seed {seed} ...` (see README).
"""
    open(os.path.join(out, name + ".md"), "w").write(card)
    rows.append((name + ".pt", os.path.getsize(os.path.join(out, name + ".pt")) / 1e6, h, ds, seed))
open(os.path.join(out, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
md = ["# Checkpoints", "", "Weights are not committed. Upload locations: `TBD-after-upload`.", "",
      "| file | size MB | sha256 | dataset | seed | link |", "|---|---|---|---|---|---|"]
for n, s, h, ds, sd in rows:
    md.append(f"| {n} | {s:.0f} | `{h}` | {ds} | {sd} | TBD-after-upload |")
md += ["", "Tokenizers: `spm_<dataset>.model` (one per dataset, shared by seeds). Verify with `sha256sum -c SHA256SUMS`.",
       "Evaluate a checkpoint: place it as `<WORK>/runs/<dataset>_s<seed>/best.pt` and `<WORK>/spm/<dataset>.model`, then run",
       "`python -m nup.evaluate_model --dataset <d> --data_root <DATA> --work <WORK> --seed <s> --out out.json`."]
open(os.path.join(out, "README.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
