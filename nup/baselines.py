"""Baselines, all scored exactly like the main system (human references, sacreBLEU):
  copy        : output = input
  bart_zero   : zero-shot BART-large denoising of the corrupted TEST source (same 4 corruptions as the pseudo-label
                pipeline, i.e. the teacher itself; no training). Reported per corruption and averaged.
  bart_sup    : UPPER REFERENCE ONLY. facebook/bart-base fine-tuned with human paraphrase pairs (labelled supervision,
                which our method does not use). Checkpoint chosen by validation loss.
"""
import argparse
import json
import os
import random

import numpy as np
import torch

from .corrupt import STRATEGIES, corrupt
from .metrics import evaluate


def read_pairs(p):
    rows = [json.loads(l) for l in open(p)]
    return [r["src"] for r in rows], [r["ref"] for r in rows]


def run_copy(data_root, ds):
    out = {"system": "copy-input", "dataset": ds}
    for split in ("dev", "test"):
        s, r = read_pairs(os.path.join(data_root, ds, f"{split}_pairs.jsonl"))
        out[split] = evaluate(list(s), s, r)
    return out


def run_bart_zero(data_root, ds, seed):
    from .pseudo import denoise, load_bart
    tok, model = load_bart()
    out = {"system": "BART-large zero-shot denoise (teacher)", "dataset": ds, "seed": seed, "decoding": "greedy"}
    for split in ("dev", "test"):
        s, r = read_pairs(os.path.join(data_root, ds, f"{split}_pairs.jsonl"))
        rng = np.random.default_rng(seed + 12345)
        cor = [corrupt(x, rng) for x in s]
        per = {}
        for k, st in enumerate(STRATEGIES):
            h = denoise(tok, model, [c[k] for c in cor])
            per[st] = evaluate(h, s, r)
        keys = ["BLEU", "self_BLEU", "iBLEU", "exact_copy_rate", "len_ratio_hyp_over_ref"]
        per["mean_over_corruptions"] = {k: round(float(np.mean([per[st][k] for st in STRATEGIES])), 3) for k in keys}
        per["mean_over_corruptions"]["ibleu_alpha"] = per["masking"]["ibleu_alpha"]
        per["mean_over_corruptions"]["n"] = per["masking"]["n"]
        out[split] = per["mean_over_corruptions"]
        out[split + "_per_corruption"] = {st: per[st] for st in STRATEGIES}
    return out


def run_bart_sup(data_root, ds, seed, epochs, lr=5e-5, bs=32, max_train=100000):
    from transformers import AutoTokenizer, BartForConditionalGeneration
    assert torch.cuda.is_available()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained("facebook/bart-base")
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-base").cuda()
    tr = [json.loads(l) for l in open(os.path.join(data_root, ds, "train_pairs_pos.jsonl"))]
    random.Random(seed).shuffle(tr)
    tr = tr[:max_train]
    dv_s, dv_r = read_pairs(os.path.join(data_root, ds, "dev_pairs.jsonl"))
    te_s, te_r = read_pairs(os.path.join(data_root, ds, "test_pairs.jsonl"))

    def enc(src, ref):
        x = tok(src, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        y = tok(text_target=ref, return_tensors="pt", padding=True, truncation=True, max_length=128).input_ids.to("cuda")
        y[y == tok.pad_token_id] = -100
        return x, y

    @torch.no_grad()
    def dev_loss():
        model.eval(); tot, n = 0.0, 0
        for i in range(0, len(dv_s), 64):
            x, y = enc(dv_s[i:i + 64], dv_r[i:i + 64])
            with torch.autocast("cuda", dtype=torch.float16):
                l = model(**x, labels=y).loss
            tot += l.item() * len(dv_s[i:i + 64]); n += len(dv_s[i:i + 64])
        model.train(); return tot / n

    @torch.no_grad()
    def gen(src):
        model.eval(); out = []
        order = sorted(range(len(src)), key=lambda i: len(src[i])); res = [None] * len(src)
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            x = tok([src[k] for k in idx], return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                g = model.generate(**x, num_beams=4, max_new_tokens=int(x["input_ids"].shape[1] * 1.5) + 8, early_stopping=True)
            for k, d in zip(idx, tok.batch_decode(g, skip_special_tokens=True)):
                res[k] = d.strip()
        model.train(); return res

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * (len(tr) // bs + 1)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 200, max(0.0, (steps - s) / steps)))
    scaler = torch.amp.GradScaler()
    best, best_state, log = 1e9, None, []
    model.train()
    for ep in range(epochs):
        random.Random(seed + ep).shuffle(tr)
        for i in range(0, len(tr), bs):
            b = tr[i:i + bs]
            x, y = enc([r["src"] for r in b], [r["ref"] for r in b])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**x, labels=y).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        v = dev_loss(); log.append({"epoch": ep + 1, "dev_loss": v}); print(log[-1], flush=True)
        if v < best:
            best = v; best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"system": "UPPER REFERENCE: supervised BART-base fine-tune on human pairs", "dataset": ds, "seed": seed,
            "decoding": "beam 4", "train_pairs_used": len(tr), "epochs_max": epochs, "log": log,
            "dev": evaluate(gen(dv_s), dv_s, dv_r), "test": evaluate(gen(te_s), te_s, te_r)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["copy", "bart_zero", "bart_sup"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    if a.which == "copy":
        r = run_copy(a.data_root, a.dataset)
    elif a.which == "bart_zero":
        r = run_bart_zero(a.data_root, a.dataset, a.seed)
    else:
        r = run_bart_sup(a.data_root, a.dataset, a.seed, a.epochs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps({k: r[k] for k in ("dev", "test") if k in r}))
