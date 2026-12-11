"""Decode DEV and TEST with the best-validation checkpoint (greedy) and score against human references."""
import argparse
import json
import os

import sentencepiece as spm
import torch

from .metrics import evaluate
from .model import EOS, Seq2Seq


def read_pairs(p):
    rows = [json.loads(l) for l in open(p)]
    return [r["src"] for r in rows], [r["ref"] for r in rows]


@torch.no_grad()
def decode(model, sp, srcs, bs=64, device="cuda"):
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    outs = [None] * len(srcs)
    model.eval()
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        ids = [sp.encode(srcs[k])[:120] + [EOS] for k in idx]
        L = max(map(len, ids))
        x = torch.zeros(len(ids), L, dtype=torch.long)
        for j, s in enumerate(ids):
            x[j, :len(s)] = torch.tensor(s)
        with torch.autocast("cuda", dtype=torch.float16):
            y = model.greedy(x.to(device), max_len=int(L * 1.5) + 10).cpu().tolist()
        for k, row in zip(idx, y):
            row = row[:row.index(EOS)] if EOS in row else row
            outs[k] = sp.decode([t for t in row if t > 3])
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert torch.cuda.is_available()
    run = os.path.join(a.work, "runs", f"{a.dataset}_s{a.seed}")
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cuda", weights_only=True)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.work, "spm", f"{a.dataset}.model"))
    model = Seq2Seq(ck["vocab"], dropout=ck["dropout"]).cuda()
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    res = {"system": "pseudo-label Transformer (ours)", "dataset": a.dataset, "seed": a.seed,
           "decoding": "greedy", "checkpoint_step": ck["step"], "best_valid_nll": ck["valid_nll"],
           "train_log": os.path.join("runs", f"{a.dataset}_s{a.seed}", "train_log.json")}
    for split in ("dev", "test"):
        s, r = read_pairs(os.path.join(a.data_root, a.dataset, f"{split}_pairs.jsonl"))
        h = decode(model, sp, s)
        res[split] = evaluate(h, s, r)
        if split == "test":
            with open(os.path.join(run, "test_outputs.jsonl"), "w") as f:
                for x, y, z in zip(s, h, r):
                    f.write(json.dumps({"src": x, "hyp": y, "ref": z}, ensure_ascii=False) + "\n")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("dev", "test")}))


if __name__ == "__main__":
    main()
