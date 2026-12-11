"""Train the from-scratch Transformer on (source, BART pseudo target) pairs. Model selection = validation
pseudo-pair loss only. The test split is touched exactly once, after training, by nup.evaluate_model."""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from .model import BOS, EOS, PAD, Seq2Seq
from .pseudo import load_pairs


def train_spm(pairs, prefix, vocab):
    txt = prefix + ".txt"
    with open(txt, "w") as f:
        for s, t in pairs:
            f.write(s + "\n" + t + "\n")
    spm.SentencePieceTrainer.train(input=txt, model_prefix=prefix, vocab_size=vocab, model_type="unigram",
                                   character_coverage=1.0, pad_id=PAD, unk_id=1, bos_id=BOS, eos_id=EOS,
                                   input_sentence_size=2000000, shuffle_input_sentence=True, minloglevel=2)
    os.remove(txt)


def encode_pairs(sp, pairs, maxlen=128):
    out = []
    for s, t in pairs:
        a, b = sp.encode(s), sp.encode(t)
        if 0 < len(a) <= maxlen and 0 < len(b) <= maxlen:
            out.append((a + [EOS], [BOS] + b + [EOS]))
    return out


def batches(data, max_tokens, shuffle, rng):
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
        chunks = [sorted(idx[i:i + 100000], key=lambda k: max(len(data[k][0]), len(data[k][1]))) for i in range(0, len(idx), 100000)]
        idx = [k for c in chunks for k in c]
    else:
        idx.sort(key=lambda k: max(len(data[k][0]), len(data[k][1])))
    out, cur, mx = [], [], 0
    for k in idx:
        m = max(mx, len(data[k][0]), len(data[k][1]))
        if cur and m * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, m = [], max(len(data[k][0]), len(data[k][1]))
        cur.append(k)
        mx = m
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate(data, b, dev):
    S = max(len(data[k][0]) for k in b)
    T = max(len(data[k][1]) for k in b)
    src = torch.full((len(b), S), PAD, dtype=torch.long)
    tgt = torch.full((len(b), T), PAD, dtype=torch.long)
    for i, k in enumerate(b):
        src[i, :len(data[k][0])] = torch.tensor(data[k][0])
        tgt[i, :len(data[k][1])] = torch.tensor(data[k][1])
    return src.to(dev), tgt.to(dev)


def loss_fn(model, src, tgt, smoothing):
    logits = model(src, tgt[:, :-1]).float()
    gold = tgt[:, 1:]
    lp = F.log_softmax(logits, -1)
    nll = -lp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    smooth = -lp.mean(-1)
    mask = gold != PAD
    loss = ((1 - smoothing) * nll + smoothing * smooth)[mask].sum()
    return loss, (nll * mask).sum().item(), mask.sum().item()


@torch.no_grad()
def valid_nll(model, data, max_tokens, dev):
    model.eval()
    tot, n = 0.0, 0
    for b in batches(data, max_tokens, False, None):
        src, tgt = collate(data, b, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            _, nll, nt = loss_fn(model, src, tgt, 0.0)
        tot += nll
        n += nt
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--work", required=True, help="dir with pseudo/{train,dev}; outputs go to <work>/runs/<dataset>_s<seed>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=16000)
    ap.add_argument("--max_tokens", type=int, default=9000)
    ap.add_argument("--max_epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3, help="evals without validation improvement before stopping")
    ap.add_argument("--evals_per_epoch", type=int, default=1)
    ap.add_argument("--peak_lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--max_hours", type=float, default=10.0)
    ap.add_argument("--spm_only", action="store_true", help="only train the shared sentencepiece model, then exit")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    dev = "cuda"
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    run = os.path.join(a.work, "runs", f"{a.dataset}_s{a.seed}")
    os.makedirs(run, exist_ok=True)
    tr_pairs, n_raw = load_pairs(os.path.join(a.work, "pseudo", a.dataset, "train"))
    dv_pairs, _ = load_pairs(os.path.join(a.work, "pseudo", a.dataset, "dev"))
    # one shared tokenizer per dataset (trained on TRAIN pseudo pairs only), independent of seed
    spm_prefix = os.path.join(a.work, "spm", f"{a.dataset}")
    os.makedirs(os.path.dirname(spm_prefix), exist_ok=True)
    if not os.path.exists(spm_prefix + ".model"):
        train_spm(tr_pairs, spm_prefix, a.vocab)
    if a.spm_only:
        return
    sp = spm.SentencePieceProcessor(model_file=spm_prefix + ".model")
    tr, dv = encode_pairs(sp, tr_pairs), encode_pairs(sp, dv_pairs)
    print(f"train pairs {len(tr)} (generated {n_raw}, identical-to-source dropped) dev pairs {len(dv)}", flush=True)
    model = Seq2Seq(sp.get_piece_size(), dropout=a.dropout).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.peak_lr, betas=(0.9, 0.98), eps=1e-9)
    sched = lambda s: a.peak_lr * min((s + 1) / a.warmup, math.sqrt(a.warmup / (s + 1)))  # warmup then inverse-sqrt
    scaler = torch.amp.GradScaler()
    rng = random.Random(a.seed)
    best, bad, step, log, t0 = float("inf"), 0, 0, [], time.time()
    stop = False
    for ep in range(a.max_epochs):
        bl = batches(tr, a.max_tokens, True, rng)
        per = max(1, len(bl) // a.evals_per_epoch)
        tl, tn = 0.0, 0
        for bi, b in enumerate(bl):
            src, tgt = collate(tr, b, dev)
            for g in opt.param_groups:
                g["lr"] = sched(step)
            with torch.autocast("cuda", dtype=torch.float16):
                loss, nll, nt = loss_fn(model, src, tgt, a.smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss / nt).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            step += 1; tl += nll; tn += nt
            if (bi + 1) % per == 0 or bi + 1 == len(bl):
                v = valid_nll(model, dv, a.max_tokens, dev)
                rec = dict(epoch=ep + (bi + 1) / len(bl), step=step, train_nll=tl / tn, valid_nll=v,
                           valid_ppl=math.exp(v), hours=(time.time() - t0) / 3600)
                log.append(rec); print(json.dumps(rec), flush=True)
                tl, tn = 0.0, 0
                if v < best - 1e-4:
                    best, bad = v, 0
                    torch.save({"model": {k: x.half() for k, x in model.state_dict().items()}, "vocab": sp.get_piece_size(),
                                "dropout": a.dropout, "step": step, "valid_nll": v}, os.path.join(run, "best.pt"))
                else:
                    bad += 1
                    if bad >= a.patience:
                        stop = True
                if (time.time() - t0) / 3600 > a.max_hours:
                    stop = True
                if stop:
                    break
        if stop:
            break
    reason = "early_stop" if bad >= a.patience else ("time_limit" if (time.time() - t0) / 3600 > a.max_hours else "max_epochs")
    json.dump({"args": vars(a), "log": log, "best_valid_nll": best, "stopped_by": reason, "train_pairs": len(tr)},
              open(os.path.join(run, "train_log.json"), "w"), indent=1)
    print("TRAIN_DONE", reason, best, flush=True)


if __name__ == "__main__":
    main()
