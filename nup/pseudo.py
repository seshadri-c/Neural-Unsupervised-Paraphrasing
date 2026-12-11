"""Pseudo-target generation: corrupt each sentence 4 ways and let pretrained BART (HF) denoise it."""
import argparse
import json
import os
import time

import numpy as np
import torch

from .corrupt import STRATEGIES, corrupt

BART = "facebook/bart-large"  # same family as the original fairseq bart.large; see docs/PROTOCOL.md


def load_bart(name=BART):
    from transformers import AutoTokenizer, BartForConditionalGeneration
    assert torch.cuda.is_available(), "CUDA required (no silent CPU fallback)"
    tok = AutoTokenizer.from_pretrained(name)
    model = BartForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    return tok, model


def _gen(tok, model, batch, num_beams, max_input):
    """Generate for one batch; on CUDA OOM split the batch in half and retry."""
    try:
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input).to("cuda")
        gen = model.generate(**enc, num_beams=num_beams, no_repeat_ngram_size=0, early_stopping=True,
                             max_new_tokens=int(enc["input_ids"].shape[1] * 1.5) + 8, min_length=0, length_penalty=1.0)
        return tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(batch) // 2
        return _gen(tok, model, batch[:h], num_beams, max_input) + _gen(tok, model, batch[h:], num_beams, max_input)


@torch.no_grad()
def denoise(tok, model, texts, max_tokens=8000, num_beams=1, max_input=128):
    """Return BART reconstructions for `texts`, preserving order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    i = 0
    while i < len(order):
        j = i
        longest = 0
        while j < len(order) and (j - i + 1) * max(longest, len(texts[order[j]]) // 3 + 4) <= max_tokens:
            longest = max(longest, len(texts[order[j]]) // 3 + 4)
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        for k, d in zip(idx, _gen(tok, model, [texts[k] for k in idx], num_beams, max_input)):
            outs[k] = d.strip()
        i = j
    return outs


def run(sent_file, out_dir, seed, chunk=20000, num_beams=1, limit=None, shard=0, nshards=1):
    os.makedirs(out_dir, exist_ok=True)
    sents = [l.rstrip("\n") for l in open(sent_file) if l.strip()]
    if limit:
        sents = sents[:limit]
    tok, model = load_bart()
    t0 = time.time()
    for c in range(0, len(sents), chunk):
        path = os.path.join(out_dir, f"chunk_{c // chunk:04d}.jsonl")
        if os.path.exists(path) or (c // chunk) % nshards != shard:
            continue
        part = sents[c:c + chunk]
        rng = np.random.default_rng(seed * 1000003 + c)
        corr, meta = [], []
        for s in part:
            for st, cs in zip(STRATEGIES, corrupt(s, rng)):
                corr.append(cs)
                meta.append((s, st))
        gen = denoise(tok, model, corr, num_beams=num_beams)
        with open(path + ".tmp", "w") as f:
            for (s, st), cs, g in zip(meta, corr, gen):
                f.write(json.dumps({"src": s, "type": st, "corrupted": cs, "tgt": g}, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        print(f"chunk {c // chunk} done, {time.time() - t0:.0f}s elapsed, {len(part) * 4} pairs", flush=True)
    open(os.path.join(out_dir, f"DONE_{shard}of{nshards}"), "w").write("ok\n")


def load_pairs(pseudo_dir, drop_identical=True):
    pairs, n = [], 0
    for fn in sorted(os.listdir(pseudo_dir)):
        if not fn.startswith("chunk_") or fn.endswith(".tmp"):
            continue
        for l in open(os.path.join(pseudo_dir, fn)):
            r = json.loads(l)
            n += 1
            if not r["tgt"]:
                continue
            if drop_identical and r["tgt"].strip() == r["src"].strip():
                continue
            pairs.append((r["src"], r["tgt"]))
    return pairs, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sents", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    run(a.sents, a.out, a.seed, chunk=a.chunk, num_beams=a.beams, limit=a.limit, shard=a.shard, nshards=a.nshards)
