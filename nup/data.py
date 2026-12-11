"""Dataset preparation with official splits and leakage removal.

Datasets are downloaded from the Hugging Face hub at run time (nothing is committed):
  MSRP  : nyu-mll/glue/mrpc    (official MSRP train = glue train + glue validation; official test = glue test)
  PAWS  : google-research-datasets/paws / labeled_final  (official train / validation(dev) / test)
  QQP   : nyu-mll/glue/qqp     (GLUE train; GLUE validation is split into dev/test, see docs/PROTOCOL.md)

Output per dataset, under <root>/<name>/ :
  train_sents.txt        unlabelled training sentences (no references), leakage-filtered
  dev_sents.txt          sentences used ONLY for the pseudo-pair validation loss
  dev_pairs.jsonl        {"src","ref"} human paraphrase pairs (label==1) for dev reporting
  test_pairs.jsonl       {"src","ref"} human paraphrase pairs (label==1), touched only by final evaluation
  train_pairs_pos.jsonl  human positive train pairs, ONLY used by the supervised reference baseline
  stats.json
"""
import argparse
import hashlib
import json
import os
import random
import re

MIN_WORDS, MAX_WORDS = 6, 50  # train-sentence length filter (old code used >5 words)


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _stable_order(items, key_fn, seed=0):
    return sorted(items, key=lambda x: hashlib.md5((str(seed) + key_fn(x)).encode()).hexdigest())


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _pairs(ds, a, b, positive_only=True):
    out = []
    for r in ds:
        if positive_only and r["label"] != 1:
            continue
        s, t = r[a].strip(), r[b].strip()
        if s and t and norm_key(s) != norm_key(t):
            out.append({"src": s, "ref": t})
    return out


def _dedupe_by_src(pairs):
    seen, out = set(), []
    for p in pairs:
        k = norm_key(p["src"])
        if k in seen:
            continue
        seen.add(k)
        out.append(p)
    return out


def _sentences(ds, a, b):
    out = []
    for r in ds:
        out += [r[a].strip(), r[b].strip()]
    return out


def build(name: str, root: str, seed: int = 0, qqp_train_cap: int = 150000):
    from datasets import load_dataset
    if name == "msrp":
        g = load_dataset("nyu-mll/glue", "mrpc")
        a, b = "sentence1", "sentence2"
        train, dev, test = g["train"], g["validation"], g["test"]
        dev_p, test_p = _pairs(dev, a, b), _pairs(test, a, b)
        dev_s, train_s = _sentences(dev, a, b), _sentences(train, a, b)
        train_pos = _pairs(train, a, b)
    elif name == "paws":
        g = load_dataset("google-research-datasets/paws", "labeled_final")
        a, b = "sentence1", "sentence2"
        train, dev, test = g["train"], g["validation"], g["test"]
        dev_p, test_p = _pairs(dev, a, b), _pairs(test, a, b)
        dev_s = [x for p in dev_p for x in (p["src"], p["ref"])]
        train_s, train_pos = _sentences(train, a, b), _pairs(train, a, b)
    elif name == "qqp":
        g = load_dataset("nyu-mll/glue", "qqp")
        a, b = "question1", "question2"
        train, val = g["train"], g["validation"]
        pos = _dedupe_by_src(_stable_order(_pairs(val, a, b), lambda p: p["src"] + p["ref"], seed))
        dev_p, test_p = pos[:2000], pos[2000:7000]
        dev_s = [x for p in dev_p for x in (p["src"], p["ref"])]
        train_s, train_pos = _sentences(train, a, b), _pairs(train, a, b)
    else:
        raise ValueError(name)
    test_p = _dedupe_by_src(test_p)

    # --- leakage removal: no train sentence may equal any dev/test source or reference ---
    eval_keys = {norm_key(x) for p in dev_p + test_p for x in (p["src"], p["ref"])}
    eval_keys |= {norm_key(x) for x in dev_s}
    n_raw = len(set(map(norm_key, train_s)))
    seen, ts = set(), []
    for s in train_s:
        k = norm_key(s)
        n = len(s.split())
        if k in seen or k in eval_keys or n < MIN_WORDS or n > MAX_WORDS:
            continue
        seen.add(k)
        ts.append(s)
    n_removed_leak = len({norm_key(s) for s in train_s} & eval_keys)
    if name == "qqp" and len(ts) > qqp_train_cap:
        rnd = random.Random(seed)
        ts = rnd.sample(ts, qqp_train_cap)
    train_pos = [p for p in train_pos if norm_key(p["src"]) not in eval_keys and norm_key(p["ref"]) not in eval_keys]
    if name == "qqp":
        train_pos = _dedupe_by_src(train_pos)
    seen_dev, ds = set(), []
    for s in dev_s:
        k = norm_key(s)
        if k in seen_dev or len(s.split()) < 3:
            continue
        seen_dev.add(k)
        ds.append(s)
    dev_s = ds
    # sanity: re-check (hard assertion)
    tk = {norm_key(s) for s in ts}
    assert not (tk & {norm_key(x) for p in test_p for x in (p["src"], p["ref"])}), "train/test overlap"
    assert not (tk & {norm_key(x) for p in dev_p for x in (p["src"], p["ref"])}), "train/dev overlap"
    assert not ({norm_key(p["src"]) for p in test_p} & {norm_key(p["src"]) for p in dev_p}), "dev/test overlap"

    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "train_sents.txt"), "w") as f:
        f.write("\n".join(ts) + "\n")
    with open(os.path.join(d, "dev_sents.txt"), "w") as f:
        f.write("\n".join(dev_s) + "\n")
    _write_jsonl(os.path.join(d, "dev_pairs.jsonl"), dev_p)
    _write_jsonl(os.path.join(d, "test_pairs.jsonl"), test_p)
    _write_jsonl(os.path.join(d, "train_pairs_pos.jsonl"), train_pos)
    stats = dict(dataset=name, train_sentences=len(ts), train_sentences_before_filter=n_raw,
                 train_sentences_equal_to_eval_sentences_removed=n_removed_leak,
                 dev_sentences=len(dev_s), dev_pairs=len(dev_p), test_pairs=len(test_p),
                 train_pos_pairs_for_supervised_baseline=len(train_pos))
    json.dump(stats, open(os.path.join(d, "stats.json"), "w"), indent=1)
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["msrp", "paws", "qqp"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.dataset, a.root, a.seed)
