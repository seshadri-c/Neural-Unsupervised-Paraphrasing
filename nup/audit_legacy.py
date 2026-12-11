"""Numbers behind docs/AUDIT.md. Re-creates the 2020/2022 evaluation conditions on the new data to quantify them.
  --prepare : write the first 125 test sentences (>5 words, sentence1 column) of MSRP/PAWS  -> 500 legacy 'entries'
  --score   : legacy-protocol BLEU (uppercase, \\w+ tokens, cumulative corpus BLEU over the first 500 entries) of
              (copy-input vs pseudo target) and (pseudo target vs source), and test/train sentence overlap
Pseudo targets for the audit sentences come from the same BART pipeline (nup.pseudo)."""
import argparse
import json
import os
import re

import sacrebleu

from .data import norm_key


def legacy_tok(s):
    return " ".join(w for w in re.findall(r"\w+", s.upper()) if w.isalnum())


def lbleu(h, r):  # torchtext-style BLEU: 4-gram, uniform weights, no smoothing, on tokenised uppercase strings
    return sacrebleu.corpus_bleu([legacy_tok(x) for x in h], [[legacy_tok(x) for x in r]], tokenize="none",
                                 smooth_method="none", force=True).score


def prepare(root, work):
    from datasets import load_dataset
    srcs = {"msrp": load_dataset("nyu-mll/glue", "mrpc")["test"]["sentence1"],
            "paws": load_dataset("google-research-datasets/paws", "labeled_final")["test"]["sentence1"]}
    for ds, s in srcs.items():
        s = [x.strip() for x in s if len(x.split()) > 5][:125]
        os.makedirs(os.path.join(work, "audit"), exist_ok=True)
        open(os.path.join(work, "audit", f"{ds}_test125.txt"), "w").write("\n".join(s) + "\n")


def score(root, work, out):
    from .pseudo import load_pairs
    res = {}
    for ds in ("msrp", "paws"):
        pairs, _ = load_pairs(os.path.join(work, "pseudo", "audit_" + ds), drop_identical=False)
        src, tgt = [p[0] for p in pairs], [p[1] for p in pairs]
        res[ds] = {"entries": len(pairs),
                   "legacy_BLEU_copy_input_vs_pseudo_target": round(lbleu(src, tgt), 2),
                   "legacy_BLEU_pseudo_target_is_identical_to_source_frac": round(sum(a.strip() == b.strip() for a, b in pairs) / len(pairs), 3)}
        cp = [json.loads(l) for l in open(os.path.join(root, ds, "test_pairs.jsonl"))]
        res[ds]["sacreBLEU_copy_input_vs_HUMAN_ref_full_test"] = round(
            sacrebleu.corpus_bleu([c["src"] for c in cp], [[c["ref"] for c in cp]]).score, 2)
    from datasets import load_dataset
    for ds, g in (("msrp", load_dataset("nyu-mll/glue", "mrpc")), ("paws", load_dataset("google-research-datasets/paws", "labeled_final"))):
        a, b = "sentence1", "sentence2"
        tr = {norm_key(x) for sp in ("train",) for r in g[sp] for x in (r[a], r[b])}
        if ds == "msrp":
            tr |= {norm_key(x) for r in g["validation"] for x in (r[a], r[b])}
        te = [norm_key(r[a]) for r in g["test"]]
        dv = {norm_key(x) for r in g["validation"] for x in (r[a], r[b])} if ds == "paws" else set()
        res[ds]["test_sentence1_found_in_train_frac"] = round(sum(t in tr for t in te) / len(te), 4)
        if ds == "paws":
            res[ds]["test_sentence1_found_in_dev_frac"] = round(sum(t in dv for t in te) / len(te), 4)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default="results/audit_legacy.json")
    a = ap.parse_args()
    if a.prepare:
        prepare(a.root, a.work)
    if a.score:
        score(a.root, a.work, a.out)
