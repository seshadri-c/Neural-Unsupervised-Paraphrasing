#!/usr/bin/env python3
"""Write the task file consumed by scripts/worker.py:  name<TAB>deps<TAB>command.  usage: make_tasks.py OUT [paws_hours qqp_hours]"""
import sys

out = sys.argv[1]
MAXH = {"msrp": 1.0, "paws": float(sys.argv[2]) if len(sys.argv) > 2 else 3.0, "qqp": float(sys.argv[3]) if len(sys.argv) > 3 else 3.0}
CFG = {  # vocab, dropout, warmup, evals/epoch, patience, max_epochs
    "msrp": (8000, 0.3, 800, 1, 5, 200), "paws": (16000, 0.1, 4000, 2, 3, 30), "qqp": (16000, 0.1, 4000, 3, 3, 30)}
T = []
P = "$PY -m nup"
pre = 'cd $REPO && source scripts/env.sh && '


def add(name, deps, cmd):
    T.append(f"{name}\t{','.join(deps)}\t{pre}{cmd}")


def gen(name, ds, split, sents, shard=0, n=1):
    add(name, [], f"$PY -m nup.pseudo --sents {sents} --out $WORK/pseudo/{ds}/{split} --seed 0 --shard {shard} --nshards {n}")


gen("pseudo_qqp_train_0", "qqp", "train", "$DATA/qqp/train_sents.txt", 0, 2)
gen("pseudo_qqp_train_1", "qqp", "train", "$DATA/qqp/train_sents.txt", 1, 2)
gen("pseudo_paws_train", "paws", "train", "$DATA/paws/train_sents.txt")
gen("pseudo_msrp_train", "msrp", "train", "$DATA/msrp/train_sents.txt")
for d in ("msrp", "paws", "qqp"):
    gen(f"pseudo_{d}_dev", d, "dev", f"$DATA/{d}/dev_sents.txt")
for d in ("msrp", "paws"):
    add(f"pseudo_audit_{d}", [], f"$PY -m nup.pseudo --sents $WORK/audit/{d}_test125.txt --out $WORK/pseudo/audit_{d} --seed 0")
for d in ("msrp", "paws", "qqp"):
    add(f"copy_{d}", [], f"$PY -m nup.baselines --which copy --dataset {d} --data_root $DATA --out $REPO/results/baseline_copy_{d}.json")
for d in ("msrp", "paws", "qqp"):
    tr = ["pseudo/%s/train/DONE_0of2" % d, "pseudo/%s/train/DONE_1of2" % d] if d == "qqp" else [f"pseudo/{d}/train/DONE_0of1"]
    deps = tr + [f"pseudo/{d}/dev/DONE_0of1"]
    V, DR, WU, EV, PAT, ME = CFG[d]
    add(f"spm_{d}", deps, f"$PY -m nup.train --dataset {d} --data_root $DATA --work $WORK --spm_only --vocab {V}")
    for s in range(3):
        add(f"train_{d}_s{s}", [f"spm/{d}.model"] + deps,
            f"$PY -m nup.train --dataset {d} --data_root $DATA --work $WORK --seed {s} --vocab {V} --dropout {DR} --warmup {WU} "
            f"--max_hours {MAXH[d]} --evals_per_epoch {EV} --patience {PAT} --max_epochs {ME} && "
            f"$PY -m nup.evaluate_model --dataset {d} --data_root $DATA --work $WORK --seed {s} --out $REPO/results/ours_{d}_s{s}.json")
for d in ("msrp", "paws", "qqp"):
    add(f"bartzero_{d}", [], f"$PY -m nup.baselines --which bart_zero --dataset {d} --data_root $DATA --out $REPO/results/baseline_bart_zero_{d}.json")
for d, e in (("msrp", 10), ("paws", 4), ("qqp", 2)):
    add(f"bartsup_{d}", [], f"$PY -m nup.baselines --which bart_sup --dataset {d} --data_root $DATA --epochs {e} --out $REPO/results/upper_bart_sup_{d}.json")
add("audit_score", ["pseudo/audit_msrp/DONE_0of1", "pseudo/audit_paws/DONE_0of1"],
    "$PY -m nup.audit_legacy --score --root $DATA --work $WORK --out $REPO/results/audit_legacy.json")
open(out, "w").write("\n".join(T) + "\n")
print(len(T), "tasks ->", out)
