#!/usr/bin/env python3
"""GPU worker for a SLURM cluster whose scratch disks are node-local.

A shared "hub" host  holds the canonical work dir (data, pseudo-labels, tokenizers, runs) and
the task list. Every worker (one per GPU job) stages the venv/code/data/model cache from the hub to its node,
then repeatedly picks a task whose dependencies exist on the hub, claims it atomically (mkdir on the hub),
pulls the needed files, runs it, and pushes results back.  usage: worker.py HUB ROOT TASKFILE
ROOT is the same absolute path on hub and nodes. Task file lines: name<TAB>deps(comma-separated, relative to WORK)<TAB>shell command."""
import os
import subprocess
import sys
import time

hub, ROOT, taskfile = sys.argv[1:4]
WORK, REPO, LOCKS = f"{ROOT}/work", f"{ROOT}/repo", f"{ROOT}/work/locks"


def sh(cmd, check=False):
    return subprocess.run(cmd, shell=True, executable="/bin/bash", stdin=subprocess.DEVNULL).returncode


def hubq(cmd):
    r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", hub, cmd], capture_output=True, text=True)
    return r.returncode, r.stdout


def stage():
    os.makedirs(WORK, exist_ok=True)
    for sub in ("venv", "repo"):
        assert sh(f"rsync -a --delete {hub}:{ROOT}/{sub}/ {ROOT}/{sub}/") == 0
    assert sh(f"rsync -a {hub}:{WORK}/ {WORK}/ --exclude runs --exclude locks --exclude smoke") == 0


def pull():
    return sh(f"rsync -a {hub}:{WORK}/ {WORK}/ --exclude runs --exclude locks --exclude smoke --exclude hf_cache")


def push():
    a = sh(f"rsync -a {WORK}/ {hub}:{WORK}/ --exclude hf_cache --exclude data --exclude locks --exclude '*.tmp'")
    b = sh(f"rsync -a {REPO}/results/ {hub}:{REPO}/results/")
    return a or b


def main():
    stage()
    env = (f"export PATH={ROOT}/venv/bin:$PATH PY=python WORK={WORK} REPO={REPO} HF_HUB_OFFLINE=1 "
           f"CUDA_DEVICE_ORDER=PCI_BUS_ID; cd {REPO}; source scripts/env.sh; ")
    assert sh(env + "python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'") == 0, "no CUDA"
    sh(env + "nvidia-smi --query-gpu=index,name --format=csv; hostname")
    name = subprocess.run(env + "python -c 'import torch;print(torch.cuda.get_device_name(0))'", shell=True, executable="/bin/bash",
                          capture_output=True, text=True).stdout.strip()
    assert "1080" not in name, f"GTX 1080 Ti has no fast fp16; refusing to run on {name}"
    while True:
        _, txt = hubq(f"cat {taskfile}")
        tasks = [l.split("\t") for l in txt.splitlines() if l.strip()]
        _, claimed = hubq(f"ls {LOCKS} 2>/dev/null")
        claimed = set(claimed.split())
        todo = [t for t in tasks if t[0] not in claimed]
        if not todo:
            break
        ran = False
        for name, deps, cmd in todo:
            ok = all(hubq(f"test -e {WORK}/{d}")[0] == 0 for d in deps.split(",") if d)
            if not ok:
                continue
            if hubq(f"mkdir -p {LOCKS} && mkdir {LOCKS}/{name}")[0] != 0:
                continue
            print(f"[{time.strftime('%T')}] START {name}", flush=True)
            pull()
            rc = sh(env + cmd)
            push()
            hubq(f"echo {rc} > {LOCKS}/{name}/rc")
            print(f"[{time.strftime('%T')}] END {name} rc={rc}", flush=True)
            ran = True
            break
        if not ran:
            time.sleep(60)
    print("WORKER_DONE", flush=True)


main()
