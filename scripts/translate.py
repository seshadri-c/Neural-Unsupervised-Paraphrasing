"""Paraphrase sentences with a trained checkpoint. usage: python scripts/translate.py CKPT SPM "sentence one" "sentence two" """
import sys
import torch
import sentencepiece as spm
from nup.model import Seq2Seq
from nup.evaluate_model import decode

ck = torch.load(sys.argv[1], map_location="cuda", weights_only=True)
sp = spm.SentencePieceProcessor(model_file=sys.argv[2])
m = Seq2Seq(ck["vocab"], dropout=ck["dropout"]).cuda()
m.load_state_dict({k: v.float() for k, v in ck["model"].items()})
for s, h in zip(sys.argv[3:], decode(m, sp, sys.argv[3:])):
    print(f"{s}\n  -> {h}")
