import math
import torch
import torch.nn as nn

PAD, UNK, BOS, EOS = 0, 1, 2, 3


class PosEnc(nn.Module):
    def __init__(self, d, maxlen=512):
        super().__init__()
        pe = torch.zeros(maxlen, d)
        pos = torch.arange(maxlen).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class Seq2Seq(nn.Module):
    """Standard encoder-decoder Transformer (6+6 layers, d=512, 8 heads, ff=2048) trained from scratch.
    Shared source/target/output embeddings (single sentencepiece vocab)."""

    def __init__(self, vocab, d=512, heads=8, ff=2048, layers=6, dropout=0.1):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab, d, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, 0, d ** -0.5)
        self.pos = PosEnc(d)
        self.drop = nn.Dropout(dropout)
        self.tr = nn.Transformer(d, heads, layers, layers, ff, dropout, batch_first=True, norm_first=True)
        self.out_bias = nn.Parameter(torch.zeros(vocab))

    def embed(self, x):
        return self.drop(self.pos(self.emb(x) * math.sqrt(self.d)))

    def encode(self, src):
        return self.tr.encoder(self.embed(src), src_key_padding_mask=(src == PAD))

    def decode(self, tgt_in, memory, src):
        L = tgt_in.size(1)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tgt_in.device), 1)
        h = self.tr.decoder(self.embed(tgt_in), memory, tgt_mask=mask, tgt_key_padding_mask=(tgt_in == PAD),
                            memory_key_padding_mask=(src == PAD), tgt_is_causal=False)
        return h @ self.emb.weight.t() + self.out_bias

    def forward(self, src, tgt_in):
        return self.decode(tgt_in, self.encode(src), src)

    @torch.no_grad()
    def greedy(self, src, max_len):
        mem = self.encode(src)
        ys = torch.full((src.size(0), 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, mem, src)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == EOS
            if done.all():
                break
        return ys[:, 1:]
