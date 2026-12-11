"""Evaluation against HUMAN reference paraphrases (sacreBLEU), plus copy-ness metrics."""
import sacrebleu

IBLEU_ALPHA = 0.9  # iBLEU = alpha*BLEU(hyp, ref) - (1-alpha)*BLEU(hyp, src)  (Sun & Zhou 2012); alpha stated in every result


_BLEU = sacrebleu.BLEU()  # sacreBLEU defaults: 13a tokenisation, case-sensitive, exp smoothing


def bleu(hyps, refs):
    return _BLEU.corpus_score(hyps, [refs]).score


def evaluate(hyps, srcs, refs, alpha=IBLEU_ALPHA):
    assert len(hyps) == len(srcs) == len(refs)
    b = bleu(hyps, refs)
    sb = bleu(hyps, srcs)
    copy = sum(h.strip() == s.strip() for h, s in zip(hyps, srcs)) / len(hyps)
    ratio = sum(len(h.split()) for h in hyps) / max(1, sum(len(r.split()) for r in refs))
    return {"BLEU": round(b, 3), "self_BLEU": round(sb, 3), "iBLEU": round(alpha * b - (1 - alpha) * sb, 3),
            "ibleu_alpha": alpha, "exact_copy_rate": round(copy, 4), "len_ratio_hyp_over_ref": round(ratio, 3),
            "n": len(hyps), "sacrebleu_signature": str(_BLEU.get_signature())}
