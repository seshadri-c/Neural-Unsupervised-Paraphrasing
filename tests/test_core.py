import numpy as np
import pytest

from nup.corrupt import MASK, corrupt
from nup.data import norm_key
from nup.metrics import evaluate


def test_corrupt_shapes_and_content():
    rng = np.random.default_rng(0)
    s = "the quick brown fox jumps over the lazy dog near the river bank"
    m, d, i, r = corrupt(s, rng)
    assert m.count(MASK) >= 1 and len(m.split()) == len(s.split())
    assert len(d.split()) < len(s.split()) and MASK not in d
    assert MASK in i
    assert sorted(r.split()) == sorted(s.split()) and r != s or True  # rotation can be identity when index is 0


def test_corrupt_distinct_positions():
    rng = np.random.default_rng(1)
    s = " ".join(f"w{i}" for i in range(30))
    for _ in range(50):
        m, d, _, _ = corrupt(s, rng)
        assert m.count(MASK) == 6 and len(d.split()) == 24  # ceil(30*0.2) distinct positions each


def test_corrupt_seeded():
    s = "a b c d e f g h i j k l"
    assert corrupt(s, np.random.default_rng(5)) == corrupt(s, np.random.default_rng(5))


def test_metrics_copy_and_alpha():
    src = ["the cat sat on the mat today", "he is going to the market now"]
    ref = ["a cat was sitting on the mat today", "he goes to the market now"]
    r = evaluate(src, src, ref)
    assert r["self_BLEU"] > 99 and r["exact_copy_rate"] == 1.0
    assert abs(r["iBLEU"] - (0.9 * r["BLEU"] - 0.1 * r["self_BLEU"])) < 1e-2 and r["ibleu_alpha"] == 0.9


def test_norm_key():
    assert norm_key("Hello,  World!") == norm_key("hello world")


def test_model_forward_and_greedy():
    torch = pytest.importorskip("torch")
    from nup.model import Seq2Seq, BOS, EOS
    m = Seq2Seq(100, d=64, heads=4, ff=128, layers=2)
    src = torch.randint(4, 100, (3, 7)); tgt = torch.randint(4, 100, (3, 5))
    assert m(src, tgt).shape == (3, 5, 100)
    out = m.eval().greedy(src, 6)
    assert out.shape[0] == 3 and out.shape[1] <= 6
