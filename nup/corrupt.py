"""The four BART-style corruptions (whitespace-token level), seeded and without sampling positions twice."""
import math
import numpy as np

MASK = "<mask>"
STRATEGIES = ["masking", "deletion", "infilling", "rotation"]


def corrupt(sentence: str, rng: np.random.Generator, ratio: float = 0.2, poisson_lambda: float = 2.0):
    """Return [masked, deleted, infilled, rotated] versions of `sentence` (list of 4 strings)."""
    tokens = sentence.split()
    n = len(tokens)
    if n < 2:
        return [sentence] * 4
    k = max(1, math.ceil(n * ratio - 1e-9))
    # 1. token masking: k distinct tokens replaced by <mask>
    pos = set(rng.choice(n, size=min(k, n), replace=False).tolist())
    masked = " ".join(MASK if i in pos else t for i, t in enumerate(tokens))
    # 2. token deletion: k distinct tokens removed (always keep >=1 token)
    pos = set(rng.choice(n, size=min(k, n - 1), replace=False).tolist())
    deleted = " ".join(t for i, t in enumerate(tokens) if i not in pos)
    # 3. text infilling: spans with Poisson(lambda) lengths, each replaced by ONE <mask> (length 0 = insertion)
    out, i, covered, budget = [], 0, 0, k
    starts = sorted(rng.choice(n, size=min(max(1, k // 2), n), replace=False).tolist())
    starts = set(starts)
    while i < n:
        if i in starts and covered < budget + 2:
            L = int(rng.poisson(poisson_lambda))
            out.append(MASK)
            if L == 0:
                out.append(tokens[i])
                i += 1
            else:
                i += L
                covered += L
        else:
            out.append(tokens[i])
            i += 1
    infilled = " ".join(out)
    # 4. document rotation around a random token
    r = int(rng.integers(0, n))
    rotated = " ".join(tokens[r:] + tokens[:r])
    return [masked, deleted, infilled, rotated]
