def corrupt(q, probs, rng, mode="confident"):
    n = len(probs)
    j = max(range(n), key=probs.__getitem__)
    pmax = probs[j]
    if q["type"] == "score":
        cands = [k for k in (j - 2, j + 2) if 0 <= k < n] or [k for k in range(n) if k != j]
        new = rng.choice(cands)
    else:
        new = rng.choice([k for k in range(n) if k != j])
    rest = (1.0 - pmax) / (n - 1) if n > 1 else 0.0
    conf = [rest] * n
    conf[new] = pmax
    if mode == "confident":
        return conf
    return [0.5 * x + 0.5 / n for x in conf]
