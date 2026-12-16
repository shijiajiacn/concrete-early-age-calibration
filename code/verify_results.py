"""Standalone checks of the main results, using only files in this repository.

1. Recomputes the study-weighted MSEs and the two locked paired differences
   from the per-study losses in results/d_confirmatory.json.
2. Repeats the study bootstrap (10,000 resamples) and Holm adjustment. The
   original run used a SHA-256 keyed generator, so intervals and p-values
   agree only up to Monte Carlo error.
3. Verifies Proposition 1 (finite-population risk identity) by exhaustive
   enumeration of all trial sets in random examples.

Usage: python code/verify_results.py
"""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def locked_results():
    d = json.loads((ROOT / "results" / "d_confirmatory.json").read_text(encoding="utf-8"))
    studies = d["studies"]
    loss = {m: np.array([s["mse"][m] for s in studies.values()]) for m in ("linear", "B0", "B1b")}
    print(f"Studies: {len(studies)}")
    for m in ("B0", "B1b", "linear"):
        print(f"  study-weighted MSE {m:>6}: {loss[m].mean():8.2f} MPa^2 (archived {d['mse'][m]:.2f})")
    rng = np.random.default_rng(2026)
    n, B = len(studies), 10_000
    idx = rng.integers(0, n, size=(B, n))
    raw = {}
    for ref in ("B0", "B1b"):
        diff = loss["linear"] - loss[ref]
        boot = diff[idx].mean(axis=1)
        centred = boot - diff.mean()
        p = (1 + np.sum(np.abs(centred) >= abs(diff.mean()))) / (B + 1)
        raw[ref] = p
        lo, hi = np.percentile(boot, [2.5, 97.5])
        arch = d["endpoints"][ref]
        print(f"  linear - {ref:>3}: {diff.mean():8.2f} [{lo:.2f}, {hi:.2f}], raw p = {p:.4f}"
              f"  (archived {arch['delta']:.2f} [{arch['ci95'][0]:.2f}, {arch['ci95'][1]:.2f}],"
              f" p = {arch['p_raw']:.4f})")
    order = sorted(raw, key=raw.get)
    holm, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * raw[k]))
        holm[k] = running
    print("  Holm-adjusted p:", {k: round(float(v), 4) for k, v in holm.items()})


def proposition1(trials=5, m=8, seed=1):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        F = rng.uniform(20, 60, m)
        Y = F * rng.normal(1.1, 0.1, m) + rng.normal(0, 3, m)
        Z = rng.normal(0, 0.2, (m, 3))
        b = rng.normal(0, 0.5, 3)
        e = Y - F
        q = np.zeros(3); H = np.zeros((3, 3)); V = np.zeros((3, 3))
        for i in range(m):
            D = np.diag([1.0, F[i], F[i]])
            other = np.delete(Z, i, axis=0)
            x = D @ other.mean(axis=0)
            q += x * e[i] / m
            H += np.outer(x, x) / m
            V += D @ np.cov(other.T, ddof=1) @ D / m
        H -= V / (m - 1)
        for k in range(1, m):
            losses = []
            for S in combinations(range(m), k):
                zs = Z[list(S)].mean(axis=0)
                rest = [i for i in range(m) if i not in S]
                losses.append(np.mean([(e[i] - b @ (np.array([1.0, F[i], F[i]]) * zs)) ** 2 for i in rest]))
            exact = np.mean(losses)
            formula = np.mean(e ** 2) - 2 * b @ q + b @ (H + V / k) @ b
            worst = max(worst, abs(exact - formula))
    print(f"Proposition 1: largest |enumeration - formula| over {trials} examples = {worst:.2e}")
    return worst


if __name__ == "__main__":
    print("Locked evaluation in the new studies")
    locked_results()
    assert proposition1() < 1e-8
