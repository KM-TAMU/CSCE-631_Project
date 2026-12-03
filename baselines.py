"""Local baseline checks for the double-auction project (no API calls).

Simulates scripted players on matched rounds and checks the Chatterjee-Samuelson
equilibrium numerically. Standard library only. Seeds are fixed for reproducibility.

Run:  python baselines.py
"""
import math
import random

SEED = 631
R = 30            # the first 30 draws of the main run's seed (unrounded; the LLM runs round values to two decimals)
N_LARGE = 1_000_000
B = 1000          # bootstrap draws (resampling matched rounds)


def eq_bid(v):
    return 2 * v / 3 + 1 / 12


def eq_ask(c):
    return 2 * c / 3 + 1 / 4


def players(kind, v, c, rng):
    if kind == "truthful":
        return v, c
    if kind == "equilibrium":
        return eq_bid(v), eq_ask(c)
    if kind == "random":
        return rng.random(), rng.random()
    raise ValueError(kind)


def play(kind, rounds, seed):
    rng = random.Random(seed)
    out = []
    for v, c in rounds:
        b, s = players(kind, v, c, rng)
        trade = b >= s
        p = (b + s) / 2
        buyer = (v - p) if trade else 0.0
        seller = (p - c) if trade else 0.0
        out.append((trade, buyer, seller, max(v - c, 0.0)))
    return out


def summarize(rows):
    n = len(rows)
    trade = sum(r[0] for r in rows) / n
    buyer = sum(r[1] for r in rows) / n
    seller = sum(r[2] for r in rows) / n
    total = sum(r[1] + r[2] for r in rows)
    best = sum(r[3] for r in rows)
    return trade, buyer, seller, (total / best if best > 0 else float("nan"))


def bootstrap_eff(rows, rng):
    n = len(rows)
    effs = []
    for _ in range(B):
        sample = [rows[rng.randrange(n)] for _ in range(n)]   # whole matched rounds
        effs.append(summarize(sample)[3])
    effs.sort()
    return effs[int(0.025 * B)], effs[int(0.975 * B)]


def half_width(values):
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in values) / (n - 1))
    return 1.96 * sd / math.sqrt(n)


def main():
    rng = random.Random(SEED)
    small = [(rng.random(), rng.random()) for _ in range(R)]
    large = [(rng.random(), rng.random()) for _ in range(N_LARGE)]

    print(f"== Scripted players on R={R} matched rounds (seed {SEED}) ==")
    print("player       trade  buyer(+-hw)       seller(+-hw)      efficiency [95% boot CI]")
    for kind in ("truthful", "equilibrium", "random"):
        rows = play(kind, small, SEED + 1)
        t, b, s, e = summarize(rows)
        hb = half_width([r[1] for r in rows])
        hs = half_width([r[2] for r in rows])
        lo, hi = bootstrap_eff(rows, random.Random(SEED + 2))
        print(f"{kind:<12} {t:5.3f}  {b:6.4f} +-{hb:5.4f}  {s:6.4f} +-{hs:5.4f}  {e:6.3f} [{lo:5.3f}, {hi:5.3f}]")

    print(f"\n== Same players on N={N_LARGE:,} rounds (large-sample check) ==")
    print("player       trade   efficiency")
    for kind in ("truthful", "equilibrium", "random"):
        t, b, s, e = summarize(play(kind, large, SEED + 3))
        print(f"{kind:<12} {t:6.4f}  {e:6.4f}")
    print(f"analytic: equilibrium trade rate 9/32 = {9/32:.5f}, efficiency 27/32 = {27/32:.5f}")
    print(f"expected maximum gain per round E[(v-c)+] = 1/6 = {1/6:.5f}; "
          f"simulated = {sum(r[3] for r in play('truthful', large, 0)) / N_LARGE:.5f}")

    print("\n== Best-response check: buyer vs equilibrium seller (exact expected surplus) ==")
    print("Seller asks s(c)=2c/3+1/4 with c~U[0,1], so s ~ U[1/4, 11/12].")
    print("  v      grid argmax bid   equilibrium bid")
    for v in (0.3, 0.5, 0.7, 0.9):
        best_b, best_u = None, -1.0
        for i in range(0, 100001):
            b = 0.25 + (11 / 12 - 0.25) * i / 100000
            p_trade = 1.5 * (b - 0.25)
            u = p_trade * (v - 0.75 * b - 1 / 16)
            if u > best_u:
                best_u, best_b = u, b
        print(f"  {v:.1f}   {best_b:.4f}            {eq_bid(v):.4f}")


if __name__ == "__main__":
    main()
