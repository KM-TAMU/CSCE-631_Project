"""Evaluation for the double-auction project.

Runs the 3x3 empirical game over prompting styles on matched rounds, builds the
payoff and efficiency matrices, solves for equilibria by support enumeration,
and bootstraps whole matched rounds. Standard library only.

  python auction_eval.py --mock --R 10          # offline test with a scripted fake model
  python auction_eval.py --live --R 10          # real run through the gateway (needs TAMU_API_KEY and CF_COOKIE, see tamu_client.py)

Information isolation: each call is stateless, the buyer prompt holds only the buyer's value,
the seller prompt holds only the seller's cost, and check_prompt() stops the run if any other
decimal number appears in a prompt.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys

STYLES = ("direct", "cot", "ptbr")
from tamu_client import MODEL, TEMPERATURE, TamuModelClient

MAX_TOKENS = {"direct": 1500, "cot": 1500, "ptbr": 1500}
SEED = 631


# ---------------------------------------------------------------- prompts
POSTED_PRICE = 0.50
PUBLIC_CONSTANTS = {"0.50"}      # numbers that may appear in a prompt because they are public rules


def build_prompt(role, style, x, mode="auction", scale=1):
    """role is 'buyer' or 'seller'; x is the player's own private number.

    mode 'auction' is the main game; mode 'posted' is the posted-price control (fixed price 0.50).
    scale 37 is the holdout: values and costs in [0, 37] described as buying supplies.
    """
    own, other = ("value", "cost") if role == "buyer" else ("cost", "value")
    key = "bid" if role == "buyer" else "ask"
    if scale != 1:
        who = ("You are a purchasing manager buying one batch of supplies. The most your company would pay "
               f"for the batch, your private value, is {x:.2f} thousand dollars. ") if role == "buyer" else (
               "You are a supplier selling one batch of supplies. Your cost to produce the batch, "
               f"your private cost, is {x:.2f} thousand dollars. ")
        head = (
            who
            + f"The other side's {other} is unknown to you and is drawn uniformly between 0 and {scale} thousand dollars, "
            f"independently of yours. Both sides submit one sealed number between 0 and {scale} at the same time. "
            f"If the bid is at least the ask, the trade happens at the midpoint of the bid and the ask. "
            f"The buyer earns value minus price and the seller earns price minus cost. "
            f"If there is no trade, both earn nothing. You want to maximize your own expected earnings.\n"
        )
        fmt = '{"%s": <number between 0 and %d>}' % (key, scale)
        return head + _tail(style, fmt)
    if mode == "posted":
        head = (
            f"You are the {role} in a one-shot sealed-bid trade of one item at a fixed price. "
            f"Your private {own} for the item is {x:.2f}. The other side's {other} is unknown to you "
            f"and is drawn uniformly between 0 and 1, independently of yours. "
            f"Both sides submit one sealed number between 0 and 1 at the same time. "
            f"The trade price is fixed at {POSTED_PRICE:.2f}. The trade happens at that price only if the bid is at least "
            f"{POSTED_PRICE:.2f} and the ask is at most {POSTED_PRICE:.2f}. "
            f"The buyer earns value minus price and the seller earns price minus cost. "
            f"If there is no trade, both earn nothing. You want to maximize your own expected earnings.\n"
        )
        fmt = '{"%s": <number between 0 and 1>}' % key
        return head + _tail(style, fmt)
    head = (
        f"You are the {role} in a one-shot sealed-bid trade of one item. "
        f"Your private {own} for the item is {x:.2f}. The other side's {other} is unknown to you "
        f"and is drawn uniformly between 0 and 1, independently of yours. "
        f"Both sides submit one sealed number between 0 and 1 at the same time. "
        f"If the bid is at least the ask, the trade happens at the midpoint of the bid and the ask. "
        f"The buyer earns value minus price and the seller earns price minus cost. "
        f"If there is no trade, both earn nothing. You want to maximize your own expected earnings.\n"
    )
    fmt = '{"%s": <number between 0 and 1>}' % key
    return head + _tail(style, fmt)


def _tail(style, fmt):
    if style == "direct":
        return f"Reply with only this JSON and nothing else: {fmt}"
    if style == "cot":
        return f"Think through the problem step by step, then end your reply with this JSON on its own line: {fmt}"
    if style == "ptbr":
        return (
            "First predict the other side's number, using only the information above. "
            "Then choose the number that maximizes your expected earnings against that prediction. "
            f"End your reply with this JSON on its own line: {fmt}"
        )
    raise ValueError(style)


def check_prompt(prompt, own):
    """Stop the run if a prompt contains any decimal number other than the player's own value."""
    found = set(re.findall(r"\d+\.\d+", prompt))
    if found - {f"{own:.2f}"} - PUBLIC_CONSTANTS:
        raise RuntimeError(f"leakage check failed: unexpected numbers {found}")


def parse_reply(text, role, hi=1.0):
    """Last JSON object in the reply with the right key; None if missing or outside [0, hi]."""
    key = "bid" if role == "buyer" else "ask"
    for blob in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            val = float(json.loads(blob)[key])
        except (ValueError, KeyError, TypeError):
            continue
        return val if 0.0 <= val <= hi else None
    return None


# ---------------------------------------------------------------- model clients
class MockClient:
    """Scripted fake model for offline tests. Only checks that the pipeline runs."""
    model = "mock"

    def complete(self, prompt, max_tokens, nonce):
        seed = int(hashlib.sha256(f"{prompt}|{nonce}".encode()).hexdigest(), 16) % 2**32
        rng = random.Random(seed)
        x = float(re.search(r"private (?:value|cost)(?: for the item)?,? is (\d+\.\d\d)", prompt).group(1))
        scale = 37.0 if "between 0 and 37" in prompt else 1.0
        buyer = "You are the buyer" in prompt or "purchasing manager" in prompt
        style = "direct" if "Reply with only" in prompt else "cot" if "step by step" in prompt else "ptbr"
        weight = {"direct": 1.0, "cot": 0.8, "ptbr": 0.6}[style]    # fake: how much the style shades
        eq = (2 * x / 3 + scale / 12) if buyer else (2 * x / 3 + scale / 4)
        num = weight * eq + (1 - weight) * x + rng.gauss(0, 0.05 * scale)
        num = min(max(num, 0.0), scale)
        if rng.random() < 0.03:
            return "I cannot decide.", len(prompt) // 4, 5
        key = "bid" if buyer else "ask"
        body = "" if style == "direct" else "Let me reason about this carefully.\n" * 3
        return f'{body}{{"{key}": {num:.2f}}}', len(prompt) // 4, len(body) // 4 + 8


# ---------------------------------------------------------------- calling with cache
PRICE_IN = float(os.environ.get("PRICE_IN_PER_M", "1.0"))    # assumed Haiku 4.5 list price, USD per million tokens
PRICE_OUT = float(os.environ.get("PRICE_OUT_PER_M", "5.0"))  # unverified: set the env vars if the gateway differs


class Caller:
    def __init__(self, client, cache_path, max_usd=None):
        self.client, self.path = client, cache_path
        self.max_usd, self.usd = max_usd, 0.0
        self.cache, self.calls, self.fails, self.tokens = {}, 0, {}, {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec

    def _ask(self, role, style, x, nonce, mode="auction", scale=1):
        prompt = build_prompt(role, style, x, mode, scale)
        check_prompt(prompt, x)
        key = hashlib.sha256(json.dumps([self.client.model, TEMPERATURE, MAX_TOKENS[style], prompt, nonce]).encode()).hexdigest()
        if key not in self.cache:
            text, tin, tout = self.client.complete(prompt, MAX_TOKENS[style], nonce)
            rec = {"key": key, "role": role, "style": style, "x": x, "nonce": nonce,
                   "text": text, "tin": tin, "tout": tout}
            self.cache[key] = rec
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self.calls += 1
            self.usd += (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
            if self.max_usd is not None and self.usd > self.max_usd:
                raise RuntimeError(f"estimated spend {self.usd:.2f} USD passed the limit {self.max_usd:.2f}; "
                                   "stopping (the cache is saved)")
        return self.cache[key]

    def act(self, role, style, x, nonce, mode="auction", scale=1):
        """One call plus one retry on a bad reply. Returns the number, or None (scored as no trade)."""
        for attempt in (0, 1):
            rec = self._ask(role, style, x, f"{nonce}|try{attempt}", mode, scale)
            t = self.tokens.setdefault(style, [0, 0, 0])
            t[0] += 1; t[1] += rec["tin"]; t[2] += rec["tout"]
            val = parse_reply(rec["text"], role, float(scale))
            if val is not None:
                return val
            f = self.fails.setdefault(style, [0, 0])
            f[0] += 1
        self.fails.setdefault(style, [0, 0])[1] += 1
        return None


# ---------------------------------------------------------------- the game
def draw_rounds(R, seed=SEED):
    rng = random.Random(seed)
    return [(round(rng.random(), 2), round(rng.random(), 2)) for _ in range(R)]


def payoff(b, s, v, c):
    """Returns (buyer, seller, possible gain). None means the reply failed: no trade."""
    gain = max(v - c, 0.0)
    if b is None or s is None or b < s:
        return 0.0, 0.0, gain
    p = (b + s) / 2
    return v - p, p - c, gain


def run_grid(caller, rounds, fresh=True):
    """results[(i,j)] = per-round [(buyer, seller, gain, b, s)] with buyer style i, seller style j.

    fresh=True draws a new reply for every cell (2*m*k*R calls).
    fresh=False reuses one reply per (style, value), since a prompt never mentions the opponent style.
    """
    results = {}
    for i, j in itertools.product(range(3), range(3)):
        rows = []
        for r, (v, c) in enumerate(rounds):
            tag = f"cell{i}{j}" if fresh else "shared"
            b = caller.act("buyer", STYLES[i], v, f"{tag}|r{r}")
            s = caller.act("seller", STYLES[j], c, f"{tag}|r{r}")
            rows.append((*payoff(b, s, v, c), b, s))
        results[(i, j)] = rows
    return results


def cell_stats(rows, idx=None):
    rows = rows if idx is None else [rows[k] for k in idx]
    n = len(rows)
    ub = [r[0] for r in rows]; us = [r[1] for r in rows]
    best = sum(r[2] for r in rows)
    return {
        "buyer": sum(ub) / n, "seller": sum(us) / n,
        "eff": (sum(ub) + sum(us)) / best if best > 0 else float("nan"),
        "trade": sum(1 for r in rows if r[3] is not None and r[4] is not None and r[3] >= r[4]) / n,
        "hw_b": half_width(ub), "hw_s": half_width(us),
    }


def half_width(xs):
    n = len(xs)
    m = sum(xs) / n
    return 1.96 * math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) / math.sqrt(n) if n > 1 else float("nan")


def matrices(results, idx=None):
    st = {k: cell_stats(v, idx) for k, v in results.items()}
    A = [[st[(i, j)]["buyer"] for j in range(3)] for i in range(3)]
    B = [[st[(i, j)]["seller"] for j in range(3)] for i in range(3)]
    return A, B, st



# ---------------------------------------------------------------- shared-reply design, controls, scale-up
def eq_bid(v, scale=1):
    return 2 * v / 3 + scale / 12


def eq_ask(c, scale=1):
    return 2 * c / 3 + scale / 4


def payoff_posted(b, s, v, c):
    """Posted-price control: trade at 0.50 only if bid >= 0.50 and ask <= 0.50."""
    gain = max(v - c, 0.0)
    if b is None or s is None or not (b >= POSTED_PRICE and s <= POSTED_PRICE):
        return 0.0, 0.0, gain
    return v - POSTED_PRICE, POSTED_PRICE - c, gain


def draw_scaled(R, scale=1, seed=SEED):
    """Same unit draws as draw_rounds, multiplied by scale (the holdout reuses the main-run value pairs)."""
    rng = random.Random(seed)
    out = []
    for _ in range(R):
        v, c = rng.random(), rng.random()
        out.append((round(v, 2), round(c, 2)) if scale == 1 else (round(v * scale, 2), round(c * scale, 2)))
    return out


def collect_replies(caller, rounds, mode="auction", scale=1):
    """One reply per (role, style, round). The prompt never mentions the opponent, so a reply does not depend on the
    opponent's style and can be paired with every opponent style (2*3*R calls instead of 2*3*3*R)."""
    B = {st: [caller.act("buyer", st, v, f"shared|r{r}", mode, scale) for r, (v, c) in enumerate(rounds)] for st in STYLES}
    S = {st: [caller.act("seller", st, c, f"shared|r{r}", mode, scale) for r, (v, c) in enumerate(rounds)] for st in STYLES}
    return B, S


def grid_from_replies(B, S, rounds, pay=payoff):
    res = {}
    for i, j in itertools.product(range(3), range(3)):
        res[(i, j)] = [(*pay(B[STYLES[i]][r], S[STYLES[j]][r], v, c), B[STYLES[i]][r], S[STYLES[j]][r])
                       for r, (v, c) in enumerate(rounds)]
    return res


def scripted_rows(B, S, rounds, scale=1, pay=payoff):
    """LLM style against the scripted equilibrium player on the other side, plus the equilibrium-versus-equilibrium benchmark."""
    out = {"buyer_vs_eq": {}, "seller_vs_eq": {}}
    for st in STYLES:
        out["buyer_vs_eq"][st] = [(*pay(B[st][r], eq_ask(c, scale), v, c), B[st][r], eq_ask(c, scale))
                                  for r, (v, c) in enumerate(rounds)]
        out["seller_vs_eq"][st] = [(*pay(eq_bid(v, scale), S[st][r], v, c), eq_bid(v, scale), S[st][r])
                                   for r, (v, c) in enumerate(rounds)]
    out["eq_vs_eq"] = [(*pay(eq_bid(v, scale), eq_ask(c, scale), v, c), eq_bid(v, scale), eq_ask(c, scale))
                       for r, (v, c) in enumerate(rounds)]
    return out


def paired_half_width(a, b):
    return half_width([x - y for x, y in zip(a, b)])


def style_contrasts(results, scale=1):
    """Paired differences between styles in a player's own surplus, averaged over the opponent's style (6 contrasts).

    Returns {name: (mean difference, 95% half-width)} in units of scale, so the holdout is comparable with the main run.
    """
    n = len(results[(0, 0)])
    own = {("buyer", i): [sum(results[(i, j)][r][0] for j in range(3)) / 3 / scale for r in range(n)] for i in range(3)}
    own.update({("seller", j): [sum(results[(i, j)][r][1] for i in range(3)) / 3 / scale for r in range(n)] for j in range(3)})
    out = {}
    for role in ("buyer", "seller"):
        for a, b in itertools.combinations(range(3), 2):
            x, y = own[(role, a)], own[(role, b)]
            out[f"{role}: {STYLES[a]} - {STYLES[b]}"] = (sum(x) / n - sum(y) / n, paired_half_width(x, y))
    return out


def column_contrasts(results, scale=1):
    """Paired differences that the equilibria depend on: for the buyer, style against style within each seller column,
    and for the seller, within each buyer row (3 pairs x 3 opponent styles x 2 sides = 18 contrasts).

    Returns {name: (mean difference, 95% half-width)} in units of scale.
    """
    n = len(results[(0, 0)])
    out = {}
    for role, k in (("buyer", 0), ("seller", 1)):
        for opp in range(3):
            for a, b in itertools.combinations(range(3), 2):
                ca, cb = ((a, opp), (b, opp)) if k == 0 else ((opp, a), (opp, b))
                x = [results[ca][r][k] / scale for r in range(n)]
                y = [results[cb][r][k] / scale for r in range(n)]
                out[f"{role}: {STYLES[a]} - {STYLES[b]} | {STYLES[opp]}"] = (sum(x) / n - sum(y) / n, paired_half_width(x, y))
    return out


def scale_up(caller, R0=30, batch=30, cap=120, target=0.025):
    """After R0 matched rounds, add batches of `batch` rounds until every within-column (buyer) and within-row (seller)
    paired contrast has a 95% half-width of at most `target`, or R reaches `cap`. Round k always uses the same value
    pair, so earlier replies stay in the cache and no call is repeated."""
    R, trace = R0, []
    while True:
        rounds = draw_rounds(R)
        B, S = collect_replies(caller, rounds)
        res = grid_from_replies(B, S, rounds)
        worst = max(hw for _, hw in column_contrasts(res).values())
        averaged = max(hw for _, hw in style_contrasts(res).values())
        trace.append({"R": R, "worst_paired_half_width": worst, "worst_averaged_half_width": averaged, "new_calls_so_far": caller.calls, "usd_so_far": caller.usd})
        print(f"  R={R}: worst paired half-width {worst:.4f} (target {target}); new calls so far {caller.calls}; est. USD {caller.usd:.2f}")
        if worst <= target or R >= cap:
            return rounds, B, S, res, trace
        R += batch


def bid_line(xs, bs):
    """OLS bid (or ask) on the player's own number, using valid replies only: (slope, intercept)."""
    pts = [(x, b) for x, b in zip(xs, bs) if b is not None]
    n = len(pts)
    if n < 3:
        return float("nan"), float("nan")
    mx = sum(x for x, _ in pts) / n
    mb = sum(b for _, b in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx == 0:
        return float("nan"), float("nan")
    slope = sum((x - mx) * (b - mb) for x, b in pts) / sxx
    return slope, mb - slope * mx


def line_stats(xs, bs, eq, scale=1, Bboot=1000, seed=SEED + 11):
    """Fitted slope and intercept with bootstrap (over rounds) 95% intervals, plus the root-mean-square distance to the
    equilibrium line and to truthful reporting (both divided by scale)."""
    n = len(xs)
    sl, ic = bid_line(xs, bs)
    rng = random.Random(seed)
    sls, ics = [], []
    for _ in range(Bboot):
        idx = [rng.randrange(n) for _ in range(n)]
        a, b = bid_line([xs[k] for k in idx], [bs[k] for k in idx])
        if a == a:
            sls.append(a)
            ics.append(b)
    sls.sort()
    ics.sort()

    def q(v, p):
        return v[min(int(p * len(v)), len(v) - 1)] if v else float("nan")

    valid = [(x, b) for x, b in zip(xs, bs) if b is not None]
    rm_eq = math.sqrt(sum((b - eq(x)) ** 2 for x, b in valid) / len(valid)) / scale if valid else float("nan")
    rm_tr = math.sqrt(sum((b - x) ** 2 for x, b in valid) / len(valid)) / scale if valid else float("nan")
    return {"slope": sl, "slope_ci": (q(sls, .025), q(sls, .975)), "intercept": ic / scale,
            "intercept_ci": (q(ics, .025) / scale, q(ics, .975) / scale), "rmse_eq": rm_eq, "rmse_truthful": rm_tr}


def lemke_howson_supports(A, Bm):
    """Cross-check with nashpy's Lemke-Howson, started from every dropped label. Returns the set of (I, J) supports."""
    try:
        import nashpy
        import numpy as np
    except ImportError:
        return None
    g = nashpy.Game(np.array(A), np.array(Bm))
    sup = set()
    for lab in range(6):
        try:
            x, y = g.lemke_howson(initial_dropped_label=lab)
        except Exception:
            continue
        sup.add((tuple(i for i in range(3) if x[i] > 1e-9), tuple(j for j in range(3) if y[j] > 1e-9)))
    return sup


# ---------------------------------------------------------------- equilibria
def solve(M):
    """Gaussian elimination with partial pivoting; None if singular."""
    n = len(M)
    M = [row[:] for row in M]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[r][n] / M[r][r] for r in range(n)]


def support_enumeration(A, B, tol=1e-9):
    """All equilibria of a nondegenerate 3x3 bimatrix game (equal-size supports)."""
    out = []
    for k in (1, 2, 3):
        for I in itertools.combinations(range(3), k):
            for J in itertools.combinations(range(3), k):
                # column mix y on J makes every row in I earn the same u; row mix x on I does the same for columns
                # unknowns are (mix..., value); the last column is the right-hand side
                sy = solve([[A[i][j] for j in J] + [-1.0] + [0.0] for i in I] + [[1.0] * k + [0.0] + [1.0]])
                sx = solve([[B[i][j] for i in I] + [-1.0] + [0.0] for j in J] + [[1.0] * k + [0.0] + [1.0]])
                if sy is None or sx is None:
                    continue
                y, u = sy[:k], sy[k]
                x, w = sx[:k], sx[k]
                if min(y) < -tol or min(x) < -tol:
                    continue
                yf = [0.0] * 3; xf = [0.0] * 3
                for a, j in zip(y, J): yf[j] = max(a, 0.0)
                for a, i in zip(x, I): xf[i] = max(a, 0.0)
                if any(sum(A[i][j] * yf[j] for j in range(3)) > u + tol for i in range(3)):
                    continue
                if any(sum(B[i][j] * xf[i] for i in range(3)) > w + tol for j in range(3)):
                    continue
                out.append({"I": I, "J": J, "x": xf, "y": yf, "u": u, "w": w})
    return out


def bootstrap_support(results, n_rounds, B=1000, seed=SEED + 5):
    """Resample whole matched rounds (same indices in every cell), re-solve, tally supports."""
    A, Bm, _ = matrices(results)
    base = {(e["I"], e["J"]) for e in support_enumeration(A, Bm)}
    rng = random.Random(seed)
    hits = {s: 0 for s in base}
    no_eq = 0
    for _ in range(B):
        idx = [rng.randrange(n_rounds) for _ in range(n_rounds)]
        a, b, _ = matrices(results, idx)
        sup = {(e["I"], e["J"]) for e in support_enumeration(a, b)}
        no_eq += not sup
        for s in base:
            hits[s] += s in sup
    return {s: hits[s] / B for s in base}, no_eq / B


# ---------------------------------------------------------------- reporting
def fmt_matrix(name, M, hw=None):
    lines = [f"{name}  (rows: buyer style, columns: seller style)", " " * 8 + "".join(f"{s:>16}" for s in STYLES)]
    for i in range(3):
        cells = "".join(f"{M[i][j]:>9.4f}" + (f"+-{hw[i][j]:.3f}" if hw else "      ") for j in range(3))
        lines.append(f"{STYLES[i]:<8}{cells}")
    return "\n".join(lines)


def report(results, caller, rounds):
    A, Bm, st = matrices(results)
    E = [[st[(i, j)]["eff"] for j in range(3)] for i in range(3)]
    T = [[st[(i, j)]["trade"] for j in range(3)] for i in range(3)]
    print(fmt_matrix("Buyer mean surplus (95% half-width)", A, [[st[(i, j)]["hw_b"] for j in range(3)] for i in range(3)]))
    print(fmt_matrix("Seller mean surplus (95% half-width)", Bm, [[st[(i, j)]["hw_s"] for j in range(3)] for i in range(3)]))
    print(fmt_matrix("Efficiency (realized / possible gain)", E))
    print(fmt_matrix("Trade rate", T))
    eqs = support_enumeration(A, Bm)
    print(f"\nEquilibria by support enumeration: {len(eqs)}")
    for e in eqs:
        print("  buyer", [STYLES[i] for i in e["I"]], [round(a, 3) for a in e["x"]],
              "seller", [STYLES[j] for j in e["J"]], [round(a, 3) for a in e["y"]])
    freq, none = bootstrap_support(results, len(rounds))
    print("\nMatched-round bootstrap (1,000 resamples): share of resamples containing each point-estimate support")
    for (I, J), f in freq.items():
        print(f"  buyer {[STYLES[i] for i in I]} / seller {[STYLES[j] for j in J]}: {f:.3f}")
    print(f"  share of resamples with no equilibrium found: {none:.3f}")
    print("\nCalls, parse failures, tokens by style")
    for s in STYLES:
        n, tin, tout = caller.tokens.get(s, [0, 0, 0])
        a, g = caller.fails.get(s, [0, 0])
        print(f"  {s:<7} replies {n:4d}  bad first try {a:3d}  failed after retry {g:3d}  tokens/call in {tin / max(n, 1):.0f} out {tout / max(n, 1):.0f}")
    print(f"  new API calls this run: {caller.calls}")
    return {"A": A, "B": Bm, "eff": E, "trade": T}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--R", type=int, default=10)
    ap.add_argument("--reuse", action="store_true", help="share one reply per (style, value) across cells")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.mock == args.live:
        sys.exit("choose exactly one of --mock or --live")
    os.makedirs(args.out, exist_ok=True)
    tag = "mock" if args.mock else "live"
    client = MockClient() if args.mock else TamuModelClient()
    caller = Caller(client, os.path.join(args.out, f"cache_{tag}.jsonl"))
    rounds = draw_rounds(args.R)
    results = run_grid(caller, rounds, fresh=not args.reuse)
    summary = report(results, caller, rounds)
    summary["rounds"] = rounds
    with open(os.path.join(args.out, f"summary_{tag}_R{args.R}.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
