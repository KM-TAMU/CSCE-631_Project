"""Run the experiments for the double-auction project.

Live phases call the TAMU gateway (credentials in .env, see tamu_client.py). Every reply is cached in
results/cache_live.jsonl, so a phase can be stopped and resumed without repeating calls.

  python run_all.py --phase posted     # posted-price control, R=30 (180 calls), run first as a sanity check
  python run_all.py --phase main       # shared-reply grid, R=30, scaled up by the paired-difference rule (cap 120)
  python run_all.py --phase fresh      # fresh-reply replication of the main grid at R=30
  python run_all.py --phase holdout    # values rescaled to [0, 37], supplies story, R=30
  python run_all.py --phase analyze    # no API calls: matrices, scripted opponents, fits, equilibria, summary JSON
  python run_all.py --phase mock       # whole pipeline offline with the fake model (a pipeline test, not a result)
"""
import argparse
import json
import os
import sys

import auction_eval as ae

OUT = "results"
R0, BATCH, CAP, TARGET = 30, 30, 120, 0.025        # scale-up rule: first R, batch size, cap, target half-width
HOLDOUT_SCALE = 37


def make_caller(mock, max_usd):
    client = ae.MockClient() if mock else ae.TamuModelClient()
    return ae.Caller(client, os.path.join(OUT, "cache_mock.jsonl" if mock else "cache_live.jsonl"), max_usd=max_usd)


def save_data(name, rounds, B, S, caller, extra=None):
    rec = {"rounds": rounds, "B": B, "S": S, "tokens": caller.tokens, "fails": caller.fails,
           "new_calls": caller.calls, "usd_estimate": caller.usd, "model": caller.client.model,
           "price_in_per_m": ae.PRICE_IN, "price_out_per_m": ae.PRICE_OUT}
    if extra:
        rec.update(extra)
    with open(os.path.join(OUT, f"data_{name}.json"), "w") as f:
        json.dump(rec, f)
    print(f"  saved data_{name}.json  (new calls {caller.calls}, estimated spend {caller.usd:.2f} USD)")


def phase_posted(caller):
    rounds = ae.draw_rounds(R0)
    B, S = ae.collect_replies(caller, rounds, mode="posted")
    save_data("posted", rounds, B, S, caller)


def phase_main(caller):
    rounds, B, S, res, trace = ae.scale_up(caller, R0, BATCH, CAP, TARGET)
    # each pass of the rule re-reads the earlier rounds from the cache, so count tokens and failures once more from scratch
    caller.tokens, caller.fails = {}, {}
    B, S = ae.collect_replies(caller, rounds)
    save_data("main", rounds, B, S, caller, {"scale_up_trace": trace, "target": TARGET, "cap": CAP})


def phase_fresh(caller):
    rounds = ae.draw_rounds(R0)
    res = ae.run_grid(caller, rounds, fresh=True)
    # store only what the analysis needs: per-cell rows
    rec = {f"{i}{j}": rows for (i, j), rows in res.items()}
    with open(os.path.join(OUT, "data_fresh.json"), "w") as f:
        json.dump({"rounds": rounds, "cells": rec, "tokens": caller.tokens, "fails": caller.fails,
                   "new_calls": caller.calls, "usd_estimate": caller.usd}, f)
    print(f"  saved data_fresh.json  (new calls {caller.calls}, estimated spend {caller.usd:.2f} USD)")


def phase_holdout(caller):
    rounds = ae.draw_scaled(R0, HOLDOUT_SCALE)
    B, S = ae.collect_replies(caller, rounds, mode="auction", scale=HOLDOUT_SCALE)
    save_data("holdout", rounds, B, S, caller, {"scale": HOLDOUT_SCALE})


# ------------------------------------------------------------------ analysis
def load(name):
    with open(os.path.join(OUT, f"data_{name}.json")) as f:
        return json.load(f)


def cell_summary(res, scale=1.0, trade_rule=None):
    A, Bm, st = ae.matrices(res)
    out = {"buyer": [[A[i][j] / scale for j in range(3)] for i in range(3)],
           "seller": [[Bm[i][j] / scale for j in range(3)] for i in range(3)],
           "hw_buyer": [[st[(i, j)]["hw_b"] / scale for j in range(3)] for i in range(3)],
           "hw_seller": [[st[(i, j)]["hw_s"] / scale for j in range(3)] for i in range(3)],
           "eff": [[st[(i, j)]["eff"] for j in range(3)] for i in range(3)]}
    if trade_rule is None:
        out["trade"] = [[st[(i, j)]["trade"] for j in range(3)] for i in range(3)]
    else:
        out["trade"] = [[sum(1 for r in res[(i, j)] if trade_rule(r)) / len(res[(i, j)]) for j in range(3)] for i in range(3)]
    return out, A, Bm


def equilibria(res, n, A, Bm):
    eqs = ae.support_enumeration(A, Bm)
    freq, none = ae.bootstrap_support(res, n)
    lh = ae.lemke_howson_supports(A, Bm)
    base = {(e["I"], e["J"]) for e in eqs}
    return {"equilibria": [{"buyer_support": [ae.STYLES[i] for i in e["I"]], "seller_support": [ae.STYLES[j] for j in e["J"]],
                            "buyer_mix": [round(a, 3) for a in e["x"]], "seller_mix": [round(a, 3) for a in e["y"]]} for e in eqs],
            "bootstrap_share": [{"buyer_support": [ae.STYLES[i] for i in I], "seller_support": [ae.STYLES[j] for j in J], "share": f}
                                for (I, J), f in freq.items()],
            "bootstrap_no_equilibrium_share": none,
            "lemke_howson_agrees": (None if lh is None else lh <= base and bool(lh)),
            "lemke_howson_supports": None if lh is None else [[list(I), list(J)] for I, J in sorted(lh)]}


def scripted_summary(B, S, rounds, scale, pay):
    sc = ae.scripted_rows(B, S, rounds, scale, pay)
    n = len(rounds)
    eq_b = [r[0] for r in sc["eq_vs_eq"]]
    eq_s = [r[1] for r in sc["eq_vs_eq"]]
    out = {"equilibrium_vs_equilibrium": {"buyer": sum(eq_b) / n / scale, "seller": sum(eq_s) / n / scale,
                                         "eff": (sum(eq_b) + sum(eq_s)) / max(sum(r[2] for r in sc["eq_vs_eq"]), 1e-12)},
           "llm_buyer": {}, "llm_seller": {}}
    for st in ae.STYLES:
        rb = sc["buyer_vs_eq"][st]
        rs = sc["seller_vs_eq"][st]
        ub = [r[0] for r in rb]
        us = [r[1] for r in rs]
        out["llm_buyer"][st] = {"surplus": sum(ub) / n / scale, "hw": ae.half_width(ub) / scale,
                                "regret": (sum(eq_b) - sum(ub)) / n / scale,
                                "regret_hw": ae.paired_half_width(eq_b, ub) / scale,
                                "eff": (sum(r[0] + r[1] for r in rb)) / max(sum(r[2] for r in rb), 1e-12)}
        out["llm_seller"][st] = {"surplus": sum(us) / n / scale, "hw": ae.half_width(us) / scale,
                                 "regret": (sum(eq_s) - sum(us)) / n / scale,
                                 "regret_hw": ae.paired_half_width(eq_s, us) / scale,
                                 "eff": (sum(r[0] + r[1] for r in rs)) / max(sum(r[2] for r in rs), 1e-12)}
    return out


def fits(B, S, rounds, scale):
    out = {"buyer": {}, "seller": {}}
    vs = [v for v, c in rounds]
    cs = [c for v, c in rounds]
    for st in ae.STYLES:
        out["buyer"][st] = ae.line_stats(vs, B[st], lambda x: ae.eq_bid(x, scale), scale)
        out["seller"][st] = ae.line_stats(cs, S[st], lambda x: ae.eq_ask(x, scale), scale)
    return out


def failure_table(d):
    return {st: {"replies": d["tokens"].get(st, [0, 0, 0])[0], "bad_first_try": d["fails"].get(st, [0, 0])[0],
                 "failed_after_retry": d["fails"].get(st, [0, 0])[1],
                 "tokens_in_per_call": d["tokens"].get(st, [0, 0, 0])[1] / max(d["tokens"].get(st, [0, 0, 0])[0], 1),
                 "tokens_out_per_call": d["tokens"].get(st, [0, 0, 0])[2] / max(d["tokens"].get(st, [0, 0, 0])[0], 1)}
            for st in ae.STYLES}


def phase_analyze():
    summary = {"settings": {"model": None, "temperature": ae.TEMPERATURE, "max_tokens": ae.MAX_TOKENS, "seed": ae.SEED,
                            "scale_up": {"R0": R0, "batch": BATCH, "cap": CAP, "target_paired_half_width": TARGET}}}
    # ---- main (shared replies)
    if os.path.exists(os.path.join(OUT, "data_main.json")):
        d = load("main")
        summary["settings"]["model"] = d["model"]
        rounds, B, S = [tuple(r) for r in d["rounds"]], d["B"], d["S"]
        res = ae.grid_from_replies(B, S, rounds)
        cs, A, Bm = cell_summary(res)
        summary["main"] = {"R": len(rounds), "cells": cs, "paired_contrasts": ae.style_contrasts(res),
                           "column_contrasts": ae.column_contrasts(res), "scale_up_trace": d.get("scale_up_trace"), "scripted": scripted_summary(B, S, rounds, 1, ae.payoff),
                           "fits": fits(B, S, rounds, 1), "failures": failure_table(d)}
        summary["main"].update(equilibria(res, len(rounds), A, Bm))
        # the same summary for the first R0 rounds only
        r30 = rounds[:R0]
        res30 = ae.grid_from_replies({k: v[:R0] for k, v in B.items()}, {k: v[:R0] for k, v in S.items()}, r30)
        cs30, A30, B30 = cell_summary(res30)
        summary["main_R30"] = {"R": R0, "cells": cs30, "paired_contrasts": ae.style_contrasts(res30),
                               "column_contrasts": ae.column_contrasts(res30)}
        summary["main_R30"].update(equilibria(res30, R0, A30, B30))
    # ---- fresh replication
    if os.path.exists(os.path.join(OUT, "data_fresh.json")):
        d = load("fresh")
        res = {(int(k[0]), int(k[1])): [tuple(x) for x in rows] for k, rows in d["cells"].items()}
        cs, A, Bm = cell_summary(res)
        summary["fresh"] = {"R": len(d["rounds"]), "cells": cs, "paired_contrasts": ae.style_contrasts(res),
                            "column_contrasts": ae.column_contrasts(res)}
        summary["fresh"].update(equilibria(res, len(d["rounds"]), A, Bm))
    # ---- posted-price control
    if os.path.exists(os.path.join(OUT, "data_posted.json")):
        d = load("posted")
        rounds, B, S = [tuple(r) for r in d["rounds"]], d["B"], d["S"]
        res = ae.grid_from_replies(B, S, rounds, ae.payoff_posted)
        cs, _, _ = cell_summary(res, trade_rule=lambda r: r[3] is not None and r[4] is not None and r[3] >= ae.POSTED_PRICE and r[4] <= ae.POSTED_PRICE)
        acc = {"buyer": {st: sum(1 for (v, c), x in zip(rounds, B[st]) if x is not None and (x >= ae.POSTED_PRICE) == (v >= ae.POSTED_PRICE)) / len(rounds)
                         for st in ae.STYLES},
               "seller": {st: sum(1 for (v, c), x in zip(rounds, S[st]) if x is not None and (x <= ae.POSTED_PRICE) == (c <= ae.POSTED_PRICE)) / len(rounds)
                          for st in ae.STYLES}}
        truthful = [ae.payoff_posted(v, c, v, c) for v, c in rounds]
        summary["posted"] = {"R": len(rounds), "cells": cs, "failures": failure_table(d), "decision_accuracy": acc,
                             "truthful_benchmark_eff": sum(t[0] + t[1] for t in truthful) / max(sum(t[2] for t in truthful), 1e-12),
                             "fits": {"buyer": {st: ae.line_stats([v for v, c in rounds], B[st], lambda x: x, 1) for st in ae.STYLES},
                                      "seller": {st: ae.line_stats([c for v, c in rounds], S[st], lambda x: x, 1) for st in ae.STYLES}}}
    # ---- holdout
    if os.path.exists(os.path.join(OUT, "data_holdout.json")):
        d = load("holdout")
        sc = d["scale"]
        rounds, B, S = [tuple(r) for r in d["rounds"]], d["B"], d["S"]
        res = ae.grid_from_replies(B, S, rounds)
        cs, A, Bm = cell_summary(res, scale=sc)
        summary["holdout"] = {"R": len(rounds), "scale": sc, "cells": cs, "paired_contrasts": ae.style_contrasts(res, sc),
                              "column_contrasts": ae.column_contrasts(res, sc),
                              "scripted": scripted_summary(B, S, rounds, sc, ae.payoff), "fits": fits(B, S, rounds, sc),
                              "failures": failure_table(d)}
        summary["holdout"].update(equilibria(res, len(rounds), A, Bm))     # equilibrium supports do not depend on the scale
    with open(os.path.join(OUT, "final_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
    print(f"wrote {OUT}/final_summary.json")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["posted", "main", "fresh", "holdout", "analyze", "mock"])
    ap.add_argument("--max-usd", type=float, default=4.0, help="stop if the estimated spend of this run passes this")
    args = ap.parse_args()
    global OUT
    if args.phase == "mock":
        OUT = "results_mock"          # never mix fake-model output with the real results
    os.makedirs(OUT, exist_ok=True)
    if args.phase == "analyze":
        phase_analyze()
        return
    if args.phase == "mock":
        caller = make_caller(True, None)
        for fn in (phase_posted, phase_main, phase_holdout, phase_fresh):
            fn(caller)
        phase_analyze()
        return
    caller = make_caller(False, args.max_usd)
    print(f"model {caller.client.model}; price assumption {ae.PRICE_IN}/{ae.PRICE_OUT} USD per million tokens (unverified); "
          f"spend limit {args.max_usd} USD for this run")
    {"posted": phase_posted, "main": phase_main, "fresh": phase_fresh, "holdout": phase_holdout}[args.phase](caller)


if __name__ == "__main__":
    main()
