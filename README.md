# How Do LLM Agents Bid in a Double Auction?

### CSCE 631-D, Fall 2026

This repository holds the code, the cached model replies, and the results for a course project:
a sealed-bid double auction with LLM buyers and sellers, analysed as an empirical game over three prompting styles.

## The game

The buyer's value `v` and the seller's cost `c` are independent draws from U[0,1]. Each side submits one sealed number.
If the bid is at least the ask, the trade happens at the midpoint, the buyer earns `v - p` and the seller earns `p - c`.
Otherwise both earn nothing. The Chatterjee-Samuelson linear equilibrium is `b(v) = 2v/3 + 1/12` and
`s(c) = 2c/3 + 1/4`, with efficiency 27/32 and trade rate 9/32.

Each side picks one of three prompting styles (Direct, Chain-of-Thought, Predict-then-Best-Respond), which gives a 3x3
empirical game. Every call is stateless. The buyer prompt holds only the buyer's value and the seller prompt holds only
the seller's cost, and `check_prompt` in `auction_eval.py` stops the run if any other decimal number appears in a prompt
(the posted price 0.50 is the one public constant that is allowed).

## Files

| File | What it does |
|---|---|
| `auction_eval.py` | Prompts, reply parsing, leakage check, response cache, payoff matrices, support enumeration, Lemke-Howson cross-check (nashpy), matched-round bootstrap, bid-line fits, the paired scale-up rule. |
| `run_all.py` | Runs each phase (posted-price control, main grid, fresh-reply replication, holdout) and writes `results/final_summary.json`. |
| `make_figures.py` | Writes the figures in `figures/` from the saved data (no API calls). |
| `baselines.py` | Local check with scripted players (no API calls): truthful, equilibrium, and random players. |
| `tamu_client.py` | Thin wrapper around the TAMU gateway (streaming, retries, token counts). |
| `results/cache_live.jsonl` | Every raw model reply (prompt key, text, input and output tokens). |
| `results/data_*.json`, `results/final_summary.json` | Per-round replies and the computed matrices, intervals, and fits. |

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt   # every dependency is pinned
cp .env.example .env              # then fill in TAMU_API_KEY and CF_COOKIE (never commit .env)
```

`CF_COOKIE` is the `CF_Authorization` browser cookie from chat.tamu.ai and expires about daily. A 401 or 403 error, or a
"returned no content" message, means it needs refreshing.

## Reproducing the results

All model replies are cached, so everything below the first live step can be rerun without any API calls.

```bash
python baselines.py                      # local check of the theory (no API calls)
python run_all.py --phase posted         # posted-price control, 180 calls
python run_all.py --phase main           # shared-reply grid, R=30, scaled up by the paired rule (cap 120)
python run_all.py --phase fresh          # fresh-reply replication at R=30
python run_all.py --phase holdout        # values rescaled to [0, 37], 180 calls
python run_all.py --phase analyze        # matrices, scripted opponents, fits, equilibria (no API calls)
python make_figures.py                   # figures/
python run_all.py --phase mock           # whole pipeline with a fake model, writes to results_mock/ (a pipeline test, not a result)
```

## Pinned settings

- Model: `protected.Claude-Haiku-4.5` through `https://chat.tamu.ai/api` (override with `TAMU_MODEL`).
- Temperature 1.0, `max_tokens` 1,500 for all three styles, streaming on. Seed 631 for the value draws.
- Prompts are in `build_prompt` in `auction_eval.py` (main, posted-price, and holdout versions).
- Price assumption for the spend estimate: 1.0 USD per million input tokens and 5.0 per million output tokens. This is a
  list-price assumption I could not confirm from the gateway, so the dollar figures are estimates. Set `PRICE_IN_PER_M`
  and `PRICE_OUT_PER_M` to change it. `run_all.py` stops a live run if its estimated spend passes `--max-usd`.

## Model run dates

All model calls were made on November 6, November 13, and November 26, 2026 (US Central time). The model is hosted and
may be updated by its provider, so a later run can differ from the cached replies because the model changed as well as
because of sampling at temperature 1.0.

## Design choices worth knowing

- **Shared replies.** A prompt never mentions the opponent, so a buyer reply to value `v` does not depend on the seller's
  style. The main grid therefore collects one reply per (role, style, round), which is 6R calls instead of 18R, and pairs
  it with every opponent style. A fresh-reply replication at R=30 (18R calls, the design in the proposal) checks that the
  two designs agree.
- **Scale-up rule.** Start at R=30 matched rounds. If any of the 18 within-column (buyer) and within-row (seller) paired
  style contrasts has a 95% half-width above 0.025, add 30 more matched rounds, up to R=120. The main run stopped at R=90.
  An earlier version used contrasts averaged over the opponent's style and stopped at R=60, and the definition was
  changed after that.
- **Truncation.** Early tests capped replies at 600 and 60 tokens and cut many replies off before the JSON answer. A cut-off
  reply scored as no trade would look like a result, so the cap is 1,500 tokens and every run reports parse failures.
