# Architecture

The package has one public module (`api.py`), one command line entry point (`cli.py`) and an internal engine
(`_engine/`) of 29 modules. Everything the engine computes is **prequential**: a quantity used at block `b`
(usually one calendar month) is fitted on bars of blocks before `b` only.

## Data model

```
input bars (ts UTC, close, ret, flow, volume, oi)
  -> 5-minute UTC grid, complete UTC days (288 bars/day), monthly blocks
     (coarser bars, multiples of 5 minutes, sit on their own slots; no flow column -> returns-only background)
     r = 1e4 * ret          (returns in basis points; a return spanning a missing bar is not coded)
     f = flow               (signed order flow)
     o = 1e4 * dOI / OI     (open interest change, unused when OI is constant)
     pre-sample = first 20 days
```

A bar is *valid* when the values needed by a family are finite. Missing bars simply drop out; the grid does
not impute prices.

## Baseline ladder

For returns (`r`) and flow (`f`) separately, a small ladder of past-only models is fitted. Each member gets a
code length (the bits it needs to describe the data). The shortest code is `B*`; its standardised residual `z`
is the search field.

| Member | Model |
|--------|-------|
| `B0` | iid Student-t |
| `B1` | location (flow lags; AR lags for flow) + time-of-day scale + GARCH(1,1)-t volatility, fitted prequentially |
| `B1L` | `B1` plus extra lags (returns 1,2,3,6,12; flow 1,3,12) |
| `B1W` | `B1` with a weekday/Saturday/Sunday x time-of-day scale |
| `B1MT` / `B1MTL` | score-driven (Beta-t-GARCH) volatility, day-type x time-of-day scale, generic multi-horizon flow means in both factors; `B1MTL` adds the `B1L` lags |

The forecast API returns the selected member's conditional Student-t density: location `mu_bp`, scale
`sigma_bp`, degrees of freedom `dof` (variance = `sigma_bp^2 * dof / (dof - 2)`).

## Program grammar

A program is a readable rule: *which input*, *which filter*, *which effect*, *how long*. Every legal program in
a family is enumerated, screened with a fast score, and only the best few are refitted exactly.

| Family | Filter | Effect | Window |
|--------|--------|--------|--------|
| `CLOCK-LOC` | daily clock (UTC, NY, LON; weekdays option) | return location + / - | next 1-24 bars |
| `CLOCK-VOL` | same clocks | volatility scale | next 1-24 bars |
| `CLOCK-FLOC` | same clocks | flow | next 1-24 bars |
| `FLOW-STATE` | flow / price / drawdown threshold crossings (rarity levels) | price, flow | 3 / 12 / 48 bars |
| `PERIODIC` | cycle P and phase (not a divisor of one day) | location or volatility | 1-24 bars |
| `STATE-X` | trailing return (1 h to 5 days), new 1-day high/low, EMA of flow, round level, volatility regime, previous-bar flow/return shock | location, flow, volatility | 3-72 bars |
| `CLOCK-RET` | clock slot + sign of the trailing return | flow or price | inside / after the slot |
| `CLOCK-SIGNED` | clock slot + sign of the window's own opening flow/return | return | 4-36 bars |
| `DATED` | named date set (`FIRST_FRIDAY`, `LAST_BUSINESS_DAY`, or the dates flagged in a supplied `caldays` 0/1 column) | return location or volatility | 6-48 bars |
| `OOV` | nothing beyond its own feature tail: a learned proposer is distilled into one feature threshold | location, volatility or flow | 1-24 bars |

## Out-of-vocabulary family

Mechanisms outside the grammar can still be caught, without losing readable output. `family_oov` fits three
gradient-boosted heads (LightGBM) on a generic 56-feature matrix (return and flow lags and rolling sums,
log-volume ratio, log open-interest change, moving-average distances, drawdown, a realized-volatility ratio,
time-of-day and weekday) to predict next-bar return, its magnitude and flow. It uses the complete supplied
window: heads are fitted on the first two thirds and scored by the Spearman correlation of prediction and
target on the last third. A proposing head's extreme prediction bars are recovered by the best single-feature tail program (feature,
side, threshold at quantile q, kernel, response window, sign chosen by prequential bits on the first two
thirds); that program is reported and its episode bars (bars `t+1 .. t+w_post` after each trigger) are the
family's output.

**Gate (v1.2, background-matched).** Any market is partly predictable (volatility clustering, flow persistence,
volume-volatility links), so a head's correlation means something only against backgrounds of the same type. Per
head the gate uses two statistics: the correlation above, and the in-sample strength `T` of the distilled program
(the t of the target in its episode bars against all bars, best over response window and direction). Each is
compared with a threshold learned from `data/oov_gate_v12.json`, a pool of 402 pure-background worlds of three
generators. `family_oov.background_stats` describes a world by daily medians of standard stylised facts; each head
uses only the ones that can drive its target (`HEAD_FEAT`: return autocorrelation, flow-to-return link, leverage
and tails for `loc`; volatility clustering and memory, leverage, volume- and flow-volatility links for `abs`;
flow persistence and return-to-flow link for `flow`; time-of-day profile for all). For a world `x`, the 25
nearest pool worlds give mean `mu(x)` and spread `sd(x)` of the statistic; threshold = `mu + q sd`, with `q` the
`1 - 0.05/6` quantile of the pool's leave-one-out standardised residuals (normalised conformal), so about 5% of
pure-background worlds pass. If the 25th neighbour is farther than the 0.99 leave-one-out quantile of the same
distance, the statistic abstains (`heads[h]['abstained']`). A head proposes if any in-span statistic passes.
`api.scan` then drops an OOV program whose episodes lie more than 50% inside a frozen program's or a stronger OOV
program's episodes. `oov_gate_mode='fixed'` reproduces the v1.1 thresholds (`data/oov_gate.json`).

The frozen families keep their two-stage protocol; the OOV family runs beside them in `api.scan` when enabled
(`scan(..., oov=True)` or `mte scan --oov`; default off) and can be run alone with `scan(..., families=[],
oov=True)`. Sealed test (BENCHMARKS.md, section 10b): false claims 25 of 500 on noise and 0 of 241 on a generator
never used in development, recall 54 of 117 against LightGBM 70.

Structure is charged in bits: a program pays `1 + log2(number of programs in its family)` (or the hierarchical
class-prior code when a corpus is configured). A program is accepted only if its gain exceeds the structure
charge plus the null threshold.

## Nulls and confirmation

- **Null calibration.** For each family the whole search is re-run on null draws and the family maximum is
  collected. `tau` is the `1 - alpha_family` quantile of that maximum (alpha 0.01 split over the families).
  - clocks: residuals rotated circularly within each UTC day;
  - state and threshold families: the trigger/state series shifted by whole days (7-60);
  - periodic: within-day rotation of the return and flow residuals;
  - dated: the date flag rolled by whole days;
  - clock-return / clock-signed: sign series shifted by whole days or rotated within days.
  Sequential early stopping gives the same p-value rule with a reachable minimum p.
- **Two-stage protocol.** The engine searches the first two thirds of the window; each candidate is refitted
  on the last third and its null test is repeated there. A candidate is kept only when the confirmation gain
  is positive and the confirmation p-value passes. Duplicates with more than 50% overlapping bars are removed.
  Clock-signed programs report their full-window fit and a half-split stability check.

## Module map (`_engine/`)

| Module | Role |
|--------|------|
| `pipeline.py` | world loading, baseline ladder, family orchestration, `run_world` |
| `search_confirm.py` | two-stage search + confirmation, result rows |
| `worlds.py` | train split helper, baseline grids, held-out scoring |
| `background_ladder.py` | `B0` / `B1` / `B1L` / `B1W` baseline members |
| `background_models.py` | `B1M` / `B1MT` / `B1MTL` / `B2N` members |
| `background_hstep.py` | multi-step variance closed form |
| `fitting.py` | joint prequential MAP fitter (location + log-scale, sign rule) |
| `student_t.py` | Student-t density and fitting helpers |
| `actors_clock.py`, `actors_daily.py`, `actor_columns.py` | single-actor clock designs and series fits |
| `actors_threshold.py`, `actors_pooled.py` | threshold-actor triggers and pooled actor fits |
| `family_periodic_state.py` | PERIODIC and STATE-X families |
| `family_clock_signed.py`, `family_clock_return.py` | CLOCK-SIGNED and CLOCK-RET families |
| `family_dated.py` | DATED family |
| `family_oov.py` | OOV family: gradient-boosted proposer, background-matched gate with abstention, single-feature-tail distillation |
| `episodes.py` | episode bars and overlap test of accepted programs |
| `clock_grammar.py` | typed program grammar and menu enumeration |
| `rival.py`, `rival_plus.py` | information-matched (binned) and tail-resolving rivals |
| `priors.py` | class prior over program classes (code length prior) |
| `sequential_null.py` | sequential null machinery and early stop |
| `state_null.py` | state-series null check |
| `confirm_sequential.py`, `confirm_window.py` | family-specific window confirmation tests |
| `bench_data.py`, `bench_scores.py` | world file loading, density scores and bootstrap helpers |

## Determinism and speed

All randomness comes from fixed seeds (`seed_rot`, `seed_x`) and the same input gives the same output. The
heaviest parts are the null loops: each draw re-runs a family search. Most time is spent in NumPy and Numba
kernels; the first call compiles them. The OOV proposer uses LightGBM with a fixed seed. `scan` uses one
process.

## Design rules that keep false claims low

1. Every candidate pays its code length; simpler programs win ties.
2. The null repeats the *search*, not a single fixed test.
3. Confirmation lives on data not used to pick the candidate.
4. A family without a valid confirmation null cannot accept.
5. Nothing is tuned on the test worlds; configuration is fixed across datasets.
