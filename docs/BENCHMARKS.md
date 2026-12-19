# Benchmarks

Every number here comes from an evaluation fixed before its data was seen. The 14 chart cards in
[`figures/`](figures) show the same results. The scorecard (card 14) records the verdict of each of the fifteen
comparisons.

## Definitions

- **D** — mean log-score gain over the unconditional Student-t baseline `B0`, in bits per bar (higher is
  better). Positive means the density forecast beats an iid fit.
- **E** — mean log-score gain on event bars (planted windows or scheduled releases).
- **F** — QLIKE of the variance forecast (lower is better).
- **CRPS** — continuous ranked probability score of the 30-minute return distribution (lower is better).
- **Power** — share of planted mechanisms detected; **false calls** — share of ordinary ("null") episodes
  flagged as mechanisms.
- **Paired intervals** — 95% day-block bootstrap of the difference against the named rival.

## 1. Density forecast on real 5-minute data (card 02)

15 markets: FX (EURUSD, GBPUSD, EURGBP 2015-2021), gold (2010-2017), Nasdaq futures (2013-2017), SPY
(2019-2022), nine crypto perpetuals (2020-2023). 72 market-years, 3 rivals: GARCH-t, HAR, LightGBM quantile
model. All methods share the same bars and warm-up.

- Best D in **71 of 72** market-years (LightGBM 1). Paired lead 95% interval above zero on all 15 markets.
- Best E (event bars) in **61 of 72**.
- Best F (volatility, QLIKE) in **30 of 72**; LightGBM 35 — the engine **loses** here.

| Market | Engine D | Best rival D | Lead |
|--------|---------:|-------------:|-----:|
| DOGE | 0.63 | 0.34 | +0.29 |
| BTC | 0.61 | 0.24 | +0.37 |
| XRP | 0.61 | 0.27 | +0.34 |
| NQ | 0.57 | 0.32 | +0.25 |
| AVAX | 0.57 | 0.28 | +0.29 |
| BNB | 0.56 | 0.28 | +0.28 |
| TRX | 0.55 | 0.30 | +0.25 |
| LINK | 0.55 | 0.23 | +0.32 |
| XAUUSD | 0.50 | 0.19 | +0.31 |
| ADA | 0.49 | 0.22 | +0.27 |
| GBPUSD | 0.49 | 0.47 | +0.02 |
| SOL | 0.48 | 0.23 | +0.25 |
| SPY | 0.39 | 0.29 | +0.10 |
| EURGBP | 0.38 | 0.36 | +0.02 |
| EURUSD | 0.31 | 0.29 | +0.02 |

## 2. Hourly US stocks against deep rivals (card 03)

40 large-cap US stocks, hourly bars 2005-2015 (435 stock-years). Rivals: a canonical LSTM (max 100 epochs,
early stopping), a TCN (Bai et al. reference code), and TimesFM 2.5 zero-shot on 10 stocks for one year.

- vs LSTM: best D on **435 of 435** stock-years; best E 379 of 435; best F (QLIKE) 317 of 435 (LSTM 118).
- vs TCN: best D on **435 of 435**; best E 370 of 435; best F 311 of 435 (TCN 124).
- vs TimesFM: best D **10 of 10**; best E 10 of 10; best F 9 of 10.
- 95% paired interval above zero against both deep models on every stock.

## 3. Other bar sizes (card 04)

The same forecast protocol on 15-minute, 60-minute, 240-minute and daily bars (15 streams each; 39 for hourly
US stocks, 427 stock-years).

| Bar size | Stream-years | Best D | Streams with paired lead CI > 0 | Verdict |
|----------|-------------:|-------:|--------------------------------:|---------|
| 15 minutes | 72 | 72 | 15 of 15 | on par |
| 60 minutes | 72 | 71 | 15 of 15 | on par |
| 240 minutes | 67 | 64 | 15 of 15 | on par |
| 1 hour US | 427 | 427 | 39 of 39 | on par |
| 1 day | 65 | 43 | 11 of 15 | **loses** |

## 4. Scheduled releases: the path of the return (card 05)

30-minute return distribution after US employment reports, retail sales and FOMC decisions, issued before the
release. 608 training events, 284 test events; four streams (EURGBP, EURUSD, GBPUSD, SPY).

| Method | CRPS | CRPS difference vs engine (95% CI) | 90% interval coverage |
|--------|-----:|-------------------------------------:|----------------------:|
| **Engine** | **11.77** | — | 69.4% |
| GARCH-EV | 12.12 | -0.35 [-0.68, -0.05] | 71.1% |
| LightGBM-Q | 12.92 | -1.15 [-1.86, -0.44] | 85.6% |
| CLIM-EV | 13.29 | -1.52 [-2.80, -0.47] | 95.1% |

Mixed verdict: the engine has the best CRPS but its 90% intervals only cover 69% of outcomes.

## 5. Volatility forecast on real data (card 06)

QLIKE of the variance forecast on the same 72 market-years as section 1. The engine is best in 30 of 72
(LightGBM quantile 35, HAR 6, GARCH-t 1): **loses**.

## 6. Fresh synthetic worlds (card 06)

Four fresh synthetic sets (returns from a known process with different regimes), same forecast protocol.

| Set | Engine D | GARCH-t D | LightGBM D | Verdict |
|-----|---------:|----------:|-----------:|---------|
| R1 | 0.0869 | 0.0915 | 0.0927 | slightly behind both |
| J | 0.1643 | 0.1366 | 0.1590 | ahead of both |
| K100 | 0.0867 | 0.0902 | 0.0903 | slightly behind both |
| K50 | 0.0747 | 0.0887 | 0.0724 | ahead of LightGBM, behind GARCH-t |

Discovery on the same sets: 7 of 59 identifiable mechanisms, false share 10 of 20, 0 false accepts on 24
control worlds.

## 7. Discovery on two-year synthetic worlds (card 08)

72 worlds, 66 planted mechanisms (48 identifiable), 8 control worlds. Matched false-claim rate: no rival has a
find on a control world.

| Method | Recall (of 66 planted) | False finds | Controls |
|--------|-----------------------:|------------:|---------:|
| **Engine** | **18** (18 of 48 identifiable) | 10 of 50 accepts (Wilson UB 0.33) | 0 of 8 |
| Event study (BH q = 1e-12) | 6 | 6 clusters | 0 |
| LASSO (BIC) | 7 | 123 | 2 |

By trigger class (identifiable): clock 11/24, calendar clock 2/16, periodic 5/6, state 0/12, latent 0/8.
By difficulty: easy 10/22, medium 6/21, hard 2/23.

## 8. False claims on pure noise (card 07)

500 pure-noise worlds (background-only, no planted mechanism), same window length and search:

- worlds with any false claim: **0 of 500** (Wilson 95% upper bound 0.76%)
- crashes: 0.

**Realistic-background noise (added in 1.2.2).** 1,060 further noise worlds with no planted mechanism but a
realistic background: volatility clustering, an intraday volatility pattern, and in about 40% of them an intraday
order-flow pattern. Default engine:

- worlds with any false claim: **33 of 1,060 = 3.1%** (Wilson 95% interval 2.2-4.3%)
- accepted families: clock-time flow effects (CLOCK-FLOC), signed clock effects and periodic effects; most of them
  pick up the background's own intraday flow pattern rather than chance
- one world crashed version 1.2.1 (`KeyError: 'ABSF1'` in the confirm stage); fixed in 1.2.2, and that world is
  included in the count above.

## 9. Blind two-year worlds: final vs previous system (card 09)

64 fresh worlds (51 identifiable mechanisms, 1 non-identifiable, 12 controls), frozen before seeing the data.

- Identifiable recall: previous system 2 of 51 -> final system **9 of 51** (+0.137, 95% CI [0.059, 0.235]).
- Control worlds with a false claim: 0 of 12, both systems.
- False share (accepts that match no mechanism): 3 of 19, Wilson UB 0.376 (above the 0.35 bar; ruled pass
  within noise).
- Non-identifiable world: 0 of 1.
- Crashes: 0.

## 10. Outside the vocabulary (card 10)

Task B, 174 generated worlds (138 search worlds + 36 replication), 12 mechanism types taken from the
market-microstructure literature that the engine's grammar cannot express (queue depletion, informed flow,
icebergs, stop cascades, meta-orders, self-exciting jumps and others). 121 identifiable mechanisms; benchmark
frozen before results.

| Method | Identifiable recall | Wrong share among worlds with output | Controls |
|--------|--------------------:|-------------------------------------:|----------|
| **Engine + OOV family (opt-in)** | **63 / 121 (52.1%)** | 4 of 67 (6.0%) | 3 of 36 (calibration set) |
| Engine v1 (frozen grammar) | 2 / 121 (1.7%) | 0 of 2 | 0 of 36 |
| LightGBM | 71 / 121 (58.7%) | 5 of 77 (6.5%) | 4 of 36 |
| PySR | 60 / 121 (49.6%) | 4 of 64 | 4 of 36 |
| Event study | 9 / 121 (7.4%) | 123 of 132 | 36 of 36 |
| LASSO | 0 / 121 | 132 of 132 | 36 of 36 |

Competitor-friendly worlds (where a generic learner should win): v1 engine 0 of 6, all rivals 6 of 6.

**Previous gate (release v1.1).** The opt-in out-of-vocabulary family (off by default) adds: three gradient-boosted heads (next return, its magnitude,
flow) on a generic feature matrix, fitted on the first two thirds of the supplied window; a head whose
out-of-sample Spearman correlation on the last third clears a frozen threshold calibrated on 36 pure-background
control worlds (quantile 0.9833) proposes; its extreme prediction bars are distilled into one readable
feature-tail program (feature, side, threshold, kernel, response window) and that program's episode bars are
the output. The 36 controls in the table are the calibration set (in-sample); the 6 competitor-friendly worlds
are the same for both engines.

Pre-registered split of the 121 mechanisms (hash of set and world, fixed before evaluation): development 56
(OOV family 36/56, LightGBM 38/56) and held-out 65 (OOV family **27/65**, LightGBM **33/65**). The held-out
half shows the target was **not** met: recall remains 6 mechanisms below LightGBM.

**Independent noise-pool check (the gate does not transfer across background generators).** On 200 pure-noise
worlds from the A0-3 generator the same gate passed 142 (71%; abs head 130, flow 46, loc 0) and would emit
accepted programs on them, where the default engine claims 0 of 500. Recalibrating the thresholds on the
combined pure-background pool (36 Task B controls + 200 noise worlds) raises them to loc 0.057, abs 0.387,
flow 0.327 (family-wise ~5% on that pool) and leaves only 11 of 121 Task B worlds above a gate. A gate
calibrated on one background class is not a universal false-claim control; therefore the family is **opt-in**
(`scan(..., oov=True)` / `mte scan --oov`) and the default `scan` stays the frozen engine (2/121; 0/500 noise). By type: metaorder_sqrt
11/11, queue_depletion 10/11, stop_cascade 10/11, volume_algo 10/11, informed_vpin 9/11, leverage_feedback 5/11,
oi_deleveraging 5/11, iceberg_level 2/11, momentum_ignition 1/11, hawkes_jumps 0/11, hmm_trend 0/4,
ma_reversion 0/7 (LightGBM in brackets for the zero/low types: 0, 0, 1, 2, 4).

Forecast on the same 174 worlds (D, n = 172): **Engine 0.2368**, LightGBM quantile 0.1497, GARCH-t 0.1278,
HAR 0.0702, LSTM -0.0126, DLinear -0.0374, seasonal naive -0.5886. Paired engine-minus-rival D intervals:
seasonal +0.825 [0.773, 0.881], DLinear +0.274 [0.266, 0.284], LSTM +0.249 [0.239, 0.261], HAR +0.167
[0.160, 0.173], GARCH-t +0.109 [0.103, 0.116], LightGBM +0.087 [0.079, 0.095]. Event-window excess (ETx):
engine -0.066 vs seasonal naive +0.253, DLinear +0.042, LSTM +0.019, GARCH-t -0.009, LightGBM -0.031; not
positive, so the engine does not beat all rivals on event-window-specific compression.

The v1 engine's accepted programs added almost nothing to its own forecast (D equals its baseline `B*` alone):
the forecast strength comes from the baseline model, not from discovery.

### 10b. OOV v1.2: background-matched gate, sealed test

The v1.1 gate used one fixed threshold per head, calibrated on controls of the benchmark's own generator, and
passed 71% of noise worlds from another generator. v1.2 (this release) keeps the proposer and the distillation
unchanged and replaces the gate:

- **Two statistics per head:** the v1.1 out-of-sample Spearman correlation and the in-sample strength T of the
  distilled program (t of the target in its episode bars against all bars).
- **Background-matched threshold:** from a pool of 402 pure-background worlds of three generators (Task B
  synthetic 70, Task B on real perpetual backgrounds 32, A0-3 noise 300), the 25 worlds nearest to the test
  world in that head's background properties (daily medians of volatility clustering, leverage, volume- and
  flow-volatility links, flow persistence, intraday profile, tails) give the expected statistic and its spread;
  threshold = mean + q x spread, with q the (1 - 0.05/6) quantile of leave-one-out pool residuals
  (normalised conformal). About 5% of pure-background worlds pass per world.
- **Abstention:** a statistic whose background lies outside the pool's span (25th-neighbour distance above the
  0.99 leave-one-out quantile) makes no claim.
- **Duplicates:** an OOV program whose episodes lie more than 50% inside a frozen program's, or a stronger OOV
  program's, episodes is dropped (the frozen families' own rule).

Design on development worlds only; pre-registered (hashes of code, data plans and scorers) before the sealed
data existed; scored once. Sealed data: 174 fresh Task B worlds (new seeds, 117 identifiable mechanisms), 500
A0-3 noise worlds never used in development, and 241 control worlds of the A0-6 generator, which no development
step, pool or calibration used (41 existing + 200 built fresh for this test).

| Method | Recall, 117 identifiable | Wrong outputs | False claims: synthetic controls | real-background controls | A0-3 noise | A0-6 (unseen generator) |
|--------|------:|------:|------:|------:|------:|------:|
| **OOV v1.2** | **54 (46%)** | 2 of 56 | **1 / 30** | **0 / 12** | **25 / 500 (5.0%)** | **0 / 241** |
| OOV v1.1 | 61 (52%) | 1 of 62 | 6 / 30 | 1 / 12 | 360 / 500 (72%) | 241 / 241 |
| LightGBM | 70 (60%) | 3 of 73 | 7 / 30 | 3 / 12 | 383 / 500 (77%) | 241 / 241 |
| Event study | 8 (7%) | 124 of 132 | 30 / 30 | 12 / 12 | 500 / 500 | 241 / 241 |
| LASSO | 0 | 132 of 132 | 30 / 30 | 12 / 12 | 500 / 500 | 77 / 241 |

- **Transfer rule (fixed in advance: false claims at most 10% on synthetic controls, noise and the unseen
  generator): passed** (3.3%, 5.0%, 0%). The 95% upper bound on the unseen generator is 1.6%.
- **Recall cost:** v1.2 finds fewer mechanisms than LightGBM (paired: 6 found only by v1.2, 22 only by LightGBM,
  exact McNemar p = 0.004) and than v1.1 (7 vs 14, p = 0.19, not significant). The loss is in mechanisms that act
  through order-flow persistence: meta-orders 8/11 (LightGBM 11), queue depletion 6/11 (10), volume algorithms
  7/11 (11). Inside one world these look like a background with more persistent flow, so a gate that is honest
  on unfamiliar backgrounds must demand more there. Gains: momentum ignition 3/11 (LightGBM 2), self-exciting
  jumps 1/11 (0), informed flow 11/11 (10).
- **How the false claims fall:** on the unseen A0-6 generator, v1.1 and LightGBM claim a mechanism in every
  world, through the flow head (A0-6 order flow is highly predictable). v1.2's flow statistics abstain there
  (outside the pool), and its other heads, which are in span, stay silent (v1.1's volatility head passed 27 of
  the 200 fresh worlds, v1.2's 0). On A0-3 noise v1.2 passes 25 of 500, the designed 5%.
- **Checks:** a passing head always yields an accepted program (22 of 22 cases on 20 noise worlds run through the
  full `scan` path), so false claims equal gate passes; the release gate reproduces the development decisions
  on all 56 development worlds.
- The family stays **opt-in** (`scan(..., oov=True)` / `mte scan --oov`). The default `scan` is the frozen engine
  (2 of 121 here; 0 of 500 on noise).

## 11. Known effects: scheduled releases and clock times (card 11)

Task C: 20 real-market streams (FX, gold, SPY, crypto perpetuals).

- Classic market-clock volatility (London 16:00 fix, London 07:00 open, crypto quarter-hours): the volatility
  bump is realized x1.42-1.56 (fix), x1.01-1.20 (open), x1.14-1.24 (quarter-hour) vs predicted x1.59-1.72,
  x1.34-1.41, x1.18-1.27. Ratio realized/predicted 0.79-0.92 (fix), 0.86-0.98 (open), 0.87-1.02
  (quarter-hour): **already priced** in the engine's baseline forecast. An event study "finds" these clocks but
  72-94% of fake times pass its test.
- Scheduled releases (employment report, retail sales, FOMC): an event study that is given the release calendar
  finds them (employment 4 of 5 streams, retail 2 of 5, FOMC 4 of 5).
- The engine, given no calendar and with no volatility term for dated days, found **0 of them**; its 11 accepted
  programs on the 20 streams are all not on the documented list.
- A rerun that gives the engine the release calendar and adds a dated volatility kernel is a separately
  pre-registered change and is not part of this release.

## 12. Break dating (card 13)

23 two-year worlds where a mechanism turns on or off mid-sample; 12 controls. A hit is dating the change
within 10 days.

| Method | Hit rate | False breaks on controls |
|--------|---------:|-------------------------:|
| Engine | 0 of 23 | 1 of 12 |
| PELT | 0 of 23 | 2 of 12 |
| BOCPD | 0 of 23 | 0 of 12 |

The engine does find a program on 20 of the 23 break worlds, but cannot say when the program started or
stopped.

## 13. Hidden forced seller (card 12)

1,200 synthetic panels of 100 names (seed fixed), three planted classes among ordinary repricing: reversion
(0.2), rotation (0.3), hidden seller (0.3). 1% false-alarm setting calibrated on null panels.

| Method | Power (0.3 seller) | False alarms on repricing | False alarms on shocks |
|--------|-------------------:|--------------------------:|-----------------------:|
| Engine detector | 0.71 | 0.27 | 0.01 |
| Engine system (3.3% alarms) | 0.80 | 0.19 | 0.01 |
| Chi-square | 0.93 | 1.00 | 0.03 |
| LSTM | 0.93 | 1.00 | 0.04 |
| KL | 0.60 | 0.77 | 0.01 |
| Kalman | 0.80 | 0.88 | 0.01 |
| CUSUM | 0.23 | 0.42 | 0.24 |

Mixed verdict: chi-square has more power, the engine has far fewer false calls on ordinary repricing. The full
operating curve (card 12) costs one pass over the panels; computed after the main run.

## 14. Do explanations recur? (card 13)

20 real streams scanned twice with different methods:

- 11 accepted programs in total, 9 distinct explanations, 1 recurring across two streams (`CLOCK-LOC`,
  minute 67, `PRICE-` on EURGBP and EURUSD).
- Programs kept in both halves: 10 of 10; Kendall tau between halves: +1, +1, -1 on the streams with several
  programs.

## Reproducing

The engine in this package is the one used for all results above; its frozen families reproduce the stored
reference outputs exactly, and the out-of-vocabulary family is additional (section 10). The benchmark harnesses
and datasets themselves are not part of this package.
