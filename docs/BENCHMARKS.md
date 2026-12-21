# Benchmarks (v1.3.0)

Every number below comes from **Market Theory Engine 1.3.0** under evaluation rules fixed before the test data was scored. All return forecasts in v1.3.0 are **strictly causal** (no contemporaneous order flow is ever used to predict the same bar's return). Every loss and caveat is published alongside every win.

The 14 chart cards in [`figures/`](figures) show the same results; card 14 summarizes all 15 comparisons.

> **Disclosure regarding v1.2 baseline numbers:** In v1.2.x, when a dataset included a `flow` column, the baseline location regression included same-bar `flow_t` alongside lagged features when forming `ret_t` forecasts (affecting crypto perpetuals, Nasdaq futures, gold, and hourly stocks with flow, but not FX, SPY, or synthetic return-only sets). v1.3.0 eliminates this completely and runs strictly causally on every benchmark below.

## Definitions

- **D** — mean log-score gain over the unconditional Student-t baseline `B0`, in bits per bar (higher is better).
- **E** — mean log-score gain on extreme event bars (scheduled releases or high-impact windows).
- **F** — QLIKE loss of the variance forecast (lower is better).
- **CRPS** — continuous ranked probability score of the 30-minute post-release return distribution, in basis points (lower is better).
- **Paired intervals** — 95% day-block bootstrap confidence interval of the difference against the named rival.

---

## 1. Real 5-minute return & volatility forecasts (cards 02 & 06)

15 real markets: FX (EURUSD, GBPUSD, EURGBP, 2015–2021), gold (XAUUSD, 2010–2017), Nasdaq futures (NQ, 2013–2017), SPY (2019–2022), and nine crypto perpetuals (2020–2023). 72 market-years against GARCH-t, HAR, and LightGBM quantile regression on identical bars and warm-up.

- **Return density (D):** best in **72 of 72** market-years (rivals: 0 of 72). 95% paired bootstrap lead above zero on **all 15 markets** (`+0.013` to `+0.111` bits/bar strictly causal).
- **Volatility (F, QLIKE):** best in **69 of 72** market-years (HAR 2, LightGBM 1, GARCH-t 0), and best full-span QLIKE on **15 of 15 markets** — flipping the v1.2 loss (`30 of 72`) into a decisive win.
- **Event bars (E):** best in **26 of 72** market-years; LightGBM leads with **44 of 72** (GARCH-t 2) — **honest loss**.

| Market | Engine D | Best rival D | Causal lead (95% CI) | Engine F (QLIKE) | LightGBM F |
|--------|---------:|-------------:|---------------------:|-----------------:|-----------:|
| GBPUSD | 0.4909 | 0.4687 (LGBM) | +0.0223 [+0.0207, +0.0240] | 0.4302 | 0.7269 |
| SPY | 0.3938 | 0.2828 (GARCH-t) | +0.1110 [+0.1015, +0.1211] | 0.2658 | 0.5942 |
| EURGBP | 0.3801 | 0.3603 (LGBM) | +0.0198 [+0.0187, +0.0210] | 0.4176 | 0.6377 |
| DOGE | 0.3700 | 0.3471 (LGBM) | +0.0230 [+0.0178, +0.0297] | 0.5501 | 0.6120 |
| NQ | 0.3543 | 0.3175 (LGBM) | +0.0368 [+0.0343, +0.0395] | 0.5726 | 0.9478 |
| EURUSD | 0.3167 | 0.2936 (LGBM) | +0.0230 [+0.0218, +0.0243] | 0.3618 | 0.5288 |
| TRX | 0.3144 | 0.2994 (LGBM) | +0.0150 [+0.0132, +0.0167] | 0.3556 | 0.3977 |
| BNB | 0.3035 | 0.2830 (LGBM) | +0.0205 [+0.0183, +0.0228] | 0.3467 | 0.3889 |
| AVAX | 0.3001 | 0.2795 (LGBM) | +0.0206 [+0.0181, +0.0231] | 0.3295 | 0.3712 |
| XRP | 0.2897 | 0.2753 (LGBM) | +0.0144 [+0.0126, +0.0161] | 0.3767 | 0.4167 |
| BTC | 0.2687 | 0.2408 (LGBM) | +0.0279 [+0.0231, +0.0332] | 0.3704 | 0.4474 |
| SOL | 0.2520 | 0.2350 (LGBM) | +0.0169 [+0.0149, +0.0190] | 0.3411 | 0.3924 |
| ADA | 0.2444 | 0.2270 (LGBM) | +0.0174 [+0.0157, +0.0193] | 0.3346 | 0.3774 |
| LINK | 0.2387 | 0.2256 (LGBM) | +0.0131 [+0.0116, +0.0146] | 0.2921 | 0.3273 |
| XAUUSD | 0.2089 | 0.1948 (LGBM) | +0.0141 [+0.0129, +0.0153] | 0.2979 | 0.4968 |

---

## 2. Hourly US stocks against deep and classical rivals (card 03)

40 large-cap US stocks, hourly bars 2005–2015 (435 stock-years). Rivals: canonical LSTM (max 100 epochs, early stopping), TCN (Bai et al. reference architecture), zero-shot TimesFM 2.5 (10 stocks, 1 year), plus classical GARCH-t, HAR, LightGBM, and XGBoost (39 stocks, 427 stock-years).

- **vs LSTM:** ahead on **40 of 40** stocks (95% CI > 0 on every stock; `432 of 435` stock-years on D; `354 of 402` on E; `348 of 435` stock-years and **40 of 40** full stocks on QLIKE F; mean QLIKE **1.84** vs `3.32`).
- **vs TCN:** ahead on **40 of 40** stocks (95% CI > 0 on every stock; `433 of 435` stock-years on D; `352 of 402` on E; `346 of 435` stock-years and **40 of 40** full stocks on QLIKE F; mean QLIKE **1.84** vs `3.15`).
- **vs TimesFM 2.5 (zero-shot):** best D **10 of 10** (`10/10` CI > 0), best E **10 of 10**, best F **9 of 10** (mean QLIKE **1.16** vs `1.46`).
- **vs classical rivals (39 stocks):** best D in **386 of 427** stock-years (`39/39` CI > 0 vs GARCH-t and HAR, `36/39` vs LightGBM, `37/39` vs XGBoost); mean QLIKE **1.85** (down from `12.87` in v1.2, vs GARCH-t `3.62`, HAR `4.00`, XGBoost `4.03`, LightGBM `7.87`; `30 of 39` full stocks won). **Caveat:** GARCH-t leads classical event-bar `E` (`298 of 395` stock-years).

---

## 3. Other bar sizes (card 04)

The same 15 real markets resampled to 15-minute, 60-minute, 240-minute, and daily bars, evaluated strictly causally against GARCH-t, HAR, and LightGBM. Pre-specified parity rule: best D in `>= 80%` of market-years AND 95% paired lead CI > 0 on `>= 80%` of markets.

| Bar size | Market-years | Best D | Markets CI > 0 vs best rival | Best F (QLIKE) | Verdict |
|----------|-------------:|-------:|-----------------------------:|---------------:|---------|
| 5 minutes | 72 | **72 (100%)** | **15 of 15** | **69 of 72** | **win** |
| 15 minutes | 72 | **72 (100%)** | **15 of 15** | **66 of 72** | **on par** |
| 60 minutes | 72 | **70 (97%)** | **15 of 15** | **68 of 72** | **on par** |
| 240 minutes | 67 | **62 (93%)** | **15 of 15** | **59 of 67** | **on par** |
| 1 hour US | 435 | **432–433** vs deep | **40 of 40** vs deep | **40 of 40** vs deep | **win** |
| 1 day | 65 | **40 (62%)** | 10 of 15 (13 of 15 vs LGBM) | 27 of 65 (12/15 full) | **loses** |

On daily bars, v1.3.0 eliminates the ~240-day warm-up discard and adds parsimonious ridge-regularized daily models, reaching `40 of 65` strictly causal market-years (v1.2's `43 of 65` included contemporaneous daily flow on flow-bearing markets), but still loses full-span density on EURGBP and EURUSD and misses the 80% parity rule.

---

## 4. Scheduled releases: 30-minute return path (card 05)

30-minute return distribution after US employment reports, retail sales, and FOMC decisions, issued before the release (597 training events pre-2020, 284 test events 2020+; EURGBP, EURUSD, GBPUSD, SPY). v1.3.0 adds Adaptive Conformal Inference (ACI) calibration on top of its Student-t multi-step event forecast.

| Method | CRPS (bp, lower is better) | 90% interval coverage (target 90%) |
|--------|---------------------------:|-----------------------------------:|
| **Engine v1.3.0 (adaptive conformal)** | **11.69** | **88.4%** |
| Engine v1.2 | 11.77 | 69.4% |
| GARCH + events | 12.02 | 71.8% |
| LightGBM quantile | 13.01 | 84.2% |
| Event climatology | 13.16 | 94.0% |

v1.3.0 resolves v1.2's severe interval under-coverage (`69.4% -> 88.4%`) while keeping the lowest CRPS (`-1.31 bp [-2.00, -0.62]` vs LightGBM, `-1.46 bp [-2.35, -0.66]` vs climatology; paired CI vs v1.2 crosses zero at `[-0.55, +0.44]`).

---

## 5. Fresh synthetic forecasting worlds (card 06)

128 fresh synthetic worlds across four data-generating regimes (standard GARCH/seasonal, jump-diffusion, and two high-kurtosis heavy-tail regimes). In v1.2 the engine trailed GARCH-t and LightGBM on 3 of 4 sets; in v1.3.0 it ranks **#1 in all 4 of 4 regimes**:

| Regime | Worlds | Engine v1.3.0 D | LightGBM D | GARCH-t D | Engine v1.2 D |
|--------|-------:|----------------:|-----------:|----------:|--------------:|
| Standard | 48 | **0.1050** | 0.0991 | 0.0981 | 0.0937 |
| Jump-diffusion | 32 | **0.1798** | 0.1645 | 0.1384 | 0.1713 |
| Heavy tail A | 24 | **0.1025** | 0.0957 | 0.0944 | 0.0913 |
| Heavy tail B | 24 | **0.0910** | 0.0732 | 0.0844 | 0.0701 |

Pooled lead across all 128 worlds (95% CI): `+0.0107 [+0.0090, +0.0123]` vs LightGBM, `+0.0157 [+0.0126, +0.0192]` vs GARCH-t, and `+0.0124 [+0.0113, +0.0134]` vs v1.2.

---

## 6. False claims on 1,000 realistic-background noise worlds (card 07)

1,000 fresh synthetic worlds with **no planted mechanism**, but a realistic background: volatility clustering, an intraday volatility profile, and in ~40% of worlds a smooth intraday order-flow pattern.

- **Default engine v1.3.0:** **3 of 1,000 (`0.30%`, Wilson 95% CI `0.10–0.88%`)**, 0 crashes — **10× lower** than v1.2 (`33 of 1,060 = 3.1%`, 95% CI `2.2–4.3%`).
- **By family:** `CLOCK-FLOC` 1/1,000, `STATE-X` 1/1,000, `PERIODIC` 1/1,000; `CLOCK-LOC`, `CLOCK-RET`, and `DATED` 0/1,000 each.
- **Opt-in `--oov` on 500 of the same realistic noise worlds:** **15 of 500 (`3.0%`, 95% CI `1.8–4.9%`)** with zero external reference pool (vs LightGBM `77%`, Event Study `100%`, LASSO `100%`).

---

## 7. Discovery on two-year synthetic worlds & state triggers (card 08)

72 two-year synthetic worlds (66 planted mechanisms + 8 pure-background control worlds), compared at matched zero-control false-claim rate against LASSO (BIC) and Event Study (BH `q = 1e-12`):

| Method | Recall (of 66 planted) | False accepts / share | Empty control worlds |
|--------|-----------------------:|----------------------:|---------------------:|
| **Engine v1.3.0** | **18 / 66** | **3 of 49 (6.1%, Wilson UB 16.5%)** | **0 of 8** |
| Engine v1.2 | 18 / 66 | 10 of 50 (20.0%, Wilson UB 33.0%) | 0 of 8 |
| LASSO (BIC) | 7 / 66 | 123 false finds | 2 of 8 |
| Event study (BH `q = 1e-12`) | 6 / 66 | 6 false clusters | 0 of 8 |

- **By trigger class (v1.3.0):** periodic **5/6**, clock **10/24**, state **2/12** (up from `0/12` in v1.2), calendar clock **1/16**, latent **0/8** (tested directly on card 12).
- **By difficulty (v1.3.0):** easy **9/22**, medium **7/21**, hard **2/23**. `0` crashes.
- **v1.3.0 vs v1.2:** preserves the ~3× recall advantage over LASSO and Event Study while cutting false accepts by **more than 3×** (`20.0% -> 6.1%`) and unlocking state-triggered discovery.

**Dedicated state-triggered confirmation (two fresh sets, 72 planted + 24 controls):**
- Set 1: **7 of 36 (`19.4%`)**, `7/7` precision, `0/12` controls.
- Set 2: **3 of 36 (`8.3%`)**, `3/3` precision, `0/12` controls.
- Pooled: **10 of 72 (`13.9%`)** with **100% precision** and **0 of 24 (`0.0%`)** control false claims (strong flow reversals and liquidation cascades recovered cleanly; subtle medium/hard state triggers remain mostly missed).

---

## 8. Calibrated synthetic market generator (card 09)

`MTEGenV3` evaluated on 20 hourly equity tickers × 3 random seeds against five generative baselines: TimeGAN (OHLCV LSTM), RTS-GAN, GARCH-t Monte Carlo, GJR-skew-t, and EGARCH-t. Scored on a 6-metric composite rank (lower is better: discriminator accuracy error, predictive MAE, excess kurtosis error, Hill tail-index error, ACF error, leverage error).

| Generator | Composite rank (lower = better) | Discriminator error | Kurtosis error | Hill tail error | Leverage error | TSTR loss |
|-----------|--------------------------------:|--------------------:|---------------:|----------------:|---------------:|----------:|
| **MTEGenV3** | **2.42** (#1) | **0.0130** | **0.935** | **0.261** | **0.0066** | 0.0100 |
| GARCH-t MC | 2.83 | 0.0157 | 1.412 | 0.601 | 0.0133 | **0.0023** |
| GJR-skew-t | 2.99 | 0.0222 | 1.674 | 0.610 | 0.0137 | 0.0025 |
| EGARCH-t MC | 3.52 | 0.0264 | 2.338 | 0.671 | 0.0130 | 0.0151 |
| RTS-GAN | 4.33 | 0.0478 | 1.106 | 0.566 | 0.0138 | 0.2418 |
| TimeGAN | 4.91 | 0.0722 | 2.138 | 0.875 | 0.0114 | 0.1528 |

95% paired bootstrap intervals on composite rank are strictly above zero against **all five rivals** (wins: `20/20` vs TimeGAN, `20/20` vs RTS-GAN, `16/20` vs EGARCH, `15/20` vs GJR, `13/20` vs GARCH-t). **Honest caveat:** on the co-primary TSTR one-step GRU loss, `MTEGenV3` (`0.0100`) strongly beats TimeGAN (`0.1528`) and RTS-GAN (`0.2418`), but trails plain GARCH-t (`0.0023`) and GJR-GARCH (`0.0025`).

---

## 9. Mechanisms outside the vocabulary — opt-in `--oov` (card 10)

874 fresh worlds spanning 11 microstructure mechanisms outside the fixed grammar (116 identifiable planted worlds: 94 synthetic backgrounds + 22 real-crypto backgrounds), 36 pure controls (24 synthetic + 12 real-crypto), 500 realistic-background noise worlds, and 200 worlds from an unseen heavy-flow generator.

Unlike v1.2 (which depended on a shipped 402-world reference pool and abstained on unfamiliar generators), v1.3.0 uses a **self-calibrating 4-head LightGBM residual proposer + multi-block rule distillation + in-sample circular shift null** with **zero external reference pool and zero abstention**:

| Method | Recall (identifiable) | Wrong outputs | Synthetic controls | Real-crypto controls | Realistic noise (500) | Unseen generator (200–241) |
|--------|----------------------:|--------------:|-------------------:|---------------------:|----------------------:|---------------------------:|
| **v1.3.0 `--oov` (zero pool)** | **51 / 116 (44.0%)** | **0 / 51 (0.0%)** | **0 / 24 (0.0%)** | 3 / 12 (25.0%) | **15 / 500 (3.0%)** | **4 / 200 (2.0%)** |
| v1.2 `--oov` (402-world pool) | 54 / 117 (46.2%) | 2 / 56 (3.6%) | 1 / 30 (3.3%) | 0 / 12 (0.0%) | 25 / 500 (5.0%) | 0 / 241 (abstained) |
| LightGBM | 70 / 117 (59.8%) | 3 / 73 (4.1%) | 7 / 30 (23.3%) | 3 / 12 (25.0%) | 383 / 500 (76.6%) | 241 / 241 (100%) |
| Event study | 8 / 117 (6.8%) | 124 / 132 | 30 / 30 (100%) | 12 / 12 (100%) | 500 / 500 (100%) | 241 / 241 (100%) |

- **By mechanism type (v1.3.0):** volume algorithm `10/11`, moving-average reversion `5/6`, informed flow (VPIN) `8/11`, leverage feedback `7/11`, OI deleveraging `6/11`, square-root meta-order `5/11`, queue depletion `4/11`, momentum ignition `3/11`, stop cascade `3/11`, Hawkes jumps `0/11`, iceberg level `0/11`.
- **Honest caveats:** (1) lower recall than LightGBM on pure flow-persistence rules; (2) on the 12 unplanted real-crypto perpetual slices, the volatility head had `0/12` false claims, while the return/flow heads triggered on `3/12` slices (which may reflect genuine unplanted crypto microstructure). The family stays opt-in (`scan(..., oov=True)` / `mte scan --oov`).

---

## 10. Known real-market effects: scheduled releases & clocks (card 11)

20 real 5-minute market streams (EURUSD, GBPUSD, EURGBP, XAUUSD, SPY, and 15 crypto perpetuals).

- **Scheduled releases — zero external calendar:** with `dated_vol=True` enabled by default, v1.3.0 automatically discovers the **US Employment Report** (`FIRST_FRIDAY`, `08:15–08:25 NY`, 6 bars `VOL`) on **4 of 5** macro streams (EURUSD, GBPUSD, XAUUSD, SPY; `G = 25.6–187.4` bits, `p = 0.0005`), up from **0 of 5** in v1.2 and matching the calendar-equipped Event Study (`4 of 5`).
- **Scheduled releases — with `caldays` calendar (exact Bonferroni `alpha/5`):**
  - **Employment (08:30 ET):** **4 of 5** real streams, **0 of 5** shifted-date placebos (`+5` business days).
  - **FOMC (14:00 ET):** **4 of 5** real streams (`13:45–13:50 NY`, 12 bars `VOL`), **0 of 5** shifted-date placebos.
  - **Retail Sales (08:30 ET):** **0 of 5** real streams, **0 of 5** placebos (**honest caveat:** `DATED` currently outputs a single strongest rule per scan, and First-Friday employment reports outscore Retail Sales on US-exposed markets).
  - **Total placebo false claims:** **0 of 15 (`0.0%`)**.
- **Classic clock-time volatility (realized vs predicted in causal baseline):**
  - London 16:00 fix (4 FX/gold): realized `1.37–1.43×` vs predicted `1.36–1.44×` (**ratio `0.991–1.007`**, within `±0.9%` of 1.00).
  - London 07:00 open (4 FX/gold): realized `0.98–1.22×` vs predicted `0.97–1.20×` (**ratio `0.999–1.023`**).
  - Crypto quarter-hours (15 perps): realized `1.10–1.13×` vs predicted `1.04–1.07×` (**ratio `1.039–1.067`**).

---

## 11. Hidden forced seller in cross-sectional panels (card 12)

1,200 synthetic panels of 300 names (120 history days + 20 block days, 6 hourly bars/day) mixing pure noise, factor volatility rotation, hidden forced sellers (amplitudes `0.1`, `0.2`, `0.3`, plus misspecified power-law impact `0.2`), single-hour news shocks, and permanent informed repricing without rebound (`REPRICE`). Calibrated to 1% offline/online null false alarms on even-index null panels, evaluated on odd-index null panels and planted classes.

| Method | Null FA (test) | Power (`0.2`) | Power (`0.3`) | Misspec (`0.2`) | Shock FA | Repricing FA | Online `0.3` (delay) |
|--------|---------------:|--------------:|--------------:|----------------:|---------:|-------------:|---------------------:|
| **v1.3.0 `scan_panel(reversion_filter=True)` (default `T=0.83`)** | **2.3%** | 0.38 | 0.74 | 0.41 | **0.01** | **0.08** | **0.81 (18h)** |
| **v1.3.0 Pareto curve at matched 19% repricing FA** (`T=0.25`) | **2.0%** | **0.42** | **0.84** | **0.51** | **0.00** | 0.19 | — |
| v1.3.0 `scan_panel(reversion_filter=False)` (unwind only) | 2.7% | 0.61 | 0.93 | 0.81 | 0.02 | 0.99 | 0.93 (6h) |
| v1.2 system (unshipped prototype) | 3.3% | 0.40 | 0.80 | 0.41 | 0.01 | 0.19 | 0.81 (24h) |
| v1.2 engine detector | 1.3% | 0.25 | 0.71 | 0.31 | 0.01 | 0.27 | 0.71 (12h) |
| Chi-square / LSTM | 2.7% | — | 0.93 | — | 0.03–0.04 | 1.00 | — |
| Kalman | 2.7% | 0.35 | 0.80 | 0.67 | 0.01 | 0.88 | 0.80 (12h) |
| Khandani-Lo | 1.0% | 0.07 | 0.60 | 0.52 | 0.01 | 0.77 | 0.60 (12h) |
| CUSUM | 0.3% | 0.01 | 0.23 | 0.20 | 0.24 | 0.42 | 0.23 (18h) |

At default specificity, v1.3.0 cuts ordinary-repricing false calls by **2.4×** (`19% -> 8%`), reduces null FA (`3.3% -> 2.3%`), cuts online detection delay by 25% (`24h -> 18h`), runs in `87 ms/panel`, and Pareto-dominates v1.2 along the full specificity curve.

---

## 12. Structural break dating (card 13)

Three independent fresh-seed sets of two-year synthetic worlds (24 break worlds + 12 non-break controls each; 72 break worlds and 36 controls total) where a mechanism turns on (`start`) or turns off (`stop`) mid-sample. A hit requires dating the switch within `±10` calendar days.

| Evaluation set | Break hits (`<= 10d`) | Starts (`<= 10d`) | Stops (`<= 10d`) | Control false breaks |
|----------------|----------------------:|------------------:|-----------------:|---------------------:|
| Fresh set 1 | **15 / 24 (62.5%)** | 9 / 12 | 6 / 12 | 2 / 12 |
| Fresh set 2 | **12 / 24 (50.0%)** | 8 / 12 | 4 / 12 | 1 / 12 |
| Fresh set 3 | **10 / 24 (41.7%)** | 7 / 12 | 3 / 12 | 2 / 12 |
| **Pooled v1.3.0** | **37 / 72 (51.4%)** | **24 / 36 (66.7%)** | **13 / 36 (36.1%)** | **5 / 36 (13.9%)** |
| v1.2 / PELT / BOCPD | 0 / 23 (0.0%) | 0 / 11 | 0 / 12 | 0–2 / 12 |

---

## 13. Cross-market recurrence & half-split stability (card 13)

Default `v1.3.0` scan across the 20 real market streams:

- **19 accepted programs** (`CLOCK-LOC` 10, `DATED` 4, `STATE-X` 4, `CLOCK-RET` 1; vs 11 in v1.2).
- **7 distinct explanations, 4 recurring across 3–4 independent markets** (vs 1 recurring across 2 markets in v1.2):
  1. NY 16:45–16:55 rollover return drop (`CLOCK-LOC`, `PRICE-`): **4 markets** (EURGBP, EURUSD, GBPUSD, XAUUSD).
  2. US Employment Report first-Friday volatility spike (`DATED`, `FIRST_FRIDAY`, `08:15–08:25 NY`, `VOL`): **4 markets** (EURUSD, GBPUSD, XAUUSD, SPY).
  3. NY 18:00 post-rollover bounce (`CLOCK-LOC`, `PRICE+`): **3 markets** (EURGBP, EURUSD, GBPUSD).
  4. Post-extreme-return flow reversal (`STATE-X`, `ZR1`, `FLOW-`): **3 crypto perpetuals** (1INCH, BNB, ENJ).
- **Two-half confirmation stability:** **21 of 21 (`100%`)** kept candidates remain positive in both halves of the unseen confirmation third (multi-program Kendall tau: `+0.80, +0.33, +0.67, -1.00`).
