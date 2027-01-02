# Benchmarks (v1.4 and v1.5)

Every number below was measured with **Market Theory Engine 1.4**, or with a part of 1.3 that 1.4 did not change; those parts are marked "same as v1.3". Results of 1.5.0 are named: sections 7, 12 and 14. Version 1.5.1 does not change the forecasts or the search on files without a split; it was not measured again on these benchmarks, and the split numbers in section 14d belong to 1.5.0. On round-the-clock files without a split the forecasts and the search of 1.5.0 give the same numbers as 1.4.4; on markets with opening hours the exact search of 1.5.0 finds more (section 14e). Forecasts use the past only. For the closed exam, the noise worlds and the other made-up worlds, the rules were fixed before the data was scored. **The real markets are different:** the 15 markets of sections 1 and 3 and the 40 US stocks were known while v1.3 and v1.4 were built. They show how the models compare on the same bars, and they are not a test on closed years. Results on practice data are marked as practice. Losses are listed with the same space as wins.

The 15 chart cards in [`figures/`](figures) show the same results; card 15 lists all 15 comparisons.

## Definitions

- **D**: mean log-score gain over the unconditional Student-t baseline `B0`, in bits per bar (higher is better).
- **E**: mean log-score gain on extreme event bars (scheduled releases or high-impact windows).
- **F**: QLIKE loss of the variance forecast (lower is better).
- **Scored bars**: bars right after a gap (for example the first bar after a night or a weekend) are left out for every method, because the engine gives no forecast there. On currencies this is about 29% of all 5-minute bars, nearly all of them from the closed market with no price change.
- **Limit of E**: part of the event bars are chosen because the move was large. This rewards a forecast that is too wide, so E is not a fully fair score. We keep it because it was published before.
- **CRPS**: continuous ranked probability score of the 30-minute post-release return distribution, in basis points (lower is better).
- **Paired intervals**: 95% day-block bootstrap confidence interval of the difference against the named rival.

---

## Correction of the 1.3.0 benchmarks

The GARCH-t and HAR rivals in the 1.3.0 benchmarks were set up too weakly. Three faults were repaired on 23 December 2026 and everything was scored again. The engine forecasts and the scoring code did not change.

1. **GARCH-t lost its state.** At the start of each month it fell back to its long-run volatility in place of the last filtered value.
2. **Closed-market bars.** FX, gold, NQ, SPY and US stock files contain filled bars with no price change while the market is closed. GARCH-t, GARCH + events and HAR learned from these bars, but the scores leave them out. They now see only bars where the market was open.
3. **HAR day length.** HAR counted 288 bars as one day at every bar size, which is right only for 5-minute bars. It now uses the true number. The first version is stronger in some places, so both HAR versions stay in the test and the engine must beat both.

| Result of v1.3 | First published | Corrected |
|--------|----------------:|----------:|
| 5-minute density D | 72 of 72 | 72 of 72 |
| 5-minute volatility F | 69 of 72 | 64 of 72 |
| 5-minute event bars E | 26 of 72 | 24 of 72 |
| 60-minute D | 70 of 72 | 67 of 72 |
| 240-minute D | 62 of 67, proven on 15 of 15 markets | 56 of 67, proven on 7 of 15 markets |
| Daily D | 40 of 65 | 11 of 65 |
| Daily F | 27 of 65 | 11 of 65 |
| US hourly mean lead over GARCH-t | +1.39 | +0.13 |
| US hourly event bars E, engine | 70 of 395 | 156 of 395 |
| Scheduled releases, GARCH + events CRPS | 12.02 bp | 11.61 bp |
| Synthetic worlds, lead over GARCH-t | +0.0157 | +0.0081 |

---

## 1. Real 5-minute return & volatility forecasts (cards 02 & 06)

15 real markets: FX (EURUSD, GBPUSD, EURGBP, 2015–2021), gold (XAUUSD, 2010–2017), Nasdaq futures (NQ, 2013–2017), SPY (2019–2022), BTC spot and eight crypto perpetuals (2020–2023). 72 market-years against GARCH-t, HAR, and LightGBM quantile regression on identical bars and warm-up.

- **Return density (D):** best in **72 of 72** market-years (rivals: 0 of 72). 95% paired bootstrap lead above zero on **all 15 markets** (`+0.019` to `+0.041` bits/bar strictly causal).
- **Volatility (F, QLIKE):** best in **68 of 72** market-years (GARCH-t 1, HAR 3, LightGBM 0; v1.3: 64), and best full-span QLIKE on **15 of 15 markets**.
- **Event bars (E):** best in **27 of 72** market-years (v1.3: 24); LightGBM has **44 of 72** (GARCH-t 1). This is a **loss**.

| Market | Engine D | Best rival D | Causal lead (95% CI) | Engine F (QLIKE) | LightGBM F |
|--------|---------:|-------------:|---------------------:|-----------------:|-----------:|
| GBPUSD | 0.4944 | 0.4687 (LGBM) | +0.0257 [+0.0242, +0.0275] | 0.4278 | 0.7174 |
| SPY | 0.4001 | 0.3602 (GARCH-t) | +0.0400 [+0.0375, +0.0425] | 0.2604 | 0.5982 |
| EURGBP | 0.3879 | 0.3603 (LGBM) | +0.0276 [+0.0263, +0.0291] | 0.3709 | 0.6308 |
| DOGE | 0.3811 | 0.3536 (GARCH-t) | +0.0275 [+0.0259, +0.0291] | 0.5322 | 0.5999 |
| NQ | 0.3586 | 0.3175 (LGBM) | +0.0411 [+0.0388, +0.0436] | 0.5663 | 0.9431 |
| EURUSD | 0.3228 | 0.2936 (LGBM) | +0.0292 [+0.0279, +0.0306] | 0.3028 | 0.5219 |
| TRX | 0.3213 | 0.2994 (LGBM) | +0.0219 [+0.0203, +0.0235] | 0.3520 | 0.3906 |
| BNB | 0.3117 | 0.2830 (LGBM) | +0.0287 [+0.0265, +0.0311] | 0.3396 | 0.3827 |
| AVAX | 0.3064 | 0.2795 (LGBM) | +0.0269 [+0.0245, +0.0295] | 0.3227 | 0.3647 |
| XRP | 0.2977 | 0.2753 (LGBM) | +0.0224 [+0.0209, +0.0239] | 0.3686 | 0.4078 |
| BTC | 0.2775 | 0.2462 (GARCH-t) | +0.0313 [+0.0296, +0.0331] | 0.3595 | 0.4398 |
| SOL | 0.2602 | 0.2351 (GARCH-t) | +0.0250 [+0.0233, +0.0268] | 0.3281 | 0.3863 |
| ADA | 0.2517 | 0.2270 (LGBM) | +0.0247 [+0.0232, +0.0264] | 0.3307 | 0.3701 |
| LINK | 0.2446 | 0.2256 (LGBM) | +0.0191 [+0.0176, +0.0205] | 0.2842 | 0.3206 |
| XAUUSD | 0.2137 | 0.1948 (LGBM) | +0.0190 [+0.0179, +0.0202] | 0.2948 | 0.4892 |

**Data.** Currencies and gold: bid prices from public archives. Nasdaq futures and SPY: a paid vendor. Crypto: the public Binance archive. The BTC series is the spot market; versions before 1.4 called it a perpetual by mistake. The files cannot be shared here.

**Limits for large losses (value at risk) are not reliable.** We count how often a loss is larger than the 1% limit of the forecast. The average rate is close to right, but large losses come in groups, so the strict test (right rate and no groups) fails on most markets. The rivals have the same problem.

| Bars | Average rate at the 1% limit | Markets that pass, engine | GARCH-t | LightGBM |
|---|---:|---:|---:|---:|
| 5 minutes | 0.95% | 0 of 15 | 1 | 0 |
| 15 minutes | 1.04% | 0 of 15 | 1 | 0 |
| 60 minutes | 1.07% | 3 of 15 | 4 | 2 |
| 240 minutes | 1.11% | 10 of 15 | 8 | 7 |

---

## 2. Hourly US stocks against deep and classical rivals (card 03)

40 large-cap US stocks, hourly bars 2005–2015 (435 stock-years). Rivals: canonical LSTM (max 100 epochs, early stopping), TCN (Bai et al. reference architecture), zero-shot TimesFM 2.5 (10 stocks, 1 year), plus classical GARCH-t, HAR, LightGBM, and XGBoost (39 stocks, 427 stock-years). New in 1.4.1: Kronos-base, a model pretrained on market data (102M parameters), on 400 hours of each stock (2006 to 2015).

**Limits of this test.** All 40 stocks are large companies that still traded in 2021, so failed companies are missing. The classical rivals ran on 39 stocks, because two of them stopped with an error on one very short month of COST. TimesFM gives quantiles; we turned them into a Student-t distribution ourselves.

**Hourly bars have a new model in v1.4** (see section 3). The lead is proven on every stock tested against every rival, except Kronos after extra training on these stocks (35 of 40).

- **vs LSTM:** proven ahead on **40 of 40** stocks, +0.25 bits per bar; best D in **434 of 435** stock-years, best E in 366 of 402, best F in 376 of 435 (39 of 40 full stocks; v1.3: 40).
- **vs TCN:** proven ahead on **40 of 40** stocks, +0.25; best D in **435 of 435**, best E in 363 of 402, best F in 376 of 435 (39 of 40 full stocks; v1.3: 40).
- **vs TimesFM 2.5 (zero-shot):** proven ahead on **10 of 10**, +0.24; best E 10 of 10, best F 9 of 10.
- **vs Kronos-base:** proven ahead on **40 of 40**, +0.27 bits per bar with the best settings that we found for it on 2005 (80 past bars, no volume, full sampling, Student-t density, wider by 1.37). With its default sampling the lead is +0.63. After more training on these 40 stocks with data up to 2005 (300 steps, recipe of its authors) the lead is +0.15, proven on 35 of 40. **For the volatility of the next 7 hours it is as good as the engine:** mean QLIKE 0.744 against 0.714 for the engine, median 0.350 against 0.349; the engine is proven better on 4 stocks and worse on 3. After the extra training Kronos is better on most stocks there: median 0.292 (mean 0.744), proven better on 10 stocks and worse on 2. (Up to 1.4.1 these numbers were one hour off; the conclusion is the same.) Its training data probably includes these years, which helps it; the engine was developed with these stocks in view, which helps the engine.
- **vs classical rivals (39 stocks):** best D in **424 of 427** stock-years (v1.3: 386); proven ahead on **39 of 39** stocks against each of GARCH-t (+0.16), HAR (+0.20), LightGBM (+0.09) and XGBoost (+0.16). Best F in 284 of 427 (v1.3: 235).
- **Losses:** on event bars `E` the engine is best in 203 of 395 stock-years (GARCH-t 70, XGBoost 81). GARCH-t has the better volatility forecast on 7 of 39 full stocks. The mean QLIKE is 3.54, in v1.3 it was 1.85: one false price of JNJ in March 2010 decides this mean. On this mean the LSTM (3.32) and the TCN (3.15) are also better than v1.4 (3.48 on the same 40 stocks); v1.3 had 1.84. In 71 of 80 pairs of stock and horizon the new model has the lower loss.
- **Not one lucky period, but uneven against LightGBM.** We drew whole weeks again for all 39 stocks together (1,014,479 bars, 544 weeks). HAR was not part of this check.

  | Rival | Lead, bits per bar | 95% range, 1-week blocks | 95% range, 13-week blocks | Weeks ahead | Part of the lead from the best tenth of weeks |
  |---|---:|---|---|---:|---:|
  | GARCH-t | +0.161 | +0.158 to +0.164 | +0.156 to +0.166 | 544 of 544 | 15% |
  | LightGBM | +0.090 | +0.080 to +0.101 | +0.063 to +0.125 | 537 of 544 | **44%** |
  | XGBoost | +0.157 | +0.146 to +0.169 | +0.130 to +0.193 | 543 of 544 | 29% |

  | Lead by year | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | GARCH-t | .131 | .136 | .143 | .168 | .187 | .166 | .172 | .175 | .170 | .172 | .169 |
  | LightGBM | .081 | .060 | .121 | **.307** | .154 | .050 | .044 | .041 | .043 | .047 | .046 |
  | XGBoost | .090 | .078 | .127 | .344 | .201 | .123 | .121 | .146 | .166 | .182 | .141 |

  The lead over LightGBM is largest in the crisis of 2008. In quiet years (2010 to 2015) it is 0.04 to 0.05, half of the average. 2005 starts in August.
- **Hours of the day.** One third of the bars lie outside 9 to 16 h New York time. Inside these hours the lead is +0.111 over GARCH-t, +0.091 over LightGBM and +0.114 over XGBoost; outside it is +0.265, +0.091 and +0.243. The engine is ahead on 39 of 39 stocks in both parts. GARCH-t does not know the time of day, and that explains a part of its loss.

---

## 3. Other bar sizes (card 04)

The same 15 real markets resampled to 15-minute, 60-minute, 240-minute, and daily bars, evaluated strictly causally against GARCH-t, HAR, and LightGBM. Pre-specified parity rule: best D in `>= 80%` of market-years AND 95% paired lead CI > 0 on `>= 80%` of markets.

| Bar size | Market-years | Best D | Markets CI > 0 vs best rival | Best F (QLIKE) | Verdict |
|----------|-------------:|-------:|-----------------------------:|---------------:|---------|
| 5 minutes, v1.4 | 72 | **72 (100%)** | **15 of 15** | **68 of 72** | **win** |
| 5 minutes, v1.3 | 72 | 72 (100%) | 15 of 15 | 64 of 72 | passes |
| 15 minutes, v1.4 | 72 | **72 (100%)** | **15 of 15** | **67 of 72** | **win** |
| 15 minutes, v1.3 | 72 | 72 (100%) | 15 of 15 | 65 of 72 | passes |
| 60 minutes, v1.4 | 72 | **72 (100%)** | **15 of 15** | **71 of 72** | **win** |
| 60 minutes, v1.3 | 72 | 67 (93%) | 14 of 15 | 61 of 72 | passes |
| 240 minutes, v1.4 | 67 | **65 (97%)** | **15 of 15** | **61 of 67** | **win** |
| 240 minutes, v1.3 | 67 | 56 (84%) | 7 of 15 | 51 of 67 | misses the rule |
| 1 hour US stocks, v1.4 | 427 | **424 (99%)** | **39 of 39** | **284 of 427** | **win** |
| 1 day, v1.4 | 57 | **33 (58%)** | 7 of 14 | 26 of 57 | **misses the rule** |
| 1 day, v1.3 on the same years | 57 | 10 (18%) | 2 of 14 | 11 of 57 | **loses** |

**Rivals with fresh forecasts.** LightGBM and the second HAR version give no own forecast for several bars. Here they use their newest one-bar forecast; in an earlier version of this table it was one bar old. This makes both rivals stronger in volatility, for v1.3 and for v1.4. With the older scoring v1.4 has the best volatility in 70 of 72 market-years at 15 minutes and in 62 of 67 at 240 minutes.

**Bars of 60 to 240 minutes have a new model in v1.4.** v1.3 chose one of up to 24 models from the first year. v1.4 uses one model, fitted again each month on earlier bars: short and long memory of the size of moves (1 bar to 22 days and the whole past), more weight after falls, the size of the move at the same time on recent days, and the traded volume against its usual level at that time. The model was chosen on the earlier half of 7 of the 15 markets. Then it was checked once on the rest and on 45 other series (currencies, US shares, other coins): on average better than v1.3 at both bar sizes, and not worse with proof on any series. These years were known to the project, so this is not yet a test on closed years. On 11 other coins with bars of 240 minutes the lead over GARCH-t is proven on only 6, and LightGBM is higher on 5. About 70 forms of the model and of the mixing rule were tried before the choice was fixed.

**Bars of 5 and 15 minutes have a second model in v1.4.** It is the same kind of model as for 60 minutes. It gives the forecast of the next bar and of up to one hour. The engine averages the old and the new model. The one with the better score on earlier days gets the larger share, between 25% and 75%. Forecasts for one day ahead are the same as in v1.3.

From 60 to 240 minutes the new model is averaged with the model of v1.3 in the same way. Over all years the result is better than v1.3 on 15 of 15 markets at every bar size. In the first year it was worse on 1 of 15 markets at 60 minutes and on 2 of 15 at 240 minutes.

**Daily bars have a new model in v1.4.** v1.3 chose one of seven models from the first year of a market. v1.4 uses one model with short and long memory (averages over 1 to 250 days and the whole past, more weight after falls). On 14 markets and 57 market-years it is best in 33 (GARCH-t 11, HAR 7, LightGBM 6). Its lead over every rival is proven on 7 of 14 markets, and no rival is ahead with proof on any market. The test uses the design years only: SPY and the later years of the other markets stay closed for a final test. On all 65 market-years v1.3 was best in 11.

### Daily forecasts on 139 markets (card 14)

- Against v1.3: 124 markets that were not used to build the model, 106,639 days: `+0.029` bits per day (95% interval `0.026` to `0.032`), better on **118 of 124**.
- Against rivals: 139 markets, 418,658 days. LightGBM learns from all markets at the same time; the engine and the other rivals learn from one market.

| Market type | Markets | Days | EWMA-t | GARCH-t | GJR-t | LightGBM |
|---|---:|---:|---:|---:|---:|---:|
| All | 139 | 418,658 | **+17.7** | **+10.0** | **+6.0** | +1.8 |
| Crypto | 9 | 7,339 | **+65.2** | **+23.2** | **+26.4** | **+7.4** |
| Currency pairs | 23 | 18,124 | **+35.8** | +22.5 | **+20.9** | -1.0 |
| FX, gold, NQ of card 2 | 5 | 6,203 | **+25.3** | **+11.9** | **+9.6** | **+7.6** |
| US stocks | 24 | 58,524 | **+22.9** | **+16.0** | **+9.2** | **+9.5** |
| Index futures | 12 | 54,532 | **+27.2** | **+18.1** | **+7.1** | +0.8 |
| Currency futures | 12 | 64,195 | **+8.4** | **+4.7** | **+4.8** | **+4.2** |
| US funds | 30 | 79,408 | **+23.2** | **+12.5** | **+3.5** | -0.0 |
| Government bond futures | 12 | 51,636 | **+9.9** | +1.5 | **+2.8** | -5.0 (loss) |
| Commodity futures | 12 | 78,697 | **+5.1** | **+3.3** | **+2.8** | +0.9 |

Lead of the engine in thousandths of a bit per day. Bold: proven (95% interval above zero, months drawn again). "Loss": the rival is ahead with proof. Best model in single market-years (1,666): LightGBM 606, engine 497, GJR-t 277, EWMA-t 143, GARCH-t 143. These are design years: other markets, but not yet unseen years.


---

## 4. Scheduled releases: 30-minute return path (card 05)

30-minute return distribution after US employment reports, retail sales, and FOMC decisions, issued before the release (597 training events pre-2020, 284 test events 2020+; EURGBP, EURUSD, GBPUSD, SPY). The forecast is the same as in v1.3.

| Method | CRPS (bp, lower is better) | 90% interval coverage (target 90%) |
|--------|---------------------------:|-----------------------------------:|
| **Engine (adaptive conformal)** | **11.69** | **88.4%** |
| GARCH + events | 11.61 | 77.8% |
| GARCH + events, with the interval recipe of this test | 11.73 | **89.8%** |
| LightGBM quantile | 13.01 | 84.2% |
| Event climatology | 13.16 | 94.0% |

**Correction in 1.4.2.** (1) Up to 1.4.1 this table said 11.55 and 80.3% for GARCH + events. Our repaired rival had impossible negative variances for EURUSD and GBPUSD. (2) The good interval comes from a recipe in the test script: a factor from past events, past quantiles, and a width that adapts. `forecast()` does not have this recipe, and GARCH with the same recipe is as good (`-0.03 bp [-0.12, +0.08]`). So this card shows no lead of the engine.

The engine is level with GARCH + events on CRPS (`+0.10 bp [-0.22, +0.47]`). It is ahead of the other rivals (`-1.31 bp [-2.00, -0.62]` vs LightGBM, `-1.46 bp [-2.35, -0.66]` vs climatology).

---

## 5. Fresh synthetic forecasting worlds (card 06)

128 fresh synthetic worlds across four data-generating regimes (standard GARCH/seasonal, jump-diffusion, and two high-kurtosis heavy-tail regimes). It ranks **#1 in all 4 of 4 regimes**:

| Regime | Worlds | Engine D | LightGBM D | GARCH-t D |
|--------|-------:|---------:|-----------:|----------:|
| Standard | 48 | **0.1057** | 0.0991 | 0.0985 |
| Jump-diffusion | 32 | **0.1809** | 0.1645 | 0.1678 |
| Heavy tail A | 24 | **0.1033** | 0.0957 | 0.0947 |
| Heavy tail B | 24 | **0.0921** | 0.0732 | 0.0847 |

Pooled lead across all 128 worlds (95% CI): `+0.0115 [+0.0098, +0.0133]` vs LightGBM, `+0.0089 [+0.0080, +0.0097]` vs GARCH-t (ahead in 128 of 128 worlds; v1.3: 128).

---

## 6. False claims on 1,000 realistic-background noise worlds (card 07)

1,000 fresh synthetic worlds with **no planted mechanism**, but a realistic background: volatility clustering, an intraday volatility profile, and in ~40% of worlds a smooth intraday order-flow pattern. Each world has 180 days of 5-minute bars (51,840 bars). Longer noise worlds were tested less: 40 empty worlds of two years in the closed exam, with no false claim.

| Mode | Worlds | False | Share |
|---|---:|---:|---:|
| Default search | 1,000 new | **0** | 0.00% (0 to 0.37%) |
| With all new questions (`--exact`) | the same 1,000 | **0** | 0.00% (0 to 0.37%) |
| Opt-in `--oov` (same as v1.3) | 500 | 15 | 3.0% |
| LightGBM | 500 | 383 | 77% |
| Event Study, LASSO | 500 | 500 | 100% |

**This is the final v1.4 package on worlds that no version had seen.** The marks were written down before the run: at most 7 false worlds by default and at most 10 with `--exact`. Zero in 1,000 does not mean that a false claim is impossible: the true share can be up to 0.37% (95%).

**The run before it had 6 false worlds by default and 7 with `--exact`.** Three of the six had the same cause: the cycle search also tried cycles that meet only a few times of day (64 bars of 5 minutes meet 9 times of day), so the normal daily habit of volatility looked like a cycle. Cycles that meet 12 times of day or fewer are no longer searched (21 of 213 cycle lengths). The other three were chance, and chance can bring such worlds back. Two older tests had 3 of 1,000 each (v1.3 default, and the new questions).

**A test that failed on the way.** The first version of the new questions made 8 false claims in 1,000 worlds. Causes: the normal daily habit of order flow, and special dates at market openings. Both were repaired, and the count in the table is from worlds that no earlier version had seen.

**Bars of one hour or more**, where the new questions are always on: 1 false claim in 1,329 empty hourly worlds and 0 in 3,000 empty daily worlds.

**Known limit: wide quotes.** When the closing price jumps between bid and ask, the return of one bar is partly undone by the next bar. This is real in the price table, but nobody can trade it. On random hourly prices with a spread of 30 bp the scan reports rules in 9 of 10 worlds. All 12 rules carry a warning ("entered one bar later, ...% of the profit is left"). With a spread of 10 bp or none there is no rule in 20 worlds. Use mid prices or longer bars when the spread is wide.

**After costs: the answer TRADEABLE for rules without profit.** Up to version 1.4.3, the 95% range of `tradeable()` drew single trades (clock rules) or single days (all other rules) again. It was a little too narrow for short test windows, and too narrow when the profit of one day follows the day before. Now the profit of each trade is split over the trading days on which it is open, and random blocks of days are drawn again (stationary bootstrap, Politis and Romano 1994). The mean block grows slowly with the number of days: about 1 day for 10 days, 2 for 60 and 3 for 250. Below: 3,000 made-up worlds for each line, drawn with random numbers that were not used to choose the method; about 2.5% wrong answers are expected. "Finds" is how often a real profit of 2.8 simple standard errors gets the answer TRADEABLE. "Old range" here draws single days.

| Trades | Wrong, old range | Wrong, new range | Finds, old | Finds, new |
|---|---:|---:|---:|---:|
| 1 a day, 10 days | 4.6% | 2.4% | 76% | 63% |
| 1 a day, 20 days | 3.8% | 2.9% | 76% | 70% |
| 1 a day, 30 days | 3.6% | 2.7% | 77% | 72% |
| 1 a day, 60 days | 3.2% | 2.8% | 80% | 78% |
| 1 a day, 250 days | 3.0% | 3.1% | 80% | 79% |
| 1 a week, 26 weeks | 3.7% | 2.9% | 77% | 73% |
| 1 a week, 52 weeks | 3.2% | 2.9% | 78% | 77% |
| every 65 minutes, open 2 hours, 30 days | 2.9% | 2.1% | 56% | 49% |
| every 65 minutes, open 2 hours, 120 days | 3.5% | 3.1% | 54% | 52% |
| 6 a day that overlap, 120 days | 3.7% | 2.4% | 44% | 37% |
| open 5 days, one at a time, 500 days | 2.9% | 2.6% | 79% | 79% |
| open 2 days, may overlap, 60 days | 7.0% | 2.9% | 75% | 60% |
| open 5 days, may overlap, 60 days | 15.0% | 2.6% | 66% | 33% |
| 1 a day, busy and quiet times, 250 days | 3.4% | 3.3% | 80% | 80% |
| 1 a day, each day linked to the last by 0.1, 250 days | 3.3% | 2.7% | 78% | 73% |
| 1 a day, linked by 0.3, 250 days | 6.9% | 3.7% | 72% | 59% |

All lines are for one market. Highest wrong share with the new range: 3.7% here, and 3.7% in all 26 cases that we ran (the other 10 have many markets, which this version does not take). The largest change is for trades of 5 days that may overlap: 15.0% wrong answers become 2.6%, and the finds fall from 66% to 33%. The two lines "may overlap" are a stress test: the search waits until a trade of several days is closed before it opens the next one. With days linked by 0.3, 6.9% wrong answers become 3.7%, and the finds fall from 72% to 59%. The shares move by about 0.3 to 0.4 points with other random numbers, and sometimes more: in earlier runs the first line gave 5.4% to 6.1% with the old range and 3.1% with the new one. We compared 13 methods before this choice. The chosen one missed one of four limits that we had written down before the last test: it finds 12 points less than the block rule that we had built first when days are linked by 0.3, and we had allowed 8. The search for patterns itself is not changed.

---

## 7. Hidden patterns in one market (card 08)

**Closed exam.** 160 new two-year worlds of 5-minute bars: 120 with one hidden pattern and 40 empty ones. The rules were written down before any version saw the worlds, and each version ran once. v1.4 used all new questions (`--exact`).

| Kind | v1.4 | v1.3 |
|---|---:|---:|
| Repeating | 30 / 30 | 23 / 30 |
| Clock | 18 / 30 | 13 / 30 |
| Market state | 16 / 30 | 13 / 30 |
| Calendar | 9 / 30 | 6 / 30 |
| **All** | **73 / 120** | 55 / 120 |
| Claims that match nothing | 44 of 262 | 24 of 136 |
| Empty worlds with a claim | 0 of 40 | 0 of 40 |

The numbers are from 1.4.0. The search of 1.4.2 ran on the same 160 worlds again and makes the same claims in every one of them. That is a check that nothing got worse, not a second proof, because the worlds are known now.

**Version 1.5.0 on the same worlds** (they are known now, so this is no second proof): the search makes the same 262 claims, finds the same 73 patterns and claims nothing in the 40 empty worlds. New is the report: rules that are only an echo of a stronger rule are listed under it.

| Report of 1.5.0 | All claims | After folding echoes |
|---|---:|---:|
| Lines | 262 | **158** |
| Lines that match no planted pattern | 44 | **27** |
| Patterns found | 73 | 72 (one is listed only as an echo) |

The limit was written down before the end of the run: at most 2 patterns lost.

Difference: +18 patterns (95% interval 11 to 26); 18 found only by v1.4 and 0 only by v1.3. The rule for a pass was: more finds with proof, no kind worse, and at most 3 false worlds in a noise test of 1,000 worlds (the test of that day had 3). **v1.4 passed.** A later noise test had 6, a cause was found and repaired, and the final one has 0 (section 6). The kinds of patterns are known to the engine; section 9 has kinds that it does not know. Limits: every hidden pattern was strong enough to be visible to somebody who knows the exact rule, and the worlds come from our own world maker. Real patterns can be weaker. The exam was run before the repair of the round price levels; on its 30 state patterns and 40 empty worlds the repaired engine gives the same rules.

**Practice worlds.** 72 two-year synthetic worlds: 66 planted patterns and 8 empty control worlds. Rivals: LASSO (BIC) and Event Study (BH `q = 1e-12`).

| Method | Found (of 66) | Claims that match nothing | Empty worlds with a claim |
|--------|-----------------------:|----------------------:|---------------------:|
| **Engine v1.4 with all new questions (`--exact`)** | **27 / 66** | 8 of 96 | 1 of 8 |
| Engine v1.4 default, same as v1.3 | 18 / 66 | **3 of 49** | **0 of 8** |
| LASSO (BIC) | 7 / 66 | 123 | 2 of 8 |
| Event study | 6 / 66 | 6 | 0 of 8 |

- **This is practice, not a proof:** these worlds were used to build the new questions. The closed exam above is the proof.
- **By kind (v1.4, v1.3):** cycles 6 of 6 (5), clock 13 of 24 (10), state 4 of 12 (2), calendar 4 of 16 (1), hidden seller 0 of 8 (0). The hidden seller has its own test on card 12.
- Nobody can see 19 of the 66 patterns from the public data of these worlds: they are smaller than the noise.

**State rules, default mode, same as v1.3 (two fresh sets, 72 planted + 24 controls).** An earlier set of 36 gave 0 finds because of a fault that was then repaired:
- Set 1: **7 of 36 (`19.4%`)**, `7/7` precision, `0/12` controls.
- Set 2: **3 of 36 (`8.3%`)**, `3/3` precision, `0/12` controls.
- Pooled: **10 of 72 (`13.9%`)** with **100% precision** and **0 of 24 (`0.0%`)** control false claims (strong flow reversals and liquidation cascades recovered cleanly; subtle medium/hard state triggers remain mostly missed).

---

## 8. Calibrated synthetic market generator (card 09)

`MTEGenV3` evaluated on 20 hourly equity tickers × 3 random seeds against five generative baselines: TimeGAN (OHLCV LSTM), RTS-GAN, GARCH-t Monte Carlo, GJR-skew-t, and EGARCH-t. Scored on the mean rank over 8 measures (lower is better: discriminator accuracy error, discriminator AUC error, predictive MAE, loss of a model trained on synthetic and tested on real data, excess kurtosis error, Hill tail-index error, ACF error, leverage error). Up to 1.4.1 this page said 6 measures; the numbers were always for 8.

| Generator | Composite rank (lower = better) | Discriminator error | Kurtosis error | Hill tail error | Leverage error | TSTR loss |
|-----------|--------------------------------:|--------------------:|---------------:|----------------:|---------------:|----------:|
| **MTEGenV3** | **2.42** | **0.0130** | **0.935** | **0.261** | **0.0066** | 0.0100 |
| GARCH-t MC | 2.83 | 0.0157 | 1.412 | 0.601 | 0.0133 | **0.0023** |
| GJR-skew-t | 2.99 | 0.0222 | 1.674 | 0.610 | 0.0137 | 0.0025 |
| EGARCH-t MC | 3.52 | 0.0264 | 2.338 | 0.671 | 0.0130 | 0.0151 |
| RTS-GAN | 4.33 | 0.0478 | 1.106 | 0.566 | 0.0138 | 0.2418 |
| TimeGAN | 4.91 | 0.0722 | 2.138 | 0.875 | 0.0114 | 0.1528 |

**Read this first.** (1) A plain block bootstrap, which copies pieces of the real history, is better than all of these: with it in the table it has rank 2.10 and MTEGenV3 3.13. We list it as a reference, because it makes no new prices. (2) The 20 stocks were used twice. The version before MTEGenV3 was tested on them first, and its lead over GARCH-t (+0.07, -0.44 to 0.54) and GJR was not proven. MTEGenV3 was made after that. So this is not a fresh test.

95% paired bootstrap intervals on composite rank are above zero against the five rivals, only just against GARCH-t (+0.41, 0.01 to 0.84) (wins: `20/20` vs TimeGAN, `20/20` vs RTS-GAN, `16/20` vs EGARCH, `15/20` vs GJR, `13/20` vs GARCH-t). **Honest caveat:** on the co-primary TSTR one-step GRU loss, `MTEGenV3` (`0.0100`) strongly beats TimeGAN (`0.1528`) and RTS-GAN (`0.2418`), but trails plain GARCH-t (`0.0023`) and GJR-GARCH (`0.0025`).

---

## 9. Patterns outside the vocabulary, opt-in `--oov` (card 10)

874 fresh worlds spanning 11 microstructure mechanisms outside the fixed grammar (116 identifiable planted worlds: 94 synthetic backgrounds + 22 real-crypto backgrounds), 42 controls (24 synthetic without any structure, 6 synthetic with a smooth dependence but no rule, 12 real-crypto), 500 realistic-background noise worlds, and 200 worlds from an unseen heavy-flow generator.

Same as v1.3: a 4-head LightGBM proposes, rules are distilled from it, and an in-sample shift test decides, without any outside reference data:

| Method | Recall (identifiable) | Wrong outputs | Synthetic controls | Real-crypto controls | Realistic noise (500) | Unseen generator (200–241) |
|--------|----------------------:|--------------:|-------------------:|---------------------:|----------------------:|---------------------------:|
| **Engine `--oov`** | **51 / 116 (44.0%)** | **0 / 51 (0.0%)** | 3 / 30 (10.0%) | 3 / 12 (25.0%) | **15 / 500 (3.0%)** | **4 / 200 (2.0%)** |
| LightGBM | 70 / 117 (59.8%) | 3 / 73 (4.1%) | 7 / 30 (23.3%) | 3 / 12 (25.0%) | 383 / 500 (76.6%) | 241 / 241 (100%) |
| Event study | 8 / 117 (6.8%) | 124 / 132 | 30 / 30 (100%) | 12 / 12 (100%) | 500 / 500 (100%) | 241 / 241 (100%) |

- **The test ran the `--oov` search alone.** `mte scan --oov` also asks the default questions, so its false claims can be a little more than 3.0%.
- **`--oov` failed its written check.** The rules were: at least 40% found (44%, met), at most 15% wrong (0%, met), and few false claims. The last one asked for at most 2 of the 12 real-crypto controls, and there were 3.
- **Synthetic controls:** 0 of 24 worlds without any structure and 3 of 6 worlds with a smooth dependence. LightGBM has 7 of all 30. Before version 1.4 this page showed only the 0 of 24.
- **The rivals ran on an earlier set of the same kinds** (117 patterns, 30 + 12 controls, 500 other noise worlds). The engine ran on a new set, so the numbers are not from the same worlds.
- **By mechanism type:** volume algorithm `10/11`, moving-average reversion `5/6`, informed flow (VPIN) `8/11`, leverage feedback `7/11`, OI deleveraging `6/11`, square-root meta-order `5/11`, queue depletion `4/11`, momentum ignition `3/11`, stop cascade `3/11`, Hawkes jumps `0/11`, iceberg level `0/11`.
- **Honest caveats:** (1) lower recall than LightGBM on pure flow-persistence rules; (2) on the 12 unplanted real-crypto perpetual slices, the volatility head had `0/12` false claims, while the return/flow heads triggered on `3/12` slices (which may reflect genuine unplanted crypto microstructure). The family stays opt-in (`scan(..., oov=True)` / `mte scan --oov`).

---

## 10. Known real-market effects: scheduled releases & clocks (card 11)

20 real 5-minute market streams (EURUSD, GBPUSD, EURGBP, XAUUSD, SPY, and 15 crypto perpetuals).

- **Scheduled releases, zero external calendar:** the engine finds the **US Employment Report** (`FIRST_FRIDAY`, `08:15–08:25 NY`, 6 bars `VOL`) on **4 of 5** macro streams (EURUSD, GBPUSD, XAUUSD, SPY; `G = 25.6–187.4` bits, `p = 0.0005`), matching the calendar-equipped Event Study (`4 of 5`).
- **Scheduled releases, with `caldays` calendar (exact Bonferroni `alpha/5`):**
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
| **`scan_panel(reversion_filter=True)`, 1.4.2, all defaults** | **0.0%** | 0.25 | 0.73 | 0.30 | **0.00** | **0.09** | **0.78 (18h)** |
| The same, 1.4.1 | 0.0% | 0.24 | 0.72 | 0.30 | 0.00 | 0.08 | n/a |
| 1.4.1, threshold set on empty panels | 1.3% | 0.32 | 0.74 | 0.36 | **0.00** | **0.08** | **0.79 (18h)** |
| The same in 1.3 and 1.4.0, as published | 2.3% | 0.38 | 0.74 | 0.41 | 0.01 | 0.08 | 0.81 (18h) |
| The score of 1.3 and 1.4.0 at matched 19% repricing FA (`T=0.25`) | **2.0%** | **0.42** | **0.84** | **0.51** | **0.00** | 0.19 | n/a |
| `scan_panel(reversion_filter=False)` (unwind only) | 2.7% | 0.61 | 0.93 | 0.81 | 0.02 | 0.99 | 0.93 (6h) |
| Chi-square | 2.7% | **0.56** | **0.93** | **0.83** | 0.03 | 1.00 | **0.93 (6h)** |
| LSTM | 4.0% | **0.56** | **0.93** | **0.81** | 0.04 | 1.00 | **0.93 (6h)** |
| Kalman | 2.7% | 0.35 | 0.80 | 0.67 | 0.01 | 0.88 | 0.80 (12h) |
| Khandani-Lo | 1.0% | 0.07 | 0.60 | 0.52 | 0.01 | 0.77 | 0.60 (12h) |
| CUSUM | 0.3% | 0.01 | 0.23 | 0.20 | 0.24 | 0.42 | 0.23 (18h) |

**Correction in 1.4.1.** The 8% that this page showed for 1.3 and 1.4.0 came from our benchmark script, which judged only the best window. The option itself did not do that: when the best window was rejected, it went on to weaker parts of the same push. On 4,000 new panels it called 50.5% of ordinary price changes a seller. On panels where each market was centred on the whole file it was 71%. Version 1.4.1 judges the best window once, centres each market on the hours before the push, and weighs many possible courses of the price.

**New test on panels that were not used before** (rules written first). It is the third one: the first version passed on false calls but lost too many sellers, the second gave 8.3% in one of two ways of calling it, and the limit was 8.0%. The row for 50 to 1,000 names comes from the second test, scored with the final setting.

| Option `reversion_filter=True`, all defaults | 1.4.0 | 1.4.1 |
|---|---:|---:|
| Ordinary price changes called a seller, 300 names (4,000 panels) | 50.5% | **7.3%** |
| The same, 50 to 1,000 names, three ways of centring (9,600 panels) | 50.6% | **4.0%** (worst group 6.1%, 150 names, centred on the first days) |
| Strong seller found (`0.3`) | 84.0% | 73.0% |
| Weaker seller found (`0.2`) | 37.9% | 18.8% |
| Seller of another form found (`0.2`) | 65.2% | 31.3% |

Version 1.4.0 finds more, but it also calls half of the ordinary price changes a seller. Against the old score with only the first fault repaired, on the same panels: news 7.3% (old score 10.0%), strong sellers 73.0% (73.8%), weaker sellers 18.8% (28.3%), sellers of another form 31.3% (37.8%). So 1.4.1 is clearly weaker on small sellers and on sellers of another form. That is the price of fewer false calls.

**Change in 1.4.2: weaker sellers.** Before, a push had to be clear by itself. Now a faint push is enough, if the price then comes back more clearly: each missing bit of evidence for the push asks for one more bit for the return. Test on new panels, rules written first, both versions on the same files:

| `reversion_filter=True`, all defaults | Files | 1.4.1 | 1.4.2 |
|---|---:|---:|---:|
| Ordinary price changes called a seller, 300 names, four strengths | 4,000 | 4.0% | 4.2% (worst strength 6.3%) |
| The same, 50 to 1,000 names | 24,000 | 2.9% | 3.1% (worst group **9.0%**, 50 names, strongest news) |
| Weaker seller found (`0.2`), 300 names, test panels | 1,000 | 24.0% | **28.3%** |
| Weaker seller found (`0.2`), 50 / 100 / 150 names | 1,200 each | 4.4 / 19.8 / 33.8% | **9.9 / 29.7 / 42.9%** |
| Weaker seller found (`0.2`), 300 / 1,000 names | 1,200 each | 55.9 / 79.8% | **59.8 / 80.8%** |
| Strong seller found (`0.3`), 300 names, test panels | 1,000 | 68.9% | 70.9% |
| Empty panels with a claim | 8,000 | 0.00% | 0.04% |

**This test missed its written rule.** The rule allowed at most 8.0% in every group. With 50 names and the strongest news it is 9.0% (108 of 1,200); 1.4.1 has 8.6% there (103). We publish the change because it finds more weak sellers in every group and loses no seller that 1.4.1 finds. It was the fourth test of this detector. **More names help most:** a weak seller is found in 10% of panels with 50 names and in 81% with 1,000.

Chi-square and LSTM find more sellers (0.56 against 0.25 at strength 0.2) and find them faster (6 against 18 hours), but they call a seller on every ordinary price change. The panels come from the same kind of model that the detector uses, which is the best case for it. No real forced sale was used.

---

## 12. Structural break dating (card 13)

Three independent fresh-seed sets of two-year synthetic worlds (24 break worlds + 12 non-break controls each; 72 break worlds and 36 controls total) where a mechanism turns on (`start`) or turns off (`stop`) mid-sample. A hit requires dating the switch within `±10` calendar days.

| Evaluation set | Break hits (`<= 10d`) | Starts (`<= 10d`) | Stops (`<= 10d`) | Control false breaks |
|----------------|----------------------:|------------------:|-----------------:|---------------------:|
| Fresh set 1 | **15 / 24 (62.5%)** | 9 / 12 | 6 / 12 | 2 / 12 |
| Fresh set 2 | **12 / 24 (50.0%)** | 8 / 12 | 4 / 12 | 1 / 12 |
| Fresh set 3 | **10 / 24 (41.7%)** | 7 / 12 | 3 / 12 | 2 / 12 |
| **All three sets** | **37 / 72 (51.4%)** | **24 / 36 (66.7%)** | **13 / 36 (36.1%)** | **5 / 36 (13.9%)** |
| PELT, all three sets | 16 / 72 (22.2%) | 5 / 36 | 11 / 36 | 2 / 36 (5.6%) |
| BOCPD, all three sets | 0 / 72 (0.0%) | 0 / 36 | 0 / 36 | 1 / 36 (2.8%) |

The table shows version 1.4. The engine ran with `segment_selective=True` (`mte date --segment-selective`), which is not the default.

**The rivals are new and stronger than before.** Up to v1.3 this table said 0 of 23 for both. That was wrong: BOCPD could never report a switch in our code, PELT was read at the wrong place, and both ran on another set. Now both get the same worlds and the same cleaned data as the engine, and their settings were chosen on 36 other worlds before the test. The engine finds more switches than PELT (37 against 16, p = 0.0005), mainly starts. PELT has fewer false alarms (2 against 5 of 36; this difference can be chance). A later check gave PELT also the average of every 5-minute bar of the day: 14 of 72, not better. BOCPD with six new inputs found at most 4 of 72.

The engine part is the same as in v1.3. A stop is harder to date than a start: **set 3 missed its written rule**, which asked for at least 4 of 12 stops (3 found). Sets 1 and 2 passed.

**Version 1.5.0 on the same 108 worlds.** The repair of `date()` was made after these worlds were known, so this shows that the repair works here and is no new proof.

| Set | Dated within 10 days, 1.5.0 | 1.4 | Starts | Stops | False dates |
|---|---:|---:|---:|---:|---:|
| Set 1 | 14 / 24 | 15 / 24 | 8 / 12 | 6 / 12 | 0 / 12 |
| Set 2 | 16 / 24 | 12 / 24 | 10 / 12 | 6 / 12 | 0 / 12 |
| Set 3 | 13 / 24 | 10 / 24 | 8 / 12 | 5 / 12 | 1 / 12 |
| **All** | **43 / 72 (60%)** | 37 / 72 | 26 / 36 | 17 / 36 | **1 / 36** (before 5) |
| PELT, for comparison | 16 / 72 | | 5 / 36 | 11 / 36 | 2 / 36 |

Set 1 lost one date, sets 2 and 3 gained four and three. The word "starts" or "stops" is right on all 43 dates.

On 324 other made-up worlds the old version gave a false date in 38 of 204 worlds without a change, the new one in **1 of 204**. Of 120 real changes the old version dated 62 within 10 days and the new one **73**. These worlds were also used to test the repair itself. 26 changes get no date and 21 get a date that is more than 10 days off. PELT and BOCPD did not run on these worlds.

---

## 13. What the default scan finds on 20 real markets

The scan (same as v1.3) accepted 19 rules on 20 real 5-minute markets: `CLOCK-LOC` 10, `DATED` 4, `STATE-X` 4, `CLOCK-RET` 1.

- **US employment report:** a jump of volatility on the first Friday, 08:15 to 08:25 New York time, on EURUSD, GBPUSD, XAUUSD and SPY.
- **Order flow turns after an extreme move:** on three crypto perpetuals (1INCH, BNB, ENJ).
- **Daily currency rollover: mostly not a real price move.** The scan reports a fall at 16:45 to 16:55 New York time on EURGBP, EURUSD, GBPUSD and XAUUSD, and a rise at 18:00 on EURGBP, EURUSD and GBPUSD. These files hold bid prices, and at the rollover the gap between bid and ask becomes wider. With middle prices the fall is gone on EURGBP (0.76 bp becomes -0.38), GBPUSD (0.99 becomes 0.11) and XAUUSD (2.26 becomes -0.22). The rise stays partly: 0.62 of 0.75 bp on EURUSD and 1.38 of 1.77 on GBPUSD, there without proof. We did not check the fall on EURUSD and the rise on EURGBP. **Versions before 1.4 listed these as recurring effects without this warning.**

EURGBP follows from EURUSD and GBPUSD, so these three are not independent markets. **Check your own data:** a clock rule on bid prices can be a change of the spread. Use middle prices when you can.

---

## 14. New in 1.5.0: tests of the tool itself

All worlds in this section are made up unless the text says something else.

### 14a. Does your own column know the future?

| Test | Leaks found | Honest columns blamed |
|---|---:|---:|
| `check_causal`, leaks written by somebody else, blind | **270 of 270** | 0 of 135 |
| `check_causal`, 14 shapes of leaks and 22 honest shapes (text, very small, filled, yes/no columns) | **560 of 560** | 0 of 880 |
| `hygiene`, the finished table alone, on the same 270 blind leaks | 46 of 270 | - |

`check_causal` needs the function that makes the column. These numbers were measured with one table. Since 1.5.1 it can also cut other tables at their publication time (`side=`); that part has unit tests, but no number here. The test of the finished table runs by itself in every scan, but it misses most hidden leaks. Neither can see revised values, a wrong publication date, or markets that no longer exist.

### 14b. Checking the same data every month

A rule whose true profit after costs is zero, one check a month, 20,000 simulated rules in each case:

| Test part | Months of checks | TRADEABLE in one check | At least once | With `--plan-years` |
|---|---|---:|---:|---:|
| keeps its first day, starts with 3 months | 1 year | 2.9% | 9.7% | **1.9%** |
| keeps its first day, starts with 3 months | 3 years | 2.7% | 13.4% | **2.0%** |
| keeps its first day, starts with 6 months | 5 years | 2.6% | 13.6% | **2.4%** |
| keeps its first day, starts with 1 year | 10 years | 2.5% | 14.3% | **2.4%** |
| always the newest 3 months | 1 year | 2.9% | **23.8%** | below 0.1% |
| always the newest 3 months | 3 years | 2.7% | **52.8%** | 0% |
| always the newest 6 months | 5 years | 2.6% | **54.6%** | 0% |
| always the newest year | 10 years | 2.5% | **61.2%** | 0% |

The price: a rule with a true Sharpe of 1.5 passes at least once in 88% of cases over three years without the plan and in 75% with it. When the test is always the newest part, the plan can never be reached; keep the first day. The real `tradeable()` function on 300 hourly made-up markets with a rule that earns exactly its cost, 22 monthly checks over two years: TRADEABLE at least once in 27 (9.0%) with a fixed first day, in **3 (1.0%)** with the plan, and in 75 (25.0%) when the test is always the newest 90 days.

### 14c. Trying many own columns

Fifty random columns, one after the other, on the same 1,500 daily bars, in 240 made-up markets (12,000 searches with the real `scan`): **no** false rule on an own column, with the counter and without it. With 95% confidence that is less than 1.3% of markets after 50 tries. So in this search the counter is a safeguard: it had nothing to repair here, because the search already allows very few false rules.

It has a price. A real column, 2,500 daily bars, 100 markets for each strength of the link with the next day:

| Link | Confirmed at try 1 | At try 10 | At try 50 |
|---|---:|---:|---:|
| 0.2 | 29 | 20 | 11 |
| 0.3 | 94 | 91 | 85 |
| 0.4 | 100 | 100 | 100 |

Weak links are mostly missed, also at the first try: a link of 0.2 is already strong for real daily data. Put all columns of one idea into one file; that is one try.

### 14d. Splits (measured with 1.5.0)

Real daily prices, unadjusted. The rule was chosen on 129 US stocks and then checked on 129 others: 268 of 346 splits found, and 1 of 417 other moves of 1.4 times or more taken for a split. On 26 coins (up to June 2023, bars of 5 minutes to 1 day) with 96 moves above 40%, no real move was taken out. The missed splits stay in the returns, as before. **Reverse splits** (fewer shares, a higher price) were mostly missed in 1.5.0: such stocks have often made very large moves shortly before, and then these signs cannot tell a split from a real move. Version 1.5.1 has a separate test for them, which looks at the number of traded shares. We give no hit rate for it yet. `--splits drop` also takes out the moves that are only named as a possible split.

### 14e. Markets with opening hours

| Bars, starting at half past | 1.4.4 | 1.5.0 | Empty worlds with a claim |
|---|---:|---:|---:|
| 1 hour | 1 of 50 | **10 of 50** | 0 of 400 |
| 30 minutes | 7 of 50 | **38 of 50** | 0 of 200 |
| 5 minutes | 40 of 50 | **46 of 50** | 0 of 150 |
