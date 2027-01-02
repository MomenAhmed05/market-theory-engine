# Changelog

## 1.5.1

A maintenance release. On data without a split, the forecasts and the search give the same numbers as 1.5.0.

### Fixed
- **Reverse splits** (fewer shares, a higher price) were mostly read as huge rises. A 10 to 1 reverse split counted as a rise of about 900%. Now a rise of 2.5 times or more that the opening price already shows, with fewer traded shares than usual, is taken out of the return and named. A rise with at least the usual number of traded shares stays; `--splits drop` takes it out too when it is near a usual ratio. Some reverse splits are still missed, above all in thinly traded stocks, and the ratio is an estimate, so use adjusted prices when you can.
- **Moves above 50% in one bar were cut in the printed profit of the exact rules, also in `tradeable()`.** A rule could look better than it was. In a made-up market with three falls of 60%, the printed result on unseen data was a loss of 44 bp a trade; with the true moves it is a loss of 59 bp. The profit now uses each move as it was. The exact search and its proof still cut such moves, so they find the same rules.
- **A warning for such trades of the exact rules.** The text report, the Markdown and HTML reports and `tradeable()` say how many of them hold a move above 50% in one bar. Other rules have no such warning. If that move is a fault in your file, check the prices.
- **Wrong note about splits with `--holdout-days`.** `mte check` said "The table has its own returns" although the split had been taken out. The numbers were right. The note is now the same with and without a holdout.

### New
- **`check_causal` can test a column that joins another table.** `check_causal(build, data, side={"name": (table, "time column")}, asof="15:30:00")` also cuts the other tables, each at its own publication time. Before, a join on the wrong date could pass. It cannot see a table that your function reads by itself, or a value that was already wrong inside a table.

## 1.5.0

The tool now says more about what can be wrong: with your own columns, with the file, and with a rule that you check again and again. Splits, the dates of changes, and markets with opening hours are repaired. The search finds the same rules as 1.4.4 on round-the-clock data without a split. What changes there is the report: weaker copies of a rule, and rules that beat only the forecast, are no longer counted as patterns.

### Fixed
- **`date()` gave start and stop dates to rules that never changed.** Each rule was tested alone, so five rules had five chances of a false date, and a rule that became a little weaker was called "stops". Now the p value is corrected for the number of rules, and a start or stop needs a weaker side with at most half the strength of the stronger side. In 204 made-up worlds without a change, false dates fell from 38 to 1. A smaller real change is printed as "its strength changed about DATE". New fields: `p_adjusted`, `rules_dated`, `strength_changed`.
- **The date of a break was pulled to the middle of the data.** The engine now takes the most likely day. In 120 made-up worlds with a change, 73 dates were at most 10 days off (62 before). On the 108 worlds of our published date test, which were known by then, 43 of 72 changes are dated within 10 days (37 before), with 1 false date in 36 worlds (5 before).
- **"starts" and "stops" were the wrong way round for rules with a negative effect.** The word now follows the strength of the rule. It was right for 28 of 62 correct dates before, and for 73 of 73 now.
- **The exact search found almost nothing on bars that start at half past,** for example hourly US stocks (09:30, 10:30 ...). These bars never reached the search. Rules on the market's own price moves also asked for 20 days of 24 hours, which a market with opening hours never has. In made-up worlds with a strong planted rule the search now finds 10 of 50 with hourly bars (1 before), 38 of 50 with 30-minute bars (7 before) and 46 of 50 with 5-minute bars (40 before). In 750 worlds without a rule it found nothing.
- **Rules that beat the forecast but not the market** are set aside. The forecast knows only momentum that is the same up and down. When the price goes on after highs only, the forecast also expects it to go on after lows, is wrong there, and "price rises after lows" was confirmed, although the price fell. A price rule must now also hold in the returns themselves; if not, the report says "do not trade it". Test on later time (some of these markets had been looked at while this was built, so it is not a closed test): rules found in 2021-22 (crypto) or up to October 2025, then the time after. The 8 main price rules all held (strength 4.8 to 9.6 in the returns, 0.6 to 1.6 bp per trade before costs); the 8 set aside did not (-10.0 to 1.3). Order-flow rules get no such check, and most of the 14 main ones found did not hold later.
- **A share split in unadjusted prices no longer counts as a crash.** Before, `mte check` named a 7 to 1 split but kept it as a fall of 86%, and the next forecasts were far too wide. Now the split is taken out of the return of that bar and the rest of the move stays. On 42 real splits the usual (median) next-day sd was 4.8 times too wide before and is equal to the one from split-adjusted prices now; 29 of the 42 are within 1%, the other 13 are as before or better.
- **A real crash must not be taken for a split.** A split is only taken out when the opening price, the range of the bar and the volume all look like one. On 129 US stocks that were not used to choose the rule: 268 of 346 splits found, and 1 of 417 other moves of 1.4 times or more taken out (Kroger, 31 October 1988: exactly 3 to 1 on usual volume). The other splits are kept, as before; about half are named in a note. Reverse splits (fewer shares, a higher price) are mostly missed; `--splits drop` also takes out the named ones.
- **Splits of 3 to 2** were never named. Now they are.
- **Numbers beside the wrong rule.** When one family had several rules, `gain_bits_unseen` and `p_unseen` of one rule could stand beside another rule of the same family. The rules themselves and their p values were right. Now each rule keeps its own numbers.
- **Wrong direction in the text** of one kind of rule (a time of day that follows or goes against an earlier move): it always said "follows". It names the right direction now.
- **Downloads that end with the price of this moment** (for example hourly files from Yahoo) stopped with an error. This last row is now left out and named.

### New
- **Leak guard for your own columns.** `scan` and `check` test every `x_` column for signs that it knows the future, for example values scaled with the whole table, or a link with later moves. A finding is a WARNING line. The result itself does not change. `mte.hygiene(data)` runs this test alone.
- **`mte.check_causal(build, data)`** is the strong test. Give it the function that makes your columns. It runs the function again on shortened and on changed data; a value that changes when only later rows change knows the future. In a blind test it found 270 of 270 leaks and blamed none of 135 honest columns. A second test with text, very small, filled and yes/no columns: 560 of 560 leaks, 0 of 880 honest functions. The quick test of the finished table is much weaker: it found 46 of the same 270.
- **Repeated checks are counted.** A rule without any profit gets TRADEABLE by luck in about 2.5% of single checks. Checked each month it gets it at least once in 10% to 14% of cases when the test keeps its first day, and in 24% to 61% when you always take the newest N days (20,000 simulated rules for each of eight cases, 1 to 10 years). `mte check --cost-bp` now says how often you checked this data, and names the first day to keep.
- **`--plan-years N`** sets a stricter limit for repeated checks: with it the 10% to 14% become 1.9% to 2.4%. The real function on 300 made-up markets, 22 monthly checks: 27 wrong answers without the plan, 3 with it. With a true Sharpe of 1.5 and three years of checks, 75% of rules pass with the plan and 88% without it.
- **Tries with own columns are counted.** Each new set of own columns on the same prices is a new chance to be lucky. In search number k, a rule on an own column must be k times as rare, and the report says "NOT confirmed" when it is not. In 240 made-up markets with 50 random columns each (12,000 searches) there was no false rule with or without the counter, so it is a safeguard. The price: a real link of 0.2 with the next day is confirmed in 29 of 100 markets at the first try and in 11 at try 50; a link of 0.3 in 94 and 85.
- The counts are kept in one small file on your computer. It holds numbers made from the returns, never a price, a name or a result, and it is not sent anywhere. `MTE_CHECKS=off` switches it off.
- **`coverage` line** before every result: rows read, repeated times dropped, rows without a price, trading days without bars, and bars missing on other days. The normal week is learned from the file, so nights and weekends are not gaps.
- **Echoes: one edge is reported once.** A strong pattern makes weaker rules true as well: between the bursts of a cycle the price looks as if it falls, often at half the period. Now each rule is asked again on the unseen part after the stronger ones are taken out. A rule that loses its strength is listed as an `echo` under its main rule and is not counted as a pattern. Nothing is deleted: `accepted` in the JSON holds the same rules as before, each with the new field `echo`. Held-out test with patterns planted in real prices of 12 markets (2023, direction of whole days redrawn): of 77 lines that are not the best line of a planted edge, 58 are gone, and all 40 real edges stay. Of the 19 that stay, 5 are also found in the market without planted patterns, 6 describe a planted edge again in other words, and 8 are copies that were missed. Limit: rules that depend on earlier moves are the hardest to fold. On the 160 worlds of our closed exam the report goes from 262 lines to 158, lines that match nothing from 44 to 27, and one of 73 found patterns is listed only as an echo.
- **`mte check --power`:** plants time-of-day and weekday patterns of known size in copies of your own data, runs the real search on each copy, and reports the size that it finds in 80% of them. With `--cost-bp` it also says about how many days you need. It is slow (up to 60 more searches); `--jobs 4` uses four cores and gives the same numbers.
- **`--splits keep`** leaves every split in, **`--splits drop`** also takes out the moves that only may be a split. In Python: `mte.prepare(data, splits=...)`.

### Good to know
- **Order-flow rules are the weakest kind.** They do not get the check on real prices, and most of the 14 main ones in our test did not hold later. Do not trust them without your own test on new data.
- Hourly stocks are still hard: two years hold only about 100 events of such a rule. "Nothing found" is not a proof that nothing is there.
- A table without open, high, low and volume cannot show the difference between a 2 to 1 split and a crash. There only 7 to 1 and more is taken out; smaller ones are named and kept.
- With 90 days of 5-minute bars the search cannot confirm a pattern that comes once a week, whatever its size. `--power` now says this.
- `date()` uses 1,999 random copies (400 before), so it takes a little longer.
- 26 of the 120 changes in the test get no date, and 21 get a date that is more than 10 days off.
- "No warning" from the leak guard means that these tests found no leak. It does not mean that there is none.

## 1.4.4

The answer after costs is more careful with few trades, and a profit per trade is shown beside the profit of the same trade at any time. The search and the forecasts do not change.

### Fixed
- **`tradeable()` was too optimistic in some cases.** Its 95% range treated days as independent and was too narrow in short test windows. On rules without profit, the wrong answer TRADEABLE came in 4.6% of made-up worlds with one trade a day over 10 days, and in 6.9% when the profit of one day follows the day before (link of 0.3). About 2.5% is expected. Now it is 2.4% and 3.7%, and at most 3.7% in 26 kinds of worlds. With one trade a day over 60 days or more almost nothing changes (3.2% before, 2.8% now).
- **How it works now:** the profit of each trade is split over the trading days on which it is open, and random blocks of days are drawn again.
- **One single trade could be TRADEABLE.** Its range had no width. Now a single trade, or trades on fewer than two days, give no range and the answer UNDETERMINED.

### New
- **"The same trade at any time":** `mte check`, `mte scan` and the reports show this number beside the profit per trade on unseen data. In a rising market every buyer earns, and this number shows how much. In the results it is `bp_any_time`.
- **`interval="independent"`** in `tradeable()` gives the range of version 1.4.3. The new field `block_days` shows the mean length of a block.

### Good to know
- Some rules that were TRADEABLE are now UNDETERMINED. A real profit is found in 63% of the worlds with 10 days (76% before), in 78% with 60 days (80% before) and in 59% with days linked by 0.3 (72% before). A longer test window helps: use `--holdout-days 60` or more when you have the data.
- The benchmark page has the hourly stock result by year. The lead over LightGBM is uneven: 0.31 bits per bar in 2008, 0.04 to 0.05 from 2010 to 2015.

## 1.4.3

Two faults in live forecasts are repaired, and the program is faster. There is no new search or forecast model, and the benchmark numbers do not change.

### Fixed
- **`forecast(..., horizons=...)`: wrong variance in the last rows of a file.** The engine did not know the usual size of moves in the hours after the end of the table. Example USDCHF, 15-minute bars, last row: 1.79 times the right value for the next hour, 0.94 for 6 hours and 0.36 for 24 hours. If you used the last rows for live work, run them again. Earlier rows were right.
- **`forecast()` left out the bars of an unfinished last day** and did not say so. It now goes up to the last bar of the file. `scan()` still uses complete days only.
- **`--oov`, first rows of a file:** three inputs were filled with later values: the open interest and two measures of the usual size of moves. Now only past values are used.
- **`--oov`, after the scan:** `date()` failed on a finding of this search.
- **`--oov`, help text:** it said that this option searches your own columns. That was wrong: it lets a learned model propose new kinds of rules. Your own `x_` columns are searched in every scan; `--exact`, always on from 1-hour bars, asks more questions about them.
- **One clock search** used random numbers that changed with every start of the program. The same file now always gives the same result.

### Better
- **Faster, with the same numbers.** `forecast()` is 1.6 times faster on one core and 5.3 times on eight; `scan(exact=True)` is 1.3 times faster on one core and 2.3 times on eight (measured on one computer).
- **`n_jobs`** for `forecast()` and `scan()`: the number of cores. The result does not depend on it.

## 1.4.2

More weak forced sellers are found, faults in the check after costs are repaired, and wrong sentences on our pages are corrected.

### Better
- **`scan_panel(reversion_filter=True)` finds more weak sellers.** A faint push is now enough when the price comes back clearly. New panels, both versions on the same files: weak sellers 24.0% to 28.3% with 300 names, 19.8% to 29.7% with 100 names, 4.4% to 9.9% with 50 names. No seller of 1.4.1 is lost. False calls on ordinary price changes: 4.0% to 4.2%. **The test missed one limit that we wrote down before:** 9.0% false calls with 50 names and very strong news, 8.0% allowed (1.4.1: 8.6%). `threshold_bits=0.0` gives the old behaviour.

### Fixed
- **`tradeable()` on rules of the exact search** ignored `fill="open"`, a cost per bar, `force_offset` and `interval="t"`. All four work now. A rule that earns only in the overnight gap could look tradeable before.
- **Broken prices in a table whose index has repeated values** were named in the notes but not removed.
- **A panel that is too short** gave "nothing found". It now gives one clear sentence.
- **The written report of a panel** showed no start day.

### Corrected on our pages (the program did not change)
- **Card 5, releases:** our GARCH + events rival had an error for two currency pairs. Right: 11.61 bp and 77.8% (before: 11.55 and 80.3%). The good 90% interval of the engine comes from a recipe in the test, which `forecast()` does not have; GARCH with the same recipe is as good. The card shows no lead any more.
- **Card 9, generator:** the mean rank uses 8 measures, not 6. The numbers are the same.
- **Card 10, `--oov`:** the test ran this search alone, without the default questions.
- **Card 12, forced seller:** the row of the engine now shows what a user gets with all defaults: 9 false calls in 100 ordinary price changes and power 0.73 (1.4.1 in the same way: 8 and 0.72; the page said 8% and 0.74, with a threshold set on empty panels).
- **Card 13, dates:** the engine ran with `segment_selective=True`, which is not the default. PELT and BOCPD with richer input are not better (14 and at most 4 of 72).
- **Kronos, volatility of the next 7 hours:** the old numbers were one hour off. Right: median QLIKE 0.349 for the engine, 0.350 for Kronos, 0.292 for Kronos after extra training. The conclusion is the same.
- **Card 7, noise worlds:** the page did not say that each of the 1,000 worlds has 180 days, not two years.
- **Exact search:** the pages of 1.4.0 and 1.4.1 named "positions in proportion to an earlier move". This version does not have that question.

### Checked again
- **Card 8, hidden patterns:** the search of 1.4.2 makes the same claims as 1.4.0 in all 160 worlds of the closed exam (73 of 120 patterns, 44 of 262 claims match nothing, no claim in 40 empty worlds).

### Added
- The README says which bars each column of `forecast()` covers.

## 1.4.1

A repair of the forced-seller detector, and a new rival in the stock benchmark.

### Fixed
- **`scan_panel(reversion_filter=True)` called news a seller far too often.** Our page said 8%. The option gave 50.5% on new panels of the same kind, because it went on to weaker parts of a push after the best window was rejected. The AI-agent tool `mte_panel_file` has this option on by default. Now: 7.3%, and strong sellers are found in 73.0% of panels. **The price:** weaker sellers are found in 18.8% (1.4.0: 37.9%).
- **Panels that were centred before use.** When each market was centred on the whole file, news looked like a push that comes back. When it was centred on a short past, the scan found pushes in panels without any. The detector now centres each market itself.
- **`mte panel` had no filter for news.** It now has one and says when a push looks more like news. `--keep-news` gives the old behaviour.

### Changed
- `reversion_bits` has a new scale, and the default `reversion_threshold` is 1.35 (before: 0.83). If you set your own threshold, check it again.
- With `reversion_filter=False` the detector still reports every push over several days, news included.

### Added
- **Kronos-base** (102M parameters, pretrained on market data) in the test with 40 US stocks: the engine is proven ahead on 40 of 40 for the next hour. After extra training of Kronos on these stocks the lead is smaller (+0.15 bits, 35 of 40). For the volatility of the next 7 hours both are equally good, and Kronos is slightly better after that training.

## 1.4.0

Better forecasts at every bar size, and a search that finds more hidden patterns. Hourly, 4-hour and daily bars now work in full.

### New
- **New forecast for bars of 60 minutes to 4 hours, and for daily bars:** one model with short and long memory for each. It replaces the choice between many models. On 5- and 15-minute bars the model works together with the old one: their forecasts are averaged, and the better past score gets the larger share (25% to 75%). One broken price can no longer spoil the forecast for years.
- **New questions (`--exact`):** clock times and calendar days crossed with an earlier move, extreme moves and first breaks, and positions in proportion to an earlier move.
- **Bars of one hour or more:** the new questions are always on. Hourly bars, two years, 60 made-up markets for each hidden pattern: one hour of the day 28 found (before 0), one hour on one weekday 13 (0), reversal 40 (0), move after a large move 19 (0). Daily bars: 146 of 200 (0). False claims: 1 of 1,329 empty hourly worlds, 0 of 3,000 empty daily worlds.
- **Detection limit:** when nothing is found in a daily market, the report says how large a pattern must be to be found.
- **Late entry:** the report says how much of the profit is left when the trade starts one bar later, and warns when the first bar is needed.

### Measured
- Bars of 5 minutes: best volatility forecast in 68 of 72 market-years (v1.3 64); 15 minutes: 67 (v1.3 65).
- 60 minutes: best return forecast in 72 of 72 (v1.3 67). 240 minutes: 65 of 67 (v1.3 56), proven on 15 of 15 markets (v1.3 7). Hourly US stocks: 424 of 427 (v1.3 386).
- Daily forecasts: best in 33 of 57 market-years (v1.3 10). The rule of 80% is still missed.
- Closed exam with 120 hidden patterns: 73 found with `--exact`, v1.3 55. More claims match no pattern: 44 of 262 (v1.3 24 of 136).
- False claims on 1,000 new noise worlds: 0, also with all new questions (at most 0.37% with 95% confidence). The run before the repair of the cycle search had 6 and 7, an earlier test of 1.3 had 3.
- The GARCH-t and HAR rivals of the 1.3.0 benchmarks were set up too weakly. They are repaired, and all v1.3 numbers are corrected.

### Fixed
- **Round price levels** (`STATE-X`): the size of a level was set from the middle price of the whole table, which uses later prices. It now follows the price bar by bar.
- **`forecast()` in 1.3 used later data for one choice:** on intraday bars it picked its model by the score over the whole table. Now only earlier days count. The benchmark numbers of 1.3 are not affected, because they were made with past-only choices.
- **Cycle search:** cycles that meet only a few times of day (for example 64 bars of 5 minutes) are no longer searched. The normal daily habit of volatility looked like such a cycle and caused 3 of 6 false claims in 1,000 noise worlds.
- **Own event days on daily bars** (`caldays` with the new questions) were moved to other dates. They now keep their dates. Hourly and 5-minute tables were right.
- `forecast()` on a price that never changes says so. Before, it gave rows with a volatility of zero.
- **Tables with many missing bars** are read with the right bar size. Before, the size was the middle gap, which is too long when many bars are missing.
- The last day of a table is kept when it is complete. Before, hourly tables and stock tables always lost it.

### Corrected in the benchmark pages
Before this release all project notes were read again and compared with the public pages. These points were wrong or missing in earlier versions:
- BTC in the 5-minute test is the spot market, not a perpetual.
- Two "recurring effects" at the daily currency rollover are mostly a wider spread in bid prices.
- The generator is behind a plain block bootstrap, and its test stocks had been used before.
- `--oov` failed its written check on real-crypto controls (3 of 12, allowed 2), and 6 control worlds were not shown.
- The dating test said 0 of 23 for PELT and BOCPD. Our code for both was wrong, and they ran on another set than the engine. Repaired and on the same worlds: PELT 16 of 72, BOCPD 0 of 72, the engine 37 of 72.
- Chi-square and LSTM find forced sellers faster than the engine. The table said "n/a".
- The line "21 of 21 rules hold in both halves" is removed: the engine keeps only such rules, so it was always 100%.
- Best against the LSTM in 434, not 435, of 435 stock-years.

### Changed behaviour
- `forecast()` gives other numbers. The old way: `EngineConfig(short_bar_forecast_member="", intraday_forecast_member="", daily_forecast_member="")`.
- Daily tables use all history by default, not the last 730 days.

### Not changed
- Forecasts on 5- and 15-minute bars for one day ahead, `--oov`, the panel detector and the generator. Their losses stay: event bars, retail sales, unknown patterns.

## 1.3.1

Fixes only. The search, forecast, dating and panel methods are the same as in 1.3.0. A table of 220 command line cases (every command, every option, good and bad files) was run on both versions: 1.3.0 ended with a Python traceback in 67 of its 211 cases, 1.3.1 in none. For valid 5-minute, daily, weekly and monthly tables all result numbers are identical.

### Output
- All commands print one short style: data, test, patterns, cost, risk, files. Long explanations, engine code words, raw JSON and run times are gone from the screen. The JSON files keep everything.
- Dates are short, equal patterns are shown once, a p value is never shown as 0.
- `mte --help` explains the words of the report.
- Card: the cost line no longer covers the dates, the bar size is correct (it always said 5-minute), and the cost test days have their own color.
- Reports: the number of days is the number in your data (it was always the maximum window).

### Wrong results without a warning, now fixed
- An unknown name in `--families` gave "no pattern". It is now an error.
- `--horizons 0` gave a risk of 0. `--n-bars` 0 or less was ignored. `--start` and `--end` were ignored for files. Panels without numbers and tables without a price gave a result.
- For 15-minute to 4-hour bars the last complete day was always left out. It is used now, so results on these bars can change a little.
- Single broken prices (more than 3 times off for one bar) and prices of zero or below are left out and named in the report.
- A table longer than the window says which days are used.

### Known limit, now shown
- On bars of 1 hour or more the search misses most patterns: 0 of 30 strong hidden patterns in made-up markets, against 15 of 15 time-of-day patterns on 5- and 15-minute bars. The report says so when it finds nothing. The risk forecast is not affected.

### Errors
- Every wrong input gives one sentence and exit code 2, before the work starts: missing, empty or damaged files, unreadable times, missing columns, unusable output names, dates that are not dates, days in the future.
- MCP tools answer with a sentence and not with a Python error.
- File names in any script work in a Windows pipe. Ctrl+C stops without a traceback.

### Input
- Accepted now: semicolon or tab files, UTF-16, `Date` / `Adj Close` / `timestamp` and similar names, Unix times, day-first dates, text numbers, bar closing times, and bars below 5 minutes (joined to 5-minute bars). Each change is a `note` in the report.
- A text column no longer stops the run.
- Missing days of a coin download in parallel.

## 1.3.0: correction of the benchmarks (23 December 2026)

No engine code changed. The GARCH-t and HAR rivals were set up too weakly, so some 1.3.0 results looked better than they are. The rivals were repaired and scored again:

- GARCH-t lost its last volatility value at the start of each month.
- GARCH-t, GARCH + events and HAR learned from filled bars at times when the market was closed.
- HAR used 288 bars as one day at every bar size.

What changed: daily bars `40/65` to **`11/65`**; 240-minute bars `62/67` to **`56/67`**, with the lead proven on 7 of 15 markets, so this size no longer passes; 60-minute bars `70/72` to **`67/72`**; 5-minute volatility `69/72` to **`64/72`**; the mean lead over GARCH-t on US hourly stocks `+1.39` to **`+0.13`**; scheduled releases from a win to **on par** with GARCH + events. The 5-minute and 15-minute return forecasts stay at `72/72`. The full table is in `docs/BENCHMARKS.md`. The 1.3.0 section below is corrected too.

## 1.3.0

A ground-up rebuild of the forecasting, discovery, dating, panel, and synthetic generation engine with zero global state, zero temporary parquet I/O, full pandas 2.x and 3.x compatibility, and strictly causal return forecasts throughout.

### Forecasting & Volatility
- **Strictly causal return forecasts (fixes v1.2 order-flow leak):** v1.2 included contemporaneous same-bar `flow_t` inside the return location regression when a `flow` column was present. v1.3.0 strictly forbids contemporaneous flow in return predictions (lagged flow `<= t-1` only) and beats all rivals across every intraday timeframe cleanly.
- **Two-component asymmetric Beta-t-GARCH (`B2C` / `B2CL`) + empirical-Bayes shrinkage:** adds a fast/slow asymmetric score-driven volatility model, optional causal Parkinson OHLC range innovation selected by prequential code length, and empirical-Bayes winsorized moment variance (`eb_winsor`). Flips real 5-minute volatility forecasting (QLIKE) from `30/72` in v1.2 to **`64/72`** (`15/15` full markets), cuts hourly US stock mean QLIKE from `12.87` to **`1.85`**, and advances real 5-minute return density to **`72/72`** (`15/15` CI > 0) and fresh synthetic worlds to **Rank 1 in 4/4 regimes**.
- **Adaptive Conformal Inference for scheduled-release paths:** raises 90% interval coverage after US employment, retail sales, and FOMC releases from `69.4%` to **`88.4%`** while improving CRPS (`11.77 -> 11.69 bp`).
- **Native daily-bar support & ridge regularization:** avoids expanding daily bars onto a 5-minute grid, eliminates the 240-day warm-up discard, and reaches `11/65` strictly causal daily stream-years (`13/15` markets CI > 0 vs LightGBM).

### Mechanism Discovery & False-Claim Control
- **10× lower false-claim rate on realistic noise (`3.1% -> 0.30%`):** `3 of 1,000` false claims on fresh realistic-background noise worlds (95% CI `0.10–0.88%`) via causal `K=6` Fourier harmonic flow-seasonality detrending in `CLOCK-FLOC`, lagged flow-activity volatility rivals in `STATE-X`, removal of diurnal alias periods from `PERIODIC`, and exact Besag-Clifford fallback when GPD tail estimates become heavy-tailed.
- **Holiday-safe shift nulls:** fixes an infinite rejection-sampling loop when a trading block is exactly 2 days long.
- **Dated volatility kernel (`DATED` + `VOL`):** automatically discovers US Employment Report (`FIRST_FRIDAY 08:15–08:25 NY`) volatility spikes on **4 of 5** macro markets with zero external calendar (`0/5` in v1.2), and discovers **4/5** Employment and **4/5** FOMC releases when given a calendar with **0/15** false claims on shifted-date placebos.
- **Two-year discovery & state-triggered mechanisms (`STATE-X`) upgraded:** on the 72 two-year benchmark worlds, v1.3.0 matches `18/66` recall (~3× Event Study `6/66` and LASSO `7/66`) while slashing false accepts by >3× (`10/50 = 20.0% -> 3/49 = 6.1%`, Wilson UB `16.5%`), keeping `0/8` controls, and unlocking state triggers (`2/12` vs `0/12` in v1.2). On two dedicated fresh state sets, `STATE-X` recovers `10/72` with `100%` precision and `0/24` control false claims.
- **Self-calibrating out-of-vocabulary family (`--oov`, zero external pool, zero abstention):** replaces v1.2's 402-world reference pool with residualized 4-head LightGBM proposals, multi-block top-K rule distillation, and an in-sample shift null (`51/116 = 44.0%` recall, **`0/51 = 0.0%` wrong outputs**, `0/24` synthetic controls, `3.0%` realistic noise, `2.0%` unseen generator; `3/12` on real-crypto controls).

### New Capabilities & Product Layer
- **Structural break dating (`mte.date()` / `mte date`):** segment-selective clock scanner + autocorrelation-safe block-permutation CUSUM dates starts and stops within 10 days on **37/72 (`51%`)** two-year break worlds across three fresh sets (up from `0/23` in v1.2), with 90% confidence intervals.
- **Hidden forced-seller panel detector (`mte.scan_panel()` / `mte panel`):** ships the Bayesian multi-day unwind detector paired with a vectorized leave-one-out direction reversion filter (`reversion_filter=True`), cutting ordinary-repricing false alarms from `19%` to **`8%`** at default specificity (`2.3%` null FA, `18h` online delay vs `24h`) and Pareto-dominating v1.2 across the full operating curve (`87 ms/panel`).
- **Calibrated synthetic market generator (`mte.MTEGenV3` / `mte generate`):** fits asymmetric two-component volatility and empirical-Bayes intraday seasonality to simulate realistic return paths (`#1` composite rank `2.42`, 95% CI > 0 vs all 5 rivals across 20 tickers × 3 seeds).
- **Fresh-holdout `tradeable()` + Markdown/HTML reports + expanded MCP server:** enforces strict holdout separation (`holdout_from` / `mte check --holdout-days H`), supports per-bar cost vectors and `fill="open"`, adds offline Markdown/HTML reports (`mte check --report`), and expands `mte-mcp` to 6 tools (`mte_check`, `mte_check_file`, `mte_forecast`, `mte_date_file`, `mte_panel_file`, `mte_scorecard`).

---

## 1.2.3
- Added `mte check` (download Binance bars or read a local file -> plain-English verdicts + PNG card) and the initial `mte-mcp` server (4 tools).

## 1.2.2
- Fixed `KeyError: 'ABSF1'` in the confirm stage; published realistic-background noise false-claim rate (`33/1,060 = 3.1%`).

## 1.2.1
- Enabled returns-only inputs, strict 5-minute bar-size validation, and full-window scanning.
