# Check MTE yourself

These self-contained checks run directly on your machine using data you generate or own. The full 15-comparison benchmark suite uses multi-year historical market datasets whose redistribution terms do not allow bundling, so these checks let you try the main functions of `market-theory-engine` 1.5.1 yourself.

## 1. Install and forecast (under 1 minute)

```bash
pip install "market-theory-engine==1.5.1"
python -c "import market_theory_engine as m; print(m.__version__)"   # 1.5.1
```

Run `examples/quickstart.py`:

```bash
python examples/quickstart.py
```

It generates 150 days of synthetic 5-minute bars and prints the past-only Student-t density and 12-bar variance forecast (`mu_bp`, `sigma_bp`, `dof`, `var_bp2`, `var_12_bp2`). First use compiles Numba kernels once (~5–10 seconds). With `--scan` it also runs the search and break dating.

## 2. Planted mechanism discovery (~30–60 seconds)

```python
import numpy as np, pandas as pd, market_theory_engine as mte

rng = np.random.default_rng(7)
days = 150
n = days * 288
ts = pd.date_range("2023-01-02", periods=n, freq="5min", tz="UTC")
ret = rng.standard_t(5, size=n) * 0.0015
# Plant a weekday 14:00 UTC return bump (+20 bp)
ret = ret + ((ts.hour == 14) & (ts.minute == 0) & (ts.day_of_week < 5)) * 0.0020
df = pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(ret)), "ret": ret,
                   "flow": rng.uniform(-1, 1, n), "volume": rng.uniform(1e3, 5e3, n), "oi": np.nan})

res = mte.scan(df, days=150)
for item in res["accepted"]:
    print(item["family"], "->", mte.describe(item))
```

Expected: one accepted program at weekday 14:00 UTC (`CLOCK-LOC`), passing both the search null and the unseen last-third confirmation.

## 3. Pure noise spot check (under 30 seconds)

Set the planted bump to `0.0` with `days=90`. Expected: `res["accepted"]` is empty. (On 1,000 realistic-background noise worlds, the default scan made a false claim in 0; before the last repair in 6 = `0.60%`.)

## 4. A column that knows the future (under 10 seconds)

```python
import numpy as np, pandas as pd, market_theory_engine as mte

rng = np.random.default_rng(1)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1500)))
bars = pd.DataFrame({"ts": pd.date_range("2018-01-01", periods=1500, freq="D", tz="UTC"), "close": close})

honest = lambda d: d.assign(x_a=d["close"] / d["close"].rolling(20).mean() - 1)
leaky = lambda d: d.assign(x_a=d["close"] / d["close"].rolling(21, center=True).mean() - 1)
scaled = lambda d: d.assign(x_a=(d["close"] - d["close"].mean()) / d["close"].std())
for name, f in (("honest", honest), ("centered window", leaky), ("scaled with all rows", scaled)):
    print(name, "->", mte.check_causal(f, bars)["result"], "|", [x["text"] for x in mte.hygiene(f(bars))["findings"]][:1])
```

Expected: `NO_LOOKAHEAD_FOUND` for the first function and `LOOKAHEAD` for the other two. The second part shows what the test of the finished table alone can see: it is weaker and can miss a leak.

## 5. Hidden forced seller vs permanent repricing (under 1 second)

```python
import numpy as np, market_theory_engine as mte
from market_theory_engine.panel import unwind

rng = np.random.default_rng(101)
hist = rng.normal(0.0, 1.0, size=(40 * 6, 120))
block = rng.normal(0.0, 1.0, size=(20 * 6, 120))
w = rng.normal(0.0, 0.45, size=120)

# Permanent repricing (no rebound) vs rebounding forced unwind
block_reprice = block.copy()
block_reprice[24:36] += w[None, :]

block_unwind = block.copy()
g = unwind._flow_profile(2, 0.65, 10.0, "exp", False, 48, 6)
block_unwind[24:72] += np.outer(g, w)

r_unw = mte.scan_panel(block_unwind, max_days=4, hours_per_day=6, reversion_filter=True, history_panel=hist)
r_rep = mte.scan_panel(block_reprice, max_days=4, hours_per_day=6, reversion_filter=True, history_panel=hist)
print("unwind detected:", r_unw["detected"], "reprice detected:", r_rep["detected"])
# Expected: unwind detected: True reprice detected: False
```

## 6. Your own data & fresh-holdout tradeable check

```bash
mte check my_bars.parquet --days 180 --date --report
mte check my_bars.parquet --days 180 --cost-bp 10 --holdout-days 30
```

With `--holdout-days 30`, the scan never sees the final 30 days, and cost-adjusted edge is evaluated strictly on that unseen holdout.

Check again next month with `--holdout-days 60`, so that the test keeps its first day. The report then says `checked 2 times`. With `--plan-years 3` the limit for TRADEABLE is stricter from the start.
