# Check MTE yourself

These checks run the engine on data you can generate or own. They do not re-run the 15 benchmark comparisons:
those were run by the author, and their data and scripts are not public yet. If you run a check, please open an
issue titled "Reproduction: <check> - pass / mismatch" with your output, Python version, OS and run time. A
mismatch is as useful as a pass.

## 1. Install and forecast (2 minutes)

```bash
pip install "market-theory-engine==1.2.3"
python -c "import market_theory_engine as m; print(m.__version__)"     # 1.2.3
```

Download `examples/quickstart.py` from the repository and run `python quickstart.py`. It builds 90 days of
synthetic 5-minute bars and prints the first rows of the past-only forecast (`mu_bp`, `sigma_bp`, `dof`,
`var_bp2`). Pass: it runs and prints finite numbers. The first run compiles a few functions (Numba), which takes a
few seconds.

## 2. A planted pattern is found (about 10 minutes of computing)

```python
import numpy as np, pandas as pd, market_theory_engine as mte

def bars(days=150, seed=7, effect=0.02):
    rng = np.random.default_rng(seed)
    n = days * 288
    ts = pd.date_range("2023-01-02", periods=n, freq="5min", tz="UTC")
    ret = rng.standard_t(5, size=n) * 0.0015
    ret = ret + ((ts.hour == 14) & (ts.minute == 0) & (ts.dayofweek < 5)) * effect
    return pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(ret)), "ret": ret,
                         "flow": rng.uniform(-1, 1, n), "volume": rng.uniform(1e3, 5e3, n), "oi": np.nan})

res = mte.scan(bars(), days=150)
for item in res["accepted"]:
    print(mte.describe(item))
```

Expected (author's run on 1.2.2, which has the same engine code as 1.2.3; 591 s on one desktop CPU): one accepted pattern,
`clock Wkday@14:00: PRICE+ over 1 bar after the tick (return)`, null p = 0.0025 (none of 400 scrambled copies
reached its score), kept on the unseen last third. Pass: one accepted pattern at weekday 14:00 UTC.

## 3. Pure noise: nothing is claimed (under a minute)

Run the same code with `effect=0` and `days=90`. Expected: `res["accepted"]` is empty. One seed is a spot check,
not a false-claim rate (the benchmark used 500 pure-noise datasets: 0 claims). If you find a seed where pure noise
gives an accepted pattern, report it with the seed.

## 4. Your own data

Columns: `ts` (UTC), `close`; optional `flow`, `volume`, `oi`. At least 60 days of 5-minute bars, sorted, no
missing `close`.

```python
df = pd.read_parquet("my_bars.parquet")
fc = mte.forecast(df, days=90)
res = mte.scan(df, days=90)
```

Or in one command, which also prints the verdicts in plain English and draws the verdict card:

```bash
mte check my_bars.parquet --days 90
```

Report what was accepted (or that nothing was), the window and the run time. A pattern that passes means "unlikely
to be chance in this window, and it held on the unseen last third" - not that it will continue.
