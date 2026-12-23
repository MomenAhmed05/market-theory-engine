"""The printed text: short, without code words, and with the right dates."""

import json

import numpy as np
import pandas as pd
import pytest

from market_theory_engine import api, check, cli, view


def _row(text, bits):
    return {"pattern": text, "gain_bits_unseen": bits}


def test_small_helpers():
    assert view.when("2024-01-01 00:00:00+00:00") == "2024-01-01" and view.when("2024-01-01 09:35:00+00:00") == "2024-01-01 09:35"
    assert view.when("2024-01-01 09:35") == "2024-01-01 09:35" and view.when(pd.Timestamp("2024-05-01", tz="UTC")) == "2024-05-01"
    assert view.small(0.0) == "< 1e-06" and view.small(0.0123) == "0.012" and view.small(None) == "-"
    assert [view.bar_name(x) for x in (5, 60, 240, 1440, None)] == ["5-minute", "1-hour", "4-hour", "daily", ""]
    got = view.distinct([_row("A", 1.0), _row("B", 2.0), _row("A", 5.0)])
    assert [(i, n) for i, _, n in got] == [(2, 2), (1, 1)]


def _weekdays(n, seed=0):
    r = np.random.default_rng(seed).standard_normal(n) * 0.01
    return pd.DataFrame({"ts": pd.date_range("2012-01-02", periods=n, freq="B", tz="UTC"), "close": 100 * np.exp(np.cumsum(r))})


@pytest.mark.parametrize("args,word", [
    (["check", "nope.csv"], "file not found: nope.csv"), (["check", "x.py"], "not a .csv, .tsv or .parquet file"), (["forecast", "nope.csv"], "file not found"),
    (["panel", "nope.npy"], "file not found"), (["date", "d.csv", "--findings", "nope.json"], "file not found: nope.json"),
    (["forecast", "d.csv", "--horizons", "a"], "whole numbers"), (["forecast", "d.csv", "--horizons", "0"], "each horizon must be"),
    (["forecast", "d.csv", "-o", "f.txt"], "must end in"), (["scan", "d.csv", "--families", "NOPE"], "unknown rule family 'NOPE'"),
    (["scan", "d.csv", "--days", "0"], "--days must be 1 or more"), (["scan", "d.csv", "-o", "."], "is a folder"), 
    (["scan", "empty.csv"], "the file is empty"), (["scan", "fake.parquet"], "not a readable parquet file"),
    (["check", "d.csv", "-o", "x.py"], "is a file; give a folder"), (["check", "d.csv", "--start", "2040-01-01"], "no rows between"),
    (["check", "BTCUSDT", "--start", "32-13-2025"], "is not a date"), (["check", "BTCUSDT", "--start", "2090-01-01", "--end", "2090-05-01"], "in the future"),
    (["check", "BTC-USD"], "for example BTCUSDT"), (["generate", "d.csv", "--n-bars", "-5"], "--n-bars must be"), (["generate", "flat.csv"], "the price never changes"),
    (["date", "d.csv", "--findings", "list.json"], "not a findings file"), (["date", "d.csv", "--alpha", "2"], "--alpha must be"),
    (["panel", "p1.npy"], "this one has 1 dimension"), (["panel", "nan.npy"], "has no numbers"),
    (["check", "d.csv", "--cost-bp", "-1"], "--cost-bp must be 0 or more")])
def test_wrong_input_gives_one_sentence(tmp_path, monkeypatch, capsys, args, word):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.py").write_text("", encoding="utf-8")
    _weekdays(300).to_csv("d.csv", index=False)
    _weekdays(300).assign(close=5.0).to_csv("flat.csv", index=False)
    (tmp_path / "empty.csv").write_text("", encoding="utf-8")
    (tmp_path / "fake.parquet").write_text("no table", encoding="utf-8")
    (tmp_path / "list.json").write_text("[1]", encoding="utf-8")
    np.save("p1.npy", np.ones(9))
    np.save("nan.npy", np.full((12, 5), np.nan))
    assert cli.main(args) == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith(f"mte {args[0]}: ") and word in err and "\n" not in err


def test_date_prints_text_and_saves_json(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _weekdays(600).to_csv("d.csv", index=False)
    assert cli.main(["date", "d.csv"]) == 0
    out = capsys.readouterr().out
    assert "PATTERNS" in out and "{" not in out and isinstance(json.loads((tmp_path / "d_dates.json").read_text(encoding="utf-8")), list)


def test_minute_bars_are_joined_to_five_minutes():
    n = 1440 * 3
    g = np.random.default_rng(1)
    ts = pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC")
    d = pd.DataFrame({"ts": ts, "close": 100 + np.cumsum(g.normal(size=n)) / 100, "volume": g.random(n) + 1, "flow": g.uniform(-1, 1, n), "x_a": np.arange(n)})
    f, meta = api.prepare_frame(d, days=None, enforce_min_days=False)
    assert len(f) == n // 5 and meta["bar_minutes"] == 5 and "1-minute bars are joined" in meta["notes"][0]
    k = d.iloc[5:10]
    assert f["close"][1] == k["close"].iloc[-1] and f["x_a"][1] == 9 and np.isclose(f["volume"][1], k["volume"].sum())
    assert np.isclose(f["flow"][1], (k["flow"] * k["volume"]).sum() / k["volume"].sum())


def test_closing_times_and_dates_for_a_file(tmp_path):
    df = _weekdays(500)
    late = df.assign(ts=df["ts"] + pd.Timedelta(seconds=86_399))
    f, meta = api.prepare_frame(late, days=None)
    assert "moved down to the 5-minute mark" in meta["notes"][0] and len(f) == 500
    df.to_csv(tmp_path / "d.csv", index=False)
    got = check.load(tmp_path / "d.csv", start="2012-06-01", end="2013-06-01")[0]
    assert str(got["ts"].iloc[0])[:10] >= "2012-06-01" and str(got["ts"].iloc[-1])[:10] < "2013-06-01"


def test_extra_text_column_is_left_out_and_text_cells_are_named():
    df = _weekdays(300).assign(x_note="hello")
    df["close"] = df["close"].astype(object)
    df.loc[7, "close"] = "broken"
    f, meta = api.prepare_frame(df, days=None)
    assert "x_note" not in f and np.isnan(f["close"][7]) and np.isclose(f["close"][8], float(df["close"][8]))
    assert any("'broken'" in x for x in meta["notes"]) and any("left out" in x and "x_note" in x for x in meta["notes"])


def test_mcp_tools_answer_with_a_sentence(tmp_path):
    from market_theory_engine import mcp_server as m

    assert m.mte_check_file(str(tmp_path / "no.csv")).startswith("mte_check_file: file not found") and "not a date" in m.mte_check("BTCUSDT", "x", "y")
    _weekdays(300).to_csv(tmp_path / "a.csv", index=False)
    assert "cost_bp must be 0 or more" in m.mte_check_file(str(tmp_path / "a.csv"), cost_bp=-1)


def test_generate_keeps_the_volume_column(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    g = np.random.default_rng(3)
    _weekdays(400).assign(volume=g.random(400) + 1, flow=g.uniform(-1, 1, 400)).rename(columns={"ts": "Date"}).to_csv("d.csv", index=False)
    assert cli.main(["generate", "d.csv", "-o", "s.csv"]) == 0 and "volume" in pd.read_csv("s.csv")


def test_last_complete_day_is_kept_for_longer_bars():
    for freq, per_day in (("5min", 288), ("15min", 96), ("1h", 24), ("4h", 6)):
        ts = pd.date_range("2025-01-01", periods=per_day * 70, freq=freq, tz="UTC")
        s = api.build_stream(pd.DataFrame({"ts": ts, "close": 100 + np.sin(np.arange(len(ts)))}))
        assert s.ts[-1].normalize() == ts[-1].normalize()


def test_long_table_says_which_days_are_used():
    notes = api.prepare(_weekdays(1500))[1]["notes"]
    assert any("the last 730 days are used" in x for x in notes)


def test_download_problems_give_one_sentence(tmp_path, monkeypatch):
    import urllib.error

    def off(*a, **k):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(check.urllib.request, "urlopen", off)
    monkeypatch.setattr(check.time, "sleep", lambda s: None)
    with pytest.raises(ValueError, match="no download from data.example.org: no network"):
        check._download("https://data.example.org/a.zip", tmp_path / "a.zip")
    bad = tmp_path / "b.zip"
    bad.write_bytes(b"half a file")
    with pytest.raises(ValueError, match="damaged and is deleted"):
        check._read_zip(bad)
    assert not bad.exists()


def test_report_names_the_limit_on_long_bars():
    text = lambda m: "\n".join(view.patterns({"accepted": [], "world_meta": {"bar_minutes": m}}))
    assert "misses most patterns" in text(1440) and "misses most patterns" in text(60) and "misses" not in text(5)
