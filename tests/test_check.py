"""mte check, the verdict card and the MCP tools (no network: Binance downloads are faked)."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from market_theory_engine import api, check, cli


def _zip(text):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("k.csv", text)
    return buf.getvalue()


def _kline_rows(start, n, unit="ms", header=False):
    ts = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    mult = 1000 if unit == "us" else 1
    rows = ["open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,"
            "taker_buy_quote_volume,ignore"] if header else []
    for i, t in enumerate(ts):
        ms = int(t.value // 10**6) * mult
        rows.append(f"{ms},100,101,99,{100 + i * 0.01:.2f},10,{ms + 299999},1000,5,6,600,0")
    return "\n".join(rows) + "\n"


def test_fetch_binance_reads_futures_and_spot_files(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "CACHE", tmp_path)
    files = {"futures/um/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2023-01": _kline_rows("2023-01-01", 50, header=True),
             "spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2025-02": _kline_rows("2025-02-01", 50, unit="us")}

    def fake_download(url, dest):
        key = url.split("data.binance.vision/data/")[1].rsplit(".zip", 1)[0]
        if key not in files:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_zip(files[key]))
        return True

    monkeypatch.setattr(check, "_download", fake_download)
    fu = check.fetch_binance("btcusdt", "2023-01-01", "2023-02-01", "um")
    assert list(fu.columns) == ["ts", "close", "flow", "volume"]
    assert len(fu) == 50 and fu["ts"].iloc[0] == pd.Timestamp("2023-01-01", tz="UTC")
    assert np.allclose(fu["flow"], 0.2)                    # (2 x 6 - 10) / 10
    sp = check.fetch_binance("BTCUSDT", "2025-02-01", "2025-03-01", "spot")
    assert sp["ts"].iloc[0] == pd.Timestamp("2025-02-01", tz="UTC")   # microsecond timestamps
    with pytest.raises(ValueError):
        check.fetch_binance("NOPEUSDT", "2023-01-01", "2023-02-01", "um")


def test_plain_sentences_for_clock_patterns():
    assert check.plain({"family": "CLOCK-LOC", "actor": ["Wkday@14:00", "PRICE+", 1]}) == \
        "Weekdays at 14:00 UTC: price tends to rise over the next 5-minute bar"
    assert check.plain({"family": "CLOCK-LOC", "actor": ["DAILY_NY_09:35", "REVERSAL", 2]}).startswith(
        "Every day at 09:35 New York time: the move before it tends to reverse over the next 2 five-minute bars")
    ret = check.plain({"family": "CLOCK-RET", "program": {"slot": "23:45", "T": 288, "kernel": "FLOW", "mode": "in",
                                                           "w": 1}})
    assert "last 24 hours" in ret and ret.startswith("Every day at 23:45 UTC: order flow")
    sig = check.plain({"family": "CLOCK-SIGNED", "program": {"slot": "10:00", "kernel": "PRICE", "source": "FLOW",
                                                              "k": 2, "w": 12, "decay": "flat", "days": "Mon-Fri",
                                                              "target": "r"}})
    assert sig.startswith("Weekdays at 10:00 UTC: price follows the direction of the order flow in the first 10 minutes")


def _res(accepted, **extra):
    r = {"engine_version": api.__version__, "world_meta": {"start": "2023-01-01", "end": "2023-03-31", "days": 90,
                                                           "n_bars": 25920},
         "search_end": "2023-03-01 00:00:00+00:00", "accepted": accepted}
    r.update(extra)
    return r


def test_verdicts_and_summary_carry_the_scans_own_numbers():
    res = _res([{"family": "CLOCK-LOC", "actor": ["Wkday@14:00", "PRICE+", 1], "S": 31.5, "p_first_step_null": 0.0025},
                {"family": "CLOCK-SIGNED", "program": {"slot": "23:45", "kernel": "PRICE", "source": "RET", "k": -288,
                                                       "w": 4, "decay": "exp", "days": "all", "target": "f"},
                 "G": 6.3, "p": None}],
               S2_confirm={"candidates": [{"family": "CLOCK-LOC", "kept": True, "G_confirm": 41.5, "p_confirm": 0.001}]},
               families={"CLOCK-SIGNED": {"alpha_family": 0.000208, "G_halves": [2.5, 10.7]}})
    v = check.verdicts(res)
    assert v[0]["p_null_text"] == "= 0.0025" and v[0]["gain_bits_unseen"] == 41.5
    assert v[1]["p_null_text"] == "< 0.00021" and abs(v[1]["gain_bits_unseen"] - 13.2) < 1e-9
    text = check.summary("TEST", res)
    assert "PASSED (2)" in text and "scrambled-copy p < 0.00021" in text and "unseen-part gain 41.5 bits" in text
    none = check.summary("TEST", _res([]))
    assert "NOT SHOWN" in none and "not proof" in none


def test_verdict_card_draws_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    from market_theory_engine.card import verdict_card
    ts = pd.date_range("2023-01-01", periods=90 * 288, freq="5min", tz="UTC")
    frame = pd.DataFrame({"ts": ts, "close": 100 + np.cumsum(np.random.default_rng(0).normal(0, 0.05, len(ts)))})
    for acc in ([], [{"family": "CLOCK-LOC", "actor": ["Wkday@14:00", "PRICE+", 1], "S": 31.5,
                      "p_first_step_null": 0.0025}]):
        p = verdict_card("TEST_um", frame, _res(acc), tmp_path / f"card{len(acc)}.png")
        assert p.exists() and p.stat().st_size > 20_000


def test_cli_check_reports_bad_input(tmp_path, capsys):
    assert cli.main(["check", str(tmp_path / "missing.parquet")]) == 2
    assert "mte check" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        cli.main(["check", "--help"])
    assert e.value.code == 0


def test_mcp_tools_without_the_mcp_package():
    from market_theory_engine import mcp_server
    assert [f.__name__ for f in mcp_server.TOOLS] == ["mte_check", "mte_check_file", "mte_forecast", "mte_scorecard"]
    assert "30 of 72" in mcp_server.mte_scorecard()           # the scorecard keeps its losses
    assert "must be" in mcp_server.mte_check("BTCUSDT", "2023-01-01", "2023-01-20")   # too short: no download


def test_mcp_server_builds_when_mcp_is_installed():
    pytest.importorskip("mcp")
    from market_theory_engine import mcp_server
    assert mcp_server.build_server() is not None
