"""The 50% cut stays in the search and the proof; printed profit and tradeable() use the move as it was."""
import numpy as np

from market_theory_engine import view
from market_theory_engine.discovery import exact


class P:                                   # the two parts of a panel that these functions read
    r = np.zeros((50, 1))
    exo: dict = {}


def test_printed_profit_uses_the_true_move_and_counts_such_trades():
    p = P()
    p.r = np.zeros((50, 1))
    p.r[10, 0], p.r[20, 0], p.r[30, 0] = -8000.0, 4999.0, 9000.0
    assert exact.outright_returns(p)[[10, 30], 0].tolist() == [-8000.0, 9000.0]
    start = np.array([8, 10, 11, 20, 29])
    i = np.zeros(5, dtype=int)
    assert exact.big_move_trades(p, i, start, 2) == 2          # bars [8,10) no, [10,12) yes, [11,13) no, [20,22) no, [29,31) yes
    assert exact.big_move_trades(p, i, start, 3) == 3


def test_a_bar_without_a_price_is_zero():
    p = P()
    p.r = np.full((5, 1), np.nan)
    assert not exact.outright_returns(p).any()


def test_the_warning_is_printed_only_when_there_is_such_a_trade():
    row = dict(bp_unseen=12.0, bp_any_time=None, trades_unseen=40, gain_bits_unseen=None)
    assert "WARNING" not in view.unseen(row)
    assert "3 of these trades hold a move above 50%" in view.unseen({**row, "big_move_trades": 3})


def test_the_reports_and_the_tradeable_line_show_the_warning():
    from market_theory_engine import report
    from market_theory_engine.tradeable import _SAME_WINDOW_KEYS

    q = {"trades": 40, "bp_per_trade": 12.0, "big_move_trades": 3}
    item = {"family": "EXACT-CLOCK", "p": 0.001, "G": 9.0, "S": 9.0, "economics": {"confirm": q}}
    res = {"accepted": [item]}
    trade = [{"computable": True, "verdict": "TRADEABLE", "net_bp": 9.0, "interval_bp": [1.0, 17.0], "n_firings": 40, "break_even_bp": 12.0, "big_move_trades": 2}]
    row = report._mechanism_rows(res, trade=trade)[0]
    assert "40 (WARNING: 3 hold a move above 50%" in row["trades"]
    assert "WARNING: 2 of these trades" in row["tradeable"]
    del q["big_move_trades"]
    assert report._mechanism_rows(res)[0]["trades"] == "40"
    assert "big_move_trades" in _SAME_WINDOW_KEYS          # the count goes with the profit that it explains
