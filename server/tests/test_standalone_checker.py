import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from market.standalone_checker import StandaloneGNNChecker


def test_model_unavailable_uses_physics_power_flow(monkeypatch):
    checker = StandaloneGNNChecker.__new__(StandaloneGNNChecker)
    checker.model_loaded = False
    monkeypatch.setattr(checker, "_build_physics_fallback_net", lambda: "network")
    calls = []

    def fake_solve(net, seller_bus, buyer_bus, amount_kw):
        calls.append((net, seller_bus, buyer_bus, amount_kw))
        baseline = SimpleNamespace(converged=True, is_feasible=True)
        trade = SimpleNamespace(
            converged=True,
            is_feasible=True,
            max_voltage_deviation=0.01,
            max_line_loading=70.0,
            voltage_violations=[],
            line_violations=[],
        )
        return baseline, trade

    monkeypatch.setattr("core.run_powerflow.solve_with_trade_applied", fake_solve)

    result = checker.check_feasibility(2, 7, 0.75)

    assert result["is_feasible"] is True
    assert result["check_method"] == "pandapower"
    assert calls == [("network", 2, 7, 0.75)]


def test_missing_physics_fallback_fails_closed(monkeypatch):
    checker = StandaloneGNNChecker.__new__(StandaloneGNNChecker)
    checker.model_loaded = False

    def unavailable():
        raise RuntimeError("power-flow dependencies unavailable")

    monkeypatch.setattr(checker, "_build_physics_fallback_net", unavailable)

    result = checker.check_feasibility(2, 7, 0.1)

    assert result["is_feasible"] is False
    assert result["check_method"] == "physics_fallback_unavailable"
    assert "power-flow dependencies unavailable" in result["reason"]


def test_grid_state_with_trades_uses_post_trade_power_flow(monkeypatch):
    checker = StandaloneGNNChecker.__new__(StandaloneGNNChecker)
    monkeypatch.setattr(checker, "_build_physics_fallback_net", lambda: "network")
    post_trade_result = object()
    calls = []

    def fake_solve(net, trades):
        calls.append((net, trades))
        return post_trade_result

    expected_state = {
        "converged": True,
        "lines": [{"line_id": 0, "loading_percent": 62.5}],
    }
    monkeypatch.setattr("core.run_powerflow.solve_with_trades_applied", fake_solve)
    monkeypatch.setattr(
        "core.run_powerflow.get_grid_state_snapshot",
        lambda net, result: expected_state if result is post_trade_result else None,
    )
    monkeypatch.setattr("market.simulation_loop.get_simulation", lambda: None)
    trades = [{"seller_bus": 2, "buyer_bus": 7, "amount_kwh": 0.75}]

    result = checker.get_grid_state_with_trades(trades)

    assert calls == [("network", trades)]
    assert result == expected_state
