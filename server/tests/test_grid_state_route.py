import asyncio
import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api.routes import grid_state


def test_grid_state_uses_profiles_when_simulation_has_no_snapshot(monkeypatch):
    profiles = pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-01")]})
    simulation = SimpleNamespace(
        profiles=profiles,
        current_timestep=0,
        data_source="synthetic",
        household_states={},
    )
    power_flow = SimpleNamespace(converged=True)
    modules = {
        "get_simulation": lambda: simulation,
        "create_feeder": lambda: "network",
        "attach_profiles": lambda net, data, timestep: {
            "HH_01": {"bus_id": 2, "surplus_kw": 1.5},
        },
        "solve_pf": lambda net: power_flow,
        "get_snapshot": lambda net, result: {
            "converged": True,
            "is_feasible": True,
            "buses": [],
            "lines": [],
        },
    }
    monkeypatch.setattr(grid_state, "_get_grid_modules", lambda: modules)

    response = asyncio.run(grid_state.get_grid_state())

    assert response["household_states"]["HH_01"]["surplus_kw"] == 1.5
    assert response["profile_source"] == "synthetic"
    assert response["simulation_timestep"] == 0


def test_grid_state_returns_last_simulation_snapshot(monkeypatch):
    simulation = SimpleNamespace(
        last_grid_state={"converged": True, "buses": [], "lines": []},
        last_grid_timestep=3,
        household_states={"HH_01": {"bus_id": 2, "surplus_kw": 2.0}},
        data_source="synthetic",
        is_running=True,
    )
    monkeypatch.setattr(
        grid_state,
        "_get_grid_modules",
        lambda: {"get_simulation": lambda: simulation},
    )

    response = asyncio.run(grid_state.get_grid_state())

    assert response["simulation_timestep"] == 3
    assert response["household_states"]["HH_01"]["surplus_kw"] == 2.0


def test_grid_state_uses_synthetic_profiles_when_real_profiles_are_unavailable(monkeypatch):
    profile_data = object()
    power_flow = SimpleNamespace(converged=True)
    modules = {
        "get_simulation": lambda: None,
        "create_feeder": lambda: "network",
        "load_profiles": lambda: None,
        "generate_profiles": lambda: profile_data,
        "attach_profiles": lambda net, data, timestep: {"HH_01": {"bus_id": 2}},
        "solve_pf": lambda net: power_flow,
        "get_snapshot": lambda net, result: {
            "converged": True,
            "is_feasible": True,
            "buses": [],
            "lines": [],
        },
    }
    monkeypatch.setattr(grid_state, "_get_grid_modules", lambda: modules)

    response = asyncio.run(grid_state.get_grid_state())

    assert response["profile_source"] == "synthetic"
    assert response["household_states"]["HH_01"]["bus_id"] == 2


def test_grid_state_applies_active_accepted_trades(monkeypatch):
    profile_data = object()
    power_flow = SimpleNamespace(converged=True)
    active_trades = [{"seller_bus": 2, "buyer_bus": 7, "amount_kwh": 0.75}]
    calls = []

    async def get_active_trades():
        return active_trades

    def solve_with_trades(net, trades):
        calls.append((net, trades))
        return power_flow

    modules = {
        "get_simulation": lambda: None,
        "create_feeder": lambda: "network",
        "load_profiles": lambda: None,
        "generate_profiles": lambda: profile_data,
        "attach_profiles": lambda net, data, timestep: {"HH_01": {"bus_id": 2}},
        "solve_with_trades": solve_with_trades,
        "solve_pf": lambda net: pytest.fail("baseline-only solve should not be used"),
        "get_snapshot": lambda net, result: {
            "converged": True,
            "is_feasible": True,
            "buses": [],
            "lines": [],
        },
    }
    monkeypatch.setattr(grid_state, "_get_grid_modules", lambda: modules)
    monkeypatch.setattr(grid_state, "get_active_marketplace_trades", get_active_trades)

    response = asyncio.run(grid_state.get_grid_state())

    assert calls == [("network", active_trades)]
    assert response["profile_source"] == "synthetic"
