"""
Grid state routes — current grid topology and state endpoints.

Imports of pandapower-dependent modules are lazy to allow the server
to start even if scipy/pandapower has DLL issues on this system.
"""

from fastapi import APIRouter, HTTPException
from typing import List
from copy import deepcopy

from api.schemas import GridStateResponse, TopologyResponse, HouseholdResponse
from market.active_trades import get_active_marketplace_trades

router = APIRouter(prefix="/grid", tags=["Grid"])


def _get_grid_modules():
    """Lazy import of pandapower-dependent modules."""
    try:
        from core.feeder_setup import create_ieee13_feeder, get_topology_for_visualization
        from core.run_powerflow import (
            solve_power_flow,
            solve_with_trades_applied,
            get_grid_state_snapshot,
        )
        from core.attach_profiles import (
            attach_profiles_to_network,
            generate_synthetic_profiles,
            get_households_summary,
            load_real_profiles,
        )
        from market.simulation_loop import get_simulation
        return {
            "create_feeder": create_ieee13_feeder,
            "get_topology": get_topology_for_visualization,
            "solve_pf": solve_power_flow,
            "solve_with_trades": solve_with_trades_applied,
            "get_snapshot": get_grid_state_snapshot,
            "attach_profiles": attach_profiles_to_network,
            "generate_profiles": generate_synthetic_profiles,
            "load_profiles": load_real_profiles,
            "get_households": get_households_summary,
            "get_simulation": get_simulation,
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Grid modules unavailable (pandapower/scipy issue): {e}"
        )


@router.get("/topology")
async def get_topology():
    """Get the static grid topology for visualization."""
    mods = _get_grid_modules()
    net = mods["create_feeder"]()
    topo = mods["get_topology"](net)
    return topo


@router.get("/state", response_model=GridStateResponse)
async def get_grid_state():
    """Get a current grid snapshot and the household profile state behind it."""
    mods = _get_grid_modules()
    active_trades = await get_active_marketplace_trades()
    sim = mods["get_simulation"]()
    if sim is not None:
        cached_state = getattr(sim, "last_grid_state", None)
        if cached_state is not None and getattr(sim, "is_running", False):
            return {
                **cached_state,
                "household_states": sim.household_states,
                "profile_source": sim.data_source,
                "simulation_timestep": sim.last_grid_timestep,
                "step_time_ms": getattr(sim, "last_step_time_ms", None),
                "gate_stats": getattr(sim, "last_gate_stats", None),
                "aggregate_stats": getattr(sim, "last_aggregate_stats", None),
            }
        if cached_state is not None:
            net = deepcopy(sim.net)
            profiles = sim.profiles
            profile_source = sim.data_source
            household_states = sim.household_states
            timestep_idx = sim.last_grid_timestep
        else:
            net = mods["create_feeder"]()
            profiles = sim.profiles
            profile_source = sim.data_source
            timestep_idx = min(
                sim.current_timestep,
                max(0, profiles["timestamp"].nunique() - 1),
            )
            household_states = mods["attach_profiles"](net, profiles, timestep_idx)
    else:
        net = mods["create_feeder"]()
        profiles = mods["load_profiles"]()
        if profiles is None:
            profiles = mods["generate_profiles"]()
            profile_source = "synthetic"
        else:
            profile_source = "pecan_street_real"
        timestep_idx = 0
        household_states = mods["attach_profiles"](net, profiles, timestep_idx)

    pf_result = (
        mods["solve_with_trades"](net, active_trades)
        if active_trades
        else mods["solve_pf"](net)
    )
    snapshot = mods["get_snapshot"](net, pf_result)
    if not pf_result.converged:
        snapshot["is_feasible"] = False
        snapshot.setdefault("buses", [])
        snapshot.setdefault("lines", [])
        snapshot.setdefault("error", "Power flow did not converge")
    return {
        **snapshot,
        "household_states": household_states,
        "profile_source": profile_source,
        "simulation_timestep": timestep_idx,
    }


@router.get("/households")
async def get_households():
    """Get the household-to-bus mapping summary."""
    mods = _get_grid_modules()
    return mods["get_households"]()
