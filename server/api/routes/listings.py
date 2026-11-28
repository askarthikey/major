"""
Listings routes — seller's energy listings (asks).

A listing represents a seller's offer to sell surplus solar energy at a given price.
"""

import uuid
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, status, Depends
from pydantic import BaseModel, Field
from typing import Optional

from ledger.database import mongodb
from api.auth import require_role
from market.energy_contract import (
    DEFAULT_CONTRACT_DURATION_HOURS,
    EnergyContract,
    contract_from_kwh,
)
from api.routes.websocket import broadcast_message

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/listings", tags=["Listings"])


# --- Schemas ---

class CreateListingRequest(BaseModel):
    amount_kwh_available: float = Field(gt=0, le=1000)
    asking_price_per_kwh: float = Field(gt=0, le=100)


class UpdateListingRequest(BaseModel):
    amount_kwh_available: Optional[float] = Field(default=None, gt=0, le=1000)
    asking_price_per_kwh: Optional[float] = Field(default=None, gt=0, le=100)
    status: Optional[str] = Field(default=None, pattern="^(open|closed)$")


def _normalize_listing_contract(listing: dict) -> dict:
    """Expose legacy listings as one-hour energy contracts."""
    amount_kwh = listing.get("amount_kwh_available")
    if amount_kwh is None:
        amount_kwh = listing.get("power_kw", 0) * listing.get("duration_hours", 1)
    contract = contract_from_kwh(float(amount_kwh), DEFAULT_CONTRACT_DURATION_HOURS)
    listing.update({
        "amount_kwh_available": contract.energy_kwh,
        "power_kw": contract.power_kw,
        "duration_hours": contract.duration_hours,
        "units_available": contract.units,
        "unit_size_wh": 10,
    })
    return listing


async def _listing_feasibility_preview(contract: EnergyContract, seller_bus: int) -> dict:
    """Estimate safe delivery for every registered buyer without reserving capacity."""
    buyers = await mongodb.db["users"].find(
        {"role": "buyer", "bus_id": {"$ne": None}},
        {"bus_id": 1, "_id": 0},
    ).to_list(length=100)
    if not buyers:
        return {"status": "awaiting_buyer_route", "capacity_reserved": False}

    from market.standalone_checker import get_gnn_checker
    checker = get_gnn_checker()
    routes = []
    for buyer in buyers:
        result = checker.check_feasibility(
            seller_bus=seller_bus,
            buyer_bus=buyer["bus_id"],
            amount_kwh=contract.energy_kwh,
        )
        max_kwh = contract.energy_kwh if result["is_feasible"] else (
            checker.find_max_feasible_amount(
                seller_bus=seller_bus,
                buyer_bus=buyer["bus_id"],
                max_amount_kwh=contract.energy_kwh,
            ) or 0
        )
        routes.append({
            "buyer_bus": buyer["bus_id"],
            "feasible": max_kwh > 0,
            "max_kwh": round(max_kwh, 6),
            "confidence": result.get("confidence", 0),
        })

    safe_kwh = min(route["max_kwh"] for route in routes)
    safe_contract = contract_from_kwh(safe_kwh, contract.duration_hours) if safe_kwh > 0 else None
    return {
        "status": "feasible" if safe_contract else "infeasible",
        "feasible": safe_contract.as_dict() if safe_contract else None,
        "routes": routes,
        "capacity_reserved": False,
    }


# --- Routes ---

@router.get("")
async def get_listings(
    status_filter: Optional[str] = None,
    bus_id: Optional[int] = None,
):
    """Get all open listings (buyers browsing available energy)."""
    query = {}
    if status_filter:
        query["status"] = status_filter
    else:
        query["status"] = "open"  # Default: show only open listings

    if bus_id is not None:
        query["bus_id"] = bus_id

    cursor = mongodb.db["listings"].find(
        query, {"_id": 0}
    ).sort("created_at", -1)

    listings = await cursor.to_list(length=100)

    # Enrich with seller name
    for listing in listings:
        _normalize_listing_contract(listing)
        seller = await mongodb.db["users"].find_one(
            {"_id": listing["seller_user_id"]},
            {"name": 1}
        )
        listing["seller_name"] = seller["name"] if seller else "Unknown"

    return listings


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_listing(
    request: CreateListingRequest,
    user: dict = Depends(require_role("seller")),
):
    """Create a new energy listing (seller only)."""

    # Check if seller already has an open listing
    existing = await mongodb.db["listings"].find_one({
        "seller_user_id": user["id"],
        "status": "open",
    })
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You already have an open listing. Update or close it before creating a new one.",
        )

    contract = contract_from_kwh(
        request.amount_kwh_available,
        DEFAULT_CONTRACT_DURATION_HOURS,
    )

    preview = await _listing_feasibility_preview(contract, user["bus_id"])

    listing_id = str(uuid.uuid4())[:12]
    listing_doc = {
        "listing_id": listing_id,
        "seller_user_id": user["id"],
        "bus_id": user["bus_id"],
        "amount_kwh_available": contract.energy_kwh,
        "power_kw": contract.power_kw,
        "duration_hours": contract.duration_hours,
        "units_available": contract.units,
        "unit_size_wh": 10,
        "feasibility_preview": preview,
        "asking_price_per_kwh": request.asking_price_per_kwh,
        "status": "open",
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }

    await mongodb.db["listings"].insert_one(listing_doc)
    listing_doc.pop("_id", None)

    await broadcast_message({
        "type": "listing_updated",
        "data": {"listing_id": listing_id, "bus_id": user["bus_id"], "status": "open"},
    })
    logger.info(f"Listing created: {listing_id} by {user['name']} (bus {user['bus_id']})")
    return listing_doc


@router.patch("/{listing_id}")
async def update_listing(
    listing_id: str,
    request: UpdateListingRequest,
    user: dict = Depends(require_role("seller")),
):
    """Update a listing's price, amount, or status (seller only)."""

    listing = await mongodb.db["listings"].find_one({"listing_id": listing_id})
    if not listing:
        raise HTTPException(status_code=404, detail="Listing not found")

    if listing["seller_user_id"] != user["id"]:
        raise HTTPException(status_code=403, detail="You can only update your own listings")

    update_fields = {"updated_at": datetime.now(timezone.utc)}
    amount_kwh = (
        request.amount_kwh_available
        if request.amount_kwh_available is not None
        else listing["amount_kwh_available"]
    )
    contract = contract_from_kwh(amount_kwh, DEFAULT_CONTRACT_DURATION_HOURS)
    update_fields.update({
        "amount_kwh_available": contract.energy_kwh,
        "power_kw": contract.power_kw,
        "duration_hours": contract.duration_hours,
        "units_available": contract.units,
        "unit_size_wh": 10,
    })
    if request.asking_price_per_kwh is not None:
        update_fields["asking_price_per_kwh"] = request.asking_price_per_kwh
    if request.status is not None:
        update_fields["status"] = request.status

    if request.amount_kwh_available is not None:
        update_fields["feasibility_preview"] = await _listing_feasibility_preview(
            contract,
            user["bus_id"],
        )

    await mongodb.db["listings"].update_one(
        {"listing_id": listing_id},
        {"$set": update_fields},
    )

    updated = await mongodb.db["listings"].find_one(
        {"listing_id": listing_id}, {"_id": 0}
    )
    _normalize_listing_contract(updated)

    await broadcast_message({
        "type": "listing_updated",
        "data": {
            "listing_id": listing_id,
            "bus_id": user["bus_id"],
            "status": updated["status"],
        },
    })
    logger.info(f"Listing updated: {listing_id}")
    return updated


@router.get("/mine")
async def get_my_listings(user: dict = Depends(require_role("seller"))):
    """Get the current seller's own listings."""
    cursor = mongodb.db["listings"].find(
        {"seller_user_id": user["id"]},
        {"_id": 0},
    ).sort("created_at", -1)

    listings = await cursor.to_list(length=50)
    return [_normalize_listing_contract(listing) for listing in listings]
