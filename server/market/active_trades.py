"""Queries for accepted marketplace trades that are still within contract."""

import math
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Union

from ledger.database import mongodb
from market.energy_contract import DEFAULT_CONTRACT_DURATION_HOURS

MAX_CONTRACT_HOURS = 24


async def get_active_marketplace_trades(
    now: Optional[datetime] = None,
) -> List[Dict[str, Union[int, float]]]:
    """Load unexpired, executed marketplace trades from the persistent ledger."""
    if mongodb.db is None:
        return []

    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    cursor = mongodb.trades.find(
        {
            "buyer_user_id": {"$exists": True},
            "seller_user_id": {"$exists": True},
            "status": {"$in": ["executed", "partial_fill"]},
            "timestamp": {
                "$gte": current_time - timedelta(hours=MAX_CONTRACT_HOURS),
            },
        },
        {
            "seller_bus": 1,
            "buyer_bus": 1,
            "amount_kwh": 1,
            "duration_hours": 1,
            "timestamp": 1,
        },
    )
    records = await cursor.to_list(length=None)

    active_trades = []
    for record in records:
        timestamp = record.get("timestamp")
        amount_kwh = record.get("amount_kwh")
        duration_hours = record.get(
            "duration_hours",
            DEFAULT_CONTRACT_DURATION_HOURS,
        )
        seller_bus = record.get("seller_bus")
        buyer_bus = record.get("buyer_bus")

        if not isinstance(timestamp, datetime):
            continue
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        numeric_values = (amount_kwh, duration_hours, seller_bus, buyer_bus)
        if not all(isinstance(value, (int, float)) for value in numeric_values):
            continue
        if not all(math.isfinite(value) for value in numeric_values):
            continue
        if (
            timestamp > current_time
            or amount_kwh <= 0
            or duration_hours <= 0
            or duration_hours > MAX_CONTRACT_HOURS
        ):
            continue
        if timestamp + timedelta(hours=duration_hours) <= current_time:
            continue

        active_trades.append({
            "seller_bus": int(seller_bus),
            "buyer_bus": int(buyer_bus),
            "amount_kwh": float(amount_kwh),
            "duration_hours": float(duration_hours),
        })

    return active_trades
