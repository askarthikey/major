import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from market import active_trades


class FakeCursor:
    def __init__(self, records):
        self.records = records

    async def to_list(self, length=None):
        return self.records


class FakeTradesCollection:
    def __init__(self, records):
        self.records = records

    def find(self, query, projection):
        return FakeCursor(self.records)


def test_active_trade_query_keeps_unexpired_marketplace_contracts(monkeypatch):
    now = datetime(2026, 11, 28, 12, tzinfo=timezone.utc)
    records = [
        {
            "timestamp": now - timedelta(minutes=30),
            "amount_kwh": 0.75,
            "seller_bus": 2,
            "buyer_bus": 7,
        },
        {
            "timestamp": now - timedelta(hours=2),
            "duration_hours": 1,
            "amount_kwh": 1.0,
            "seller_bus": 5,
            "buyer_bus": 9,
        },
    ]
    monkeypatch.setattr(
        active_trades,
        "mongodb",
        SimpleNamespace(
            db=object(),
            trades=FakeTradesCollection(records),
        ),
    )

    result = asyncio.run(active_trades.get_active_marketplace_trades(now))

    assert result == [{
        "seller_bus": 2,
        "buyer_bus": 7,
        "amount_kwh": 0.75,
        "duration_hours": 1.0,
    }]


def test_active_trade_query_returns_empty_when_database_is_not_connected(monkeypatch):
    monkeypatch.setattr(active_trades, "mongodb", SimpleNamespace(db=None))

    assert asyncio.run(active_trades.get_active_marketplace_trades()) == []
