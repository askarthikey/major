import pytest
from pydantic import ValidationError

from api.routes.bids import FeasibilityPreviewRequest, PlaceBidRequest
from api.routes.listings import (
    CreateListingRequest,
    _normalize_listing_contract,
)


def test_listing_and_bid_requests_accept_energy_without_duration():
    listing = CreateListingRequest(
        amount_kwh_available=2.5,
        asking_price_per_kwh=4.0,
    )
    bid = PlaceBidRequest(
        listing_id="listing-1",
        requested_amount_kwh=1.5,
        offered_price_per_kwh=4.0,
    )
    preview = FeasibilityPreviewRequest(
        listing_id="listing-1",
        amount_kwh=1.5,
    )

    assert listing.amount_kwh_available == 2.5
    assert bid.requested_amount_kwh == 1.5
    assert preview.amount_kwh == 1.5
    assert "duration_hours" not in CreateListingRequest.model_fields
    assert "duration_hours" not in PlaceBidRequest.model_fields

    with pytest.raises(ValidationError):
        CreateListingRequest(power_kw=2.5, duration_hours=2, asking_price_per_kwh=4.0)


def test_legacy_listing_is_exposed_as_a_one_hour_energy_contract():
    listing = {
        "amount_kwh_available": 5.0,
        "power_kw": 2.5,
        "duration_hours": 2,
    }

    normalized = _normalize_listing_contract(listing)

    assert normalized["amount_kwh_available"] == 5.0
    assert normalized["power_kw"] == 5.0
    assert normalized["duration_hours"] == 1.0
