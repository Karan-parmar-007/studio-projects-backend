"""Solar API checks that run without a database (conftest overrides get_db)."""

from __future__ import annotations

import json
import uuid

from app.api.routes.solar import solar_service
from app.config import solar_settings
from app.core.errors import NotFoundError

MISSION = "00000000-0000-0000-0000-000000000001"


def test_inverted_bbox_is_422(anon_client):
    response = anon_client.get(
        "/api/studio/solar/frames/search",
        params={"mission_id": MISSION, "bbox": "72.0,28.0,71.0,27.0"},
    )
    assert response.status_code == 422


def test_out_of_range_bbox_is_422(anon_client):
    response = anon_client.get(
        "/api/studio/solar/frames/search",
        params={"mission_id": MISSION, "bbox": "200,27,201,28"},
    )
    assert response.status_code == 422


def test_upload_without_sign_in_is_rejected(anon_client):
    response = anon_client.post(
        "/api/studio/solar/missions",
        files={"file": ("mission.zip", b"PK\x03\x04", "application/zip")},
    )
    assert response.status_code == 401


def test_unknown_mission_is_404(anon_client, monkeypatch):
    async def missing(session, mission_id, identity):
        raise NotFoundError("That mission is not available")

    monkeypatch.setattr(solar_service, "get_mission", missing)
    response = anon_client.get(f"/api/studio/solar/missions/{uuid.uuid4()}")
    assert response.status_code == 404


def test_status_does_not_include_a_url(anon_client, monkeypatch):
    monkeypatch.setattr(solar_settings, "SOLAR_GATEWAY_URL", "http://solar-gateway.test:8003")

    class FakeResponse:
        status_code = 503

        def json(self):
            return {"vision": {"status": "ok", "model": "resnet18-solar", "sha": "abcd"}}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url):
            return FakeResponse()

    monkeypatch.setattr(solar_service.httpx, "AsyncClient", FakeClient)
    response = anon_client.get("/api/studio/solar/status")
    assert response.status_code == 200
    body = response.json()
    dumped = json.dumps(body)
    assert "http://" not in dumped
    assert "https://" not in dumped
    assert "solar-gateway.test" not in dumped
    assert "8003" not in dumped
    assert body["model_online"] is True
    assert "url" not in dumped.lower()
