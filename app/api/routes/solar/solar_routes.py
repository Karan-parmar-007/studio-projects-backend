"""Solar Inspection on the website. Demo and archive missions are public;
uploads need sign-in. Answers that are maps are GeoJSON FeatureCollections."""

from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from karan_sso.fastapi import OptionalIdentityDep

from app.api.deps import DbDep
from app.api.routes.solar import solar_service as service
from app.api.routes.solar.solar_schemas import ExplainOut, MissionOut, SearchOut, SiteOut, StatusOut
from app.auth.sso import IdentityDep
from app.db.garage import garage_client, open_stream

router = APIRouter(prefix="/solar", tags=["solar"])

MODULES_CACHE = {"Cache-Control": "public, max-age=3600"}
MEDIA_HEADERS = {"Cache-Control": "private, max-age=600", "X-Content-Type-Options": "nosniff"}


async def _stream_key(key: str, media_type: str | None = None, extra_headers: dict[str, str] | None = None):
    """Open Garage, then close the client after the stream ends (same as rag media)."""
    holder = garage_client()
    client = await holder.__aenter__()
    try:
        chunks, content_type, length = await open_stream(client, key)
    except BaseException:
        await holder.__aexit__(None, None, None)
        raise

    async def body():
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            await holder.__aexit__(None, None, None)

    headers = dict(MEDIA_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    if length:
        headers["Content-Length"] = str(length)
    return StreamingResponse(body(), media_type=media_type or content_type, headers=headers)


@router.get("/status", response_model=StatusOut)
async def status(identity: OptionalIdentityDep, db: DbDep):
    return await service.status(db, identity)


@router.get("/sites/{slug}", response_model=SiteOut)
async def site(slug: str, db: DbDep):
    return await service.get_site(db, slug)


@router.get("/sites/{slug}/modules")
async def modules(slug: str, db: DbDep):
    body = await service.site_modules(db, slug)
    return JSONResponse(body, headers=MODULES_CACHE)


@router.get("/missions", response_model=list[MissionOut])
async def missions(identity: OptionalIdentityDep, db: DbDep):
    return await service.list_missions(db, identity)


@router.get("/missions/{mission_id}", response_model=MissionOut)
async def mission(mission_id: uuid.UUID, identity: OptionalIdentityDep, db: DbDep):
    return await service.get_mission(db, mission_id, identity)


@router.get("/missions/{mission_id}/frames")
async def frames(mission_id: uuid.UUID, identity: OptionalIdentityDep, db: DbDep):
    return await service.mission_frames(db, mission_id, identity)


@router.get("/missions/{mission_id}/defects")
async def defects(
    mission_id: uuid.UUID,
    identity: OptionalIdentityDep,
    db: DbDep,
    severity: str | None = Query(default=None),
    label: str | None = Query(default=None),
):
    return await service.mission_defects(db, mission_id, identity, severity, label)


@router.get("/frames/search", response_model=SearchOut)
async def search_frames(
    identity: OptionalIdentityDep,
    db: DbDep,
    mission_id: uuid.UUID = Query(...),
    bbox: str | None = Query(default=None),
    near: str | None = Query(default=None),
    radius_m: float | None = Query(default=None),
    limit: int | None = Query(default=None),
):
    return await service.search_frames(db, identity, mission_id, bbox, near, radius_m, limit)


@router.get("/frames/search/explain", response_model=ExplainOut)
async def explain_search(
    db: DbDep,
    mission_id: uuid.UUID = Query(...),
    bbox: str = Query(...),
):
    return await service.explain_search(db, mission_id, bbox)


@router.get("/media/defects/{defect_id}")
async def defect_media(defect_id: int, identity: OptionalIdentityDep, db: DbDep):
    key = await service.defect_media_key(db, defect_id, identity)
    return await _stream_key(key)


@router.get("/media/{frame_id}/{kind}")
async def frame_media(
    frame_id: uuid.UUID,
    kind: Literal["rgb", "thermal", "fused"],
    identity: OptionalIdentityDep,
    db: DbDep,
):
    key = await service.frame_media_key(db, frame_id, kind, identity)
    return await _stream_key(key)


@router.get("/sample")
async def sample():
    return await _stream_key(
        service.SAMPLE_KEY,
        media_type="application/zip",
        extra_headers={
            "Content-Disposition": 'attachment; filename="sample.zip"',
            "Cache-Control": "public, max-age=300",
        },
    )


@router.post("/missions", response_model=MissionOut, status_code=202)
async def upload(user: IdentityDep, db: DbDep, file: UploadFile = File(...)):
    return await service.upload(db, user, file)


@router.delete("/missions/{mission_id}", status_code=204)
async def delete_mission(mission_id: uuid.UUID, user: IdentityDep, db: DbDep):
    await service.delete_mission(db, mission_id, user)
