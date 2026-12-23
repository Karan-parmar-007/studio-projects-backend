"""Request and response shapes for Solar Inspection."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LimitsOut(BaseModel):
    upload_max_mb: int
    uploads_per_day: int
    upload_ttl_hours: int
    delta_t_min: float
    delta_t_high: float


class StatusOut(BaseModel):
    enabled: bool
    signed_in: bool
    model_online: bool
    model_status: str
    queue_length: int
    can_upload: bool
    limits: LimitsOut


class SiteOut(BaseModel):
    slug: str
    name: str
    epsg: int
    utm_zone: str
    simulated: bool
    boundary: dict[str, Any]


class MissionOut(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    site_id: str
    kind: str
    name: str
    status: str
    stage: str
    progress: int
    error: str | None = None
    model: dict[str, Any] = Field(default_factory=dict)
    stats: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, Any] = Field(default_factory=dict)
    flown_at: str | None = None
    created_at: str | None = None
    expires_at: str | None = None


class SearchOut(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[dict[str, Any]]
    count: int
    truncated: bool
    query_ms: float


class ExplainPlan(BaseModel):
    execution_ms: float | None = None
    node_types: list[str]


class ExplainOut(BaseModel):
    indexed: ExplainPlan
    without_index: ExplainPlan
