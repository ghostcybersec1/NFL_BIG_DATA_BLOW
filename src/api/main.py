"""REST API for the distance study, tracking diagnostics, and position references."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from inference_pipeline.assess import assess, load_reference
from inference_pipeline.study import load_distance_study
from feature_pipeline.tracking_physics import audit_distance

app = FastAPI(title="NFL Combine to Field Evidence API", version="0.1.0")


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    time_ms: float = Field(ge=0)
    speed: float = Field(ge=0, le=30)


class AssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    position: str = Field(pattern="^(C|G|T)$")
    frames: list[Frame] = Field(min_length=20, max_length=500)


class TrackingFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    time_ms: float = Field(ge=0)
    x: float = Field(ge=0, le=120)
    y: float = Field(ge=0, le=54)
    speed: float = Field(ge=0, le=30, description="Recorded yards per second")
    dis: float = Field(ge=0)


class TrackingAuditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frames: list[TrackingFrame] = Field(min_length=20, max_length=500)


@app.get("/health")
def health():
    try:
        artifact = load_reference()
        study = load_distance_study()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Reference artifact unavailable: {exc}") from exc
    return {"status": "ok", "service_mode": artifact["service_mode"],
            "artifact_schema_version": artifact["schema_version"],
            "distance_study_schema_version": study["schema_version"]}


@app.get("/model-card")
def model_card():
    try:
        artifact = load_reference()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Reference artifact unavailable: {exc}") from exc
    return {"population": artifact["population"], "service_mode": artifact["service_mode"],
            "limitation": artifact["limitation"],
            "holdout_evaluation": artifact["holdout_evaluation"],
            "source_sha256": artifact["source_sha256"]}


@app.post("/assess")
def assess_drill(request: AssessmentRequest):
    try:
        return assess(request.position, [frame.model_dump() for frame in request.frames])
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422 if isinstance(exc, ValueError) else 503,
                            detail=str(exc)) from exc


@app.post("/tracking-audit")
def audit_tracking(request: TrackingAuditRequest):
    try:
        return audit_distance([frame.model_dump() for frame in request.frames])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/distance-study")
def distance_study():
    """Serve the notebook's aggregate, reproducible finding; no player rows."""
    try:
        return load_distance_study()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
