"""REST API for mirror-drill quality, movement, and position references."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from inference_pipeline.assess import assess, load_reference

app = FastAPI(title="NFL Combine to Field Evidence API", version="0.1.0")


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    time_ms: float = Field(ge=0)
    speed: float = Field(ge=0, le=30)


class AssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    position: str = Field(pattern="^(C|G|T)$")
    frames: list[Frame] = Field(min_length=20, max_length=500)


@app.get("/health")
def health():
    try:
        artifact = load_reference()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Reference artifact unavailable: {exc}") from exc
    return {"status": "ok", "service_mode": artifact["service_mode"],
            "artifact_schema_version": artifact["schema_version"]}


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
