from contextlib import asynccontextmanager
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt, field_validator

from .assistant import Assistant
from .engine import Engine
from .models import ROOT


class Drawing(BaseModel):
    pixels: list[Annotated[StrictInt, Field(ge=0, le=255)]] = Field(
        min_length=784, max_length=12544
    )

    @field_validator("pixels")
    @classmethod
    def check_size_and_ink(cls, value):
        if len(value) not in (784, 112 * 112):
            raise ValueError("Use a 28×28 native image or a 112×112 sketch.")
        if max(value) < 30:
            raise ValueError("Draw a digit before running inference.")
        return value


class Question(Drawing):
    question: str = Field(min_length=1, max_length=400)


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(1)
    app.state.engine = Engine()
    app.state.assistant = Assistant()
    yield


app = FastAPI(title="InkLab", version="1.0", lifespan=lifespan)


@app.get("/api/report")
def report():
    """Test-set metrics, model fingerprint and available test sample IDs."""
    return app.state.engine.report


@app.get("/api/samples/{sample_id}")
def sample(sample_id: int):
    result = app.state.engine.samples.get(sample_id)
    if result is None:
        raise HTTPException(404, "Sample not bundled")
    return result


@app.post("/api/analyze")
def analyze(drawing: Drawing):
    """Run the full inference graph on row-major grayscale pixels (ink = 255)."""
    return app.state.engine.analyze(drawing.pixels)


@app.post("/api/ask")
def ask(body: Question):
    """Recompute evidence server-side so the client cannot supply arbitrary observations."""
    return app.state.assistant.answer(body.question, analyze(body), report())


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
