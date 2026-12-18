"""FastAPI web application for the Outfit Suggestion & Color Analysis AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.analyzer import OutfitAdvisorEngine
from app.ml_core import OCCASIONS
from app.vision import segment_and_extract_outfit

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="AttireAI — Outfit Suggestion & Segmentation Studio",
    description="Mini project powered by OpenCV Segmentation, Random Forest, and Linear Regression.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

# Initialize ML engine once at startup
advisor_engine = OutfitAdvisorEngine(BASE_DIR)


def _render_sample_outfit_png(preset: str) -> bytes:
    """Create clean synthetic studio outfit images for instant one-click testing."""
    canvas = np.full((440, 320, 3), (222, 226, 232), dtype=np.uint8)
    # Subtle studio floor shadow
    cv2.ellipse(canvas, (160, 405), (72, 14), 0, 0, 360, (190, 195, 204), -1)
    # Head & neck silhouette
    cv2.circle(canvas, (160, 68), 26, (162, 188, 222), -1)
    cv2.rectangle(canvas, (150, 90), (170, 108), (162, 188, 222), -1)

    if preset == "formal":
        # Crisp white shirt + navy blazer lapels + charcoal trousers
        upper_bgr = (244, 244, 246)
        lower_bgr = (68, 56, 48)  # Charcoal
        cv2.rectangle(canvas, (104, 106), (216, 238), upper_bgr, -1)
        # Subtle tie
        cv2.fillPoly(canvas, [np.array([[156, 108], [164, 108], [167, 210], [160, 222], [153, 210]])], (95, 52, 34))
        cv2.rectangle(canvas, (112, 238), (154, 396), lower_bgr, -1)
        cv2.rectangle(canvas, (166, 238), (208, 396), lower_bgr, -1)
    elif preset == "clash":
        # Neon green/lime hoodie + bright orange/red patterned joggers (poor formal & color clash)
        upper_bgr = (65, 225, 110)   # Bright lime green
        lower_bgr = (55, 85, 235)    # Bright red-orange
        cv2.rectangle(canvas, (98, 106), (222, 242), upper_bgr, -1)
        # Busy graphic lines to elevate texture score
        for y in range(125, 225, 16):
            cv2.line(canvas, (115, y), (205, y + 6), (245, 245, 245), 3)
        cv2.rectangle(canvas, (110, 242), (154, 396), lower_bgr, -1)
        cv2.rectangle(canvas, (166, 242), (210, 396), lower_bgr, -1)
    else:  # party
        # Sleek Burgundy/Crimson velvet/textured top + Jet Black slim trousers
        upper_bgr = (60, 32, 165)    # Rich Crimson / Burgundy
        lower_bgr = (24, 24, 28)     # Jet Black
        cv2.rectangle(canvas, (104, 106), (216, 238), upper_bgr, -1)
        # Subtle evening sheen/sequin detail on top
        for py in range(118, 230, 16):
            for px in range(114, 208, 18):
                cv2.circle(canvas, (px, py), 2, (110, 85, 225), -1)
        cv2.rectangle(canvas, (114, 238), (154, 396), lower_bgr, -1)
        cv2.rectangle(canvas, (166, 238), (206, 396), lower_bgr, -1)

    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Failed to generate sample outfit.")
    return buf.tobytes()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    """Render the main Outfit AI Studio web interface."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "occasions": OCCASIONS,
            "rf_accuracy": round(advisor_engine.metadata["random_forest"]["accuracy"] * 100, 1),
            "lr_r2": round(advisor_engine.metadata["linear_regression"]["r2_score"], 3),
        },
    )


@app.get("/api/health")
async def health() -> JSONResponse:
    """Return service health and trained model summary metrics."""
    return JSONResponse(
        {
            "status": "ok",
            "occasions": OCCASIONS,
            "models": {
                "random_forest_accuracy": advisor_engine.metadata["random_forest"]["accuracy"],
                "linear_regression_r2": advisor_engine.metadata["linear_regression"]["r2_score"],
                "linear_regression_mae": advisor_engine.metadata["linear_regression"]["mae"],
            },
        }
    )


@app.get("/api/sample/{preset}")
async def get_sample_image(preset: str) -> Response:
    """Serve a generated sample outfit PNG for quick interactive testing."""
    if preset not in {"formal", "clash", "party"}:
        raise HTTPException(status_code=404, detail="Unknown sample preset.")
    return Response(content=_render_sample_outfit_png(preset), media_type="image/png")


@app.post("/api/analyze")
async def analyze_outfit(
    file: UploadFile = File(...),
    occasion: str = Form("Formal Meeting"),
) -> JSONResponse:
    """Segment the uploaded/webcam outfit image and return ML rating & styling suggestions."""
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        vision_result = segment_and_extract_outfit(image_bytes)
        evaluation: dict[str, Any] = advisor_engine.evaluate(vision_result, occasion)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(evaluation)
