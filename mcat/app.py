"""Web application for health workers. Pages are rendered in Python; there is no JavaScript."""
from __future__ import annotations

import base64
import io
import secrets
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from .agents import Case, LocalModelPlanner, Orchestrator, RulePlanner, load_setup
from .data import CANCER, CLASS_NAMES, CLASSES, open_image
from .explain import heatmap_overlay
from .train import Predictor

MAX_BYTES = 15 * 1024 * 1024
KEEP_SECONDS, MAX_CASES = 30 * 60, 50
Image.MAX_IMAGE_PIXELS = 60_000_000


def data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def parse_answer(f, text: str | None):
    """Turn a form value into an answer. Empty means "not known"."""
    if not text:
        return None
    if f.numeric:
        try:
            value = float(text)
        except ValueError:
            raise HTTPException(422, f"{f.label} must be a number.")
        if not 0 <= value <= 120:
            raise HTTPException(422, f"{f.label} must be between 0 and 120.")
        return value
    if text not in f.choices:
        raise HTTPException(422, f"Unexpected answer for {f.label}.")
    return text


def create_app(folder: Path, weights: Path, local_model: str | None = None) -> FastAPI:
    if not (folder / "model.pt").exists():
        raise SystemExit(f"No trained model in {folder}. Run the train and evaluate commands first.")
    predictor = Predictor.load(folder / "model.pt", weights)
    policy, answers = load_setup(folder / "setup.json")
    flow = Orchestrator(predictor, policy, answers, LocalModelPlanner(local_model) if local_model else RulePlanner())
    fields = predictor.net.schema.fields
    templates = Jinja2Templates(Path(__file__).parent / "templates")
    cases: dict[str, tuple[float, Case]] = {}  # held in memory; nothing is kept after the app stops
    app = FastAPI(title="Skin lesion screening prototype", docs_url=None, redoc_url=None)

    def page(request: Request, name: str, status: int = 200, **context) -> HTMLResponse:
        return templates.TemplateResponse(request, name, context | {"fields": fields}, status_code=status)

    def find(case_id: str) -> Case:
        if case_id not in cases or time.time() - cases[case_id][0] > KEEP_SECONDS:
            cases.pop(case_id, None)
            raise HTTPException(404, "This case has expired. Please start again.")
        return cases[case_id][1]

    @app.exception_handler(HTTPException)
    def show_error(request: Request, exc: HTTPException):
        return page(request, "form.html", exc.status_code, error=exc.detail)

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        return page(request, "form.html")

    @app.post("/case")
    async def start(request: Request):
        form = await request.form()
        upload = form.get("photo")
        raw = await upload.read(MAX_BYTES + 1) if hasattr(upload, "read") else b""
        if not raw:
            raise HTTPException(422, "Please add a photo of the lesion.")
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "The photo is larger than 15 MB.")
        try:
            photo = open_image(io.BytesIO(raw))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(422, "That file is not a photo this tool can read. Use JPEG or PNG.")
        case = Case(photo, {f.name: parse_answer(f, form.get(f.name)) for f in fields})
        now = time.time()
        for old in [k for k, (t, _) in cases.items() if now - t > KEEP_SECONDS]:
            del cases[old]
        while len(cases) >= MAX_CASES:
            del cases[min(cases, key=lambda k: cases[k][0])]
        case_id = secrets.token_urlsafe(16)
        cases[case_id] = (now, case)
        flow.run(case)
        return RedirectResponse(f"/case/{case_id}", 303)

    @app.get("/case/{case_id}", response_class=HTMLResponse)
    def show(request: Request, case_id: str):
        case = find(case_id)
        if case.question:
            return page(request, "question.html", case=case, photo=data_url(case.photo.resize((448, 448))),
                        limit=policy.max_questions)
        bars = sorted(({"name": CLASS_NAMES[c], "cancer": c in CANCER, "p": p}
                       for c, p in zip(CLASSES, case.prediction["probs"])), key=lambda b: -b["p"])
        labels = {f.name: f.label for f in fields}
        return page(
            request, "result.html", case=case, bars=bars, policy=policy, labels=labels,
            predicted=CLASS_NAMES[case.prediction["class"]], photo=data_url(case.photo.resize((448, 448))),
            heatmap=data_url(heatmap_overlay(case.photo, case.explanation["heatmap"])))

    @app.post("/case/{case_id}/answer")
    async def reply(request: Request, case_id: str):
        case = find(case_id)
        if case.question:
            flow.answer(case, parse_answer(case.question, (await request.form()).get("value")))
        return RedirectResponse(f"/case/{case_id}", 303)

    return app
