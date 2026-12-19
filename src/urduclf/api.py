"""FastAPI service: ``POST /classify`` with abstention, input limits and optional API key.

Safety properties (each covered by a test):
* The API key (if configured) is checked *before* the body is read, with a
  constant-time comparison, so unauthenticated callers cannot probe or burn CPU.
* The body is read incrementally and cut off at ``max_body_bytes`` (413) even
  when the client lies about, or omits, Content-Length.
* Text is length-limited by the schema, and rejected if nothing classifiable
  remains after normalisation.
* Below ``abstain_threshold`` the service answers ``label: null`` instead of
  guessing: for a headline router, "I don't know" beats a confident wrong topic.
* Raw text is never logged.
"""

from __future__ import annotations

import hmac
import logging
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from urduclf.config import Settings
from urduclf.langid import detect_language
from urduclf.model import TextClassifier, load_model
from urduclf.preprocess import normalize

log = logging.getLogger("urduclf.api")


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1)


class LanguageInfo(BaseModel):
    language: str
    script: str
    heuristic: bool


class ClassifyResponse(BaseModel):
    label: str | None = Field(description="Predicted topic, or null when the model abstains.")
    abstained: bool
    top_label: str
    confidence: float
    threshold: float
    probabilities: dict[str, float]
    detected: LanguageInfo


def _keys_match(supplied: str | None, expected: str) -> bool:
    """Constant-time comparison on bytes (str compare_digest rejects non-ASCII)."""
    return hmac.compare_digest((supplied or "").encode("utf-8"), expected.encode("utf-8"))


def create_app(
    settings: Settings | None = None, classifier: TextClassifier | None = None
) -> FastAPI:
    """Build the app. Fails loudly if no model can be loaded."""
    settings = settings or Settings()
    model = classifier or load_model(settings.model_path)
    api_key = settings.api_key.get_secret_value() if settings.api_key else ""

    # No /docs or /openapi.json: they would advertise the API to anyone who can reach the port.
    app = FastAPI(
        title="Urdu/English headline classifier",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if api_key and not _keys_match(x_api_key, api_key):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    auth: Callable[..., None] = require_key

    @app.get("/health")
    def health() -> dict[str, Any]:
        # Deliberately minimal: unauthenticated, so no labels or dataset provenance here.
        return {"status": "ok"}

    @app.post("/classify", response_model=ClassifyResponse, dependencies=[Depends(auth)])
    async def classify(request: Request) -> ClassifyResponse:
        body = await _read_limited(request, settings.max_body_bytes)
        try:
            payload = ClassifyRequest.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail='body must be {"text": "..."}') from exc
        if len(payload.text) > settings.max_text_chars:
            raise HTTPException(
                status_code=422, detail=f"text longer than {settings.max_text_chars} characters"
            )
        if not normalize(payload.text):
            raise HTTPException(status_code=422, detail="text has no classifiable content")
        # CPU-bound: keep it off the event loop so /health and other requests stay responsive.
        proba = (await run_in_threadpool(model.predict_proba, [payload.text]))[0]
        labels = model.labels
        top = int(proba.argmax())
        confidence = float(proba[top])
        abstained = confidence < settings.abstain_threshold
        lang = detect_language(payload.text)
        log.info(
            "classified",
            extra={"fields": {"chars": len(payload.text), "abstained": abstained}},
        )
        return ClassifyResponse(
            label=None if abstained else labels[top],
            abstained=abstained,
            top_label=labels[top],
            confidence=round(confidence, 4),
            threshold=settings.abstain_threshold,
            probabilities={lab: round(float(p), 4) for lab, p in zip(labels, proba, strict=True)},
            detected=LanguageInfo(
                language=lang.language, script=lang.script, heuristic=lang.heuristic
            ),
        )

    return app


async def _read_limited(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail="request body too large")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(status_code=413, detail="request body too large")
        chunks.append(chunk)
    return b"".join(chunks)
