"""FastAPI entry point for the React client and the existing session-aware services.

The existing Flask handlers own resume processing and interview state. Mounting
them through WSGIMiddleware lets the React migration retain those signed browser
sessions while FastAPI becomes the application server and deployment entrypoint.
"""

from pathlib import Path

from a2wsgi import WSGIMiddleware
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from app import app as legacy_app

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="NextHire Career Intelligence", version="1.0.0")


@app.get("/health")
async def health():
    return {"status": "ok", "frontend_built": (DIST / "index.html").exists()}


@app.get("/", include_in_schema=False)
async def index():
    index_file = DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse(
        {
            "status": "frontend_not_built",
            "hint": "Run `npm --prefix frontend run dev` while the FastAPI backend is running.",
        },
        status_code=503,
    )


if (DIST / "assets").is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


app.mount("/backend", WSGIMiddleware(legacy_app), name="career-services")


@app.get("/{client_route:path}", include_in_schema=False)
async def spa_fallback(client_route: str):
    index_file = DIST / "index.html"
    if index_file.exists():
        candidate = (DIST / client_route).resolve()
        if candidate.is_file() and candidate.is_relative_to(DIST.resolve()):
            return FileResponse(candidate)
        return FileResponse(index_file)
    return JSONResponse({"detail": "React frontend has not been built yet."}, status_code=404)
