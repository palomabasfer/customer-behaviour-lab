"""HTTP layer of the app: a thin FastAPI wrapper around `AppService`."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import load_config
from .service import AppError, AppService

STATIC = Path(__file__).parent / "static"
REPOSITORY = "https://github.com/palomabasfer/customer-behaviour-lab"


def create_app(root: Path | str, config_path: Path | str | None = None, factory=None) -> FastAPI:
    root = Path(root).resolve()
    config = load_config(config_path or root / "configs" / "benchmark.yaml")
    service = AppService(config, root, factory)
    app = FastAPI(
        title="CustomerLens", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json"
    )

    @app.middleware("http")
    async def revalidate_assets(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(AppError)
    async def bad_request(_, error: AppError):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/api/meta")
    def meta():
        return {"repository": REPOSITORY, **service.meta()}

    @app.get("/api/results")
    def results():
        return service.results()

    @app.get("/api/examples")
    def examples():
        return service.examples()

    @app.get("/api/customer/{customer_id}")
    def customer(customer_id: str):
        return service.customer(customer_id)

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app
