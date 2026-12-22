from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class AppException(Exception):
    def __init__(
        self, status_code: int, title: str, detail: str, extra: dict[str, Any] | None = None
    ) -> None:
        self.status_code = status_code
        self.title = title
        self.detail = detail
        self.extra = extra or {}
        super().__init__(detail)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppException)
    async def handle_app(request: Request, exc: AppException) -> JSONResponse:
        body: dict[str, Any] = {
            "title": exc.title,
            "status": exc.status_code,
            "detail": exc.detail,
            "instance": str(request.url.path),
            **exc.extra,
        }
        return JSONResponse(
            status_code=exc.status_code, content=body, media_type="application/problem+json"
        )

    @app.exception_handler(RequestValidationError)
    async def handle_val(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "title": "Validation Error",
                "status": 422,
                "detail": "Invalid input",
                "errors": exc.errors(),
            },
        )
