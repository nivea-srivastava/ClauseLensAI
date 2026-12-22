from fastapi import APIRouter

from app.api.v1 import documents, ops, workflows

api_router = APIRouter()
api_router.include_router(ops.router)
api_router.include_router(documents.router)
api_router.include_router(workflows.router)
