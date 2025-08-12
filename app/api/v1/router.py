from fastapi import APIRouter
from app.api.v1.endpoints import query, visualization, health

api_router = APIRouter()

api_router.include_router(health.router, tags=["Health"])
api_router.include_router(query.router, prefix="/query", tags=["Query"])
api_router.include_router(visualization.router, prefix="/visualization", tags=["Visualization"])