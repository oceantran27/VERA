"""
Global v1 router aggregating all modular routers in the application.
"""
from fastapi import APIRouter
from app.modules.discovery.router import router as discovery_router
from app.modules.synthesis.router import router as synthesis_router
from app.modules.verification.router import router as verification_router
from app.orchestration.pipeline_router import router as pipeline_router

v1_router = APIRouter()

# Include Routers
v1_router.include_router(discovery_router)
v1_router.include_router(synthesis_router)
v1_router.include_router(verification_router)
v1_router.include_router(pipeline_router)
