from fastapi import APIRouter, Depends
from app.models.response_models import HealthCheckResponse
from app.config.database import DatabaseConfig
from app.config.setting import settings
from langchain_google_genai import ChatGoogleGenerativeAI

router = APIRouter()

@router.get("/health", response_model=HealthCheckResponse, summary="Health Check")
async def health_check():
    db_connected = False
    db_tables = []
    try:
        db_tables = DatabaseConfig.get_table_names()
        if db_tables is not None:
            db_connected = True
    except Exception:
        db_connected = False
        
    llm_initialized = False
    try:
        if settings.GOOGLE_API_KEY:
            _ = ChatGoogleGenerativeAI(model=settings.LLM_MODEL, google_api_key=settings.GOOGLE_API_KEY, temperature=settings.LLM_TEMPERATURE)
            llm_initialized = True
    except Exception:
        llm_initialized = False

    return HealthCheckResponse(
        status="ok" if db_connected and llm_initialized else "degraded",
        message="API is running smoothly" if db_connected and llm_initialized else "API is running but has issues with DB/LLM connection.",
        db_connected=db_connected,
        llm_initialized=llm_initialized,
        db_tables=db_tables
    )