from fastapi import Depends
from sqlalchemy.engine import Engine
from langchain_community.utilities import SQLDatabase
from app.config.database import DatabaseConfig
from app.services.ai_services import AIService
from app.services.database_services import DatabaseService
from app.services.chart_services import ChartService

def get_db_engine() -> Engine:
    return DatabaseConfig.get_engine()

def get_langchain_db() -> SQLDatabase:
    return DatabaseConfig.get_langchain_db()

def get_ai_service(langchain_db: SQLDatabase = Depends(get_langchain_db)) -> AIService:
    return AIService(langchain_db)

def get_database_service(engine: Engine = Depends(get_db_engine)) -> DatabaseService:
    return DatabaseService(engine)

def get_chart_service() -> ChartService:
    return ChartService()