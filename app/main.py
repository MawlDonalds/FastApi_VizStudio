from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from app.api.v1.router import api_router
from app.core.exceptions import (
    DatabaseConnectionError,
    SQLGenerationError,
    QueryExecutionError,
    DataProcessingError,
    NoDataFoundError,
    InvalidPromptError
)
from app.midellware.cors import setup_cors_middleware
from app.config.database import DatabaseConfig # To trigger initial connection check

app = FastAPI(
    title="BI Dashboard API",
    description="API for Business Intelligence dashboard with Natural Language to SQL and Data Visualization capabilities.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

setup_cors_middleware(app)

@app.exception_handler(DatabaseConnectionError)
async def database_connection_exception_handler(request: Request, exc: DatabaseConnectionError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": "Database Error", "detail": exc.detail},
    )

@app.exception_handler(SQLGenerationError)
async def sql_generation_exception_handler(request: Request, exc: SQLGenerationError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": "SQL Generation Error", "detail": exc.detail},
    )

@app.exception_handler(QueryExecutionError)
async def query_execution_exception_handler(request: Request, exc: QueryExecutionError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": "Query Execution Error", "detail": exc.detail},
    )

@app.exception_handler(DataProcessingError)
async def data_processing_exception_handler(request: Request, exc: DataProcessingError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": "Data Processing Error", "detail": exc.detail},
    )

@app.exception_handler(NoDataFoundError)
async def no_data_found_exception_handler(request: Request, exc: NoDataFoundError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": "No Data Found", "detail": exc.detail},
    )

@app.exception_handler(InvalidPromptError)
async def invalid_prompt_exception_handler(request: Request, exc: InvalidPromptError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": "Invalid Input", "detail": exc.detail},
    )
    
app.include_router(api_router, prefix="/api/v1")

@app.on_event("startup")
async def startup_event():
    try:
        DatabaseConfig.get_engine()
        DatabaseConfig.get_langchain_db()
        print("FastAPI application started. Database connection established.")
    except Exception as e:
        print(f"Failed to connect to database on startup: {e}")