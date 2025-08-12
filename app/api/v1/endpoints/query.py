from fastapi import APIRouter, Depends, HTTPException, status
import pandas as pd
from app.models.request_models import QueryRequest
from app.models.response_models import SQLQueryResponse
from app.services.ai_services import AIService
from app.services.database_services import DatabaseService
from app.services.sql_parser import clean_sql_query
from app.core.exceptions import SQLGenerationError, QueryExecutionError, NoDataFoundError, InvalidPromptError

router = APIRouter()

@router.post("/query", response_model=SQLQueryResponse, summary="Natural Language to SQL and Data")
async def natural_language_query(
    request: QueryRequest,
    ai_service: AIService = Depends(AIService), # Use AIService directly as a dependency
    db_service: DatabaseService = Depends(DatabaseService)
):
    if not request.prompt:
        raise InvalidPromptError()

    sql_query = None
    df = pd.DataFrame()
    agent_response_output = None
    all_captured_queries = []
    debug_logs = ""

    try:
        agent_response, generated_sql_query, captured_queries = ai_service.generate_sql_query(request.prompt)
        sql_query = generated_sql_query
        all_captured_queries = captured_queries
        
        if isinstance(agent_response, dict) and "output" in agent_response:
            agent_response_output = agent_response["output"]
        else:
            agent_response_output = str(agent_response)

        if not sql_query:
            sql_query = ai_service.try_manual_query_generation(request.prompt)
            if not sql_query:
                raise SQLGenerationError(detail="AI agent failed to generate a valid SQL query.")

        cleaned_sql_query = clean_sql_query(sql_query)

        df = db_service.execute_query(cleaned_sql_query)

        dataframe_json = df.to_dict(orient="records")

        return SQLQueryResponse(
            sql_query=cleaned_sql_query,
            dataframe_json=dataframe_json,
            num_rows=len(df),
            num_columns=len(df.columns),
            agent_response=agent_response_output,
            all_captured_queries=list(set(all_captured_queries)), 
            debug_logs=debug_logs 
        )

    except SQLGenerationError as e:
        raise e
    except QueryExecutionError as e:
        raise e
    except NoDataFoundError as e:
        raise e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred: {str(e)}"
        )