import pandas as pd
from sqlalchemy.engine import Engine
from sqlalchemy import text
from app.core.exceptions import QueryExecutionError, NoDataFoundError
from app.services.sql_parser import clean_sql_query

class DatabaseService:
    def __init__(self, engine: Engine):
        self.engine = engine

    def execute_query(self, sql_query: str) -> pd.DataFrame:
        """Executes a cleaned SQL query and returns a Pandas DataFrame."""
        cleaned_sql_query = clean_sql_query(sql_query)
        try:
            with self.engine.connect() as conn:
                df = pd.read_sql_query(text(cleaned_sql_query), conn)
                if df.empty:
                    raise NoDataFoundError(detail="Query executed successfully but no data was returned.")
                return df
        except Exception as e:
            raise QueryExecutionError(detail=f"Failed to execute query: {e}. Query: {cleaned_sql_query}")