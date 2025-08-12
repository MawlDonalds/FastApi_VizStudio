from pydantic import BaseModel, Field
from typing import Any, Optional, List, Dict

class SQLQueryResponse(BaseModel):
    sql_query: str = Field(..., example="SELECT category, SUM(sales) FROM sales GROUP BY category")
    dataframe_json: List[Dict[str, Any]] = Field(..., example=[{"category": "Electronics", "sum": 15000}, {"category": "Books", "sum": 8000}])
    num_rows: int = Field(..., example=2)
    num_columns: int = Field(..., example=2)
    agent_response: Optional[str] = Field(None, example="I have generated a query to get total sales per category.")
    all_captured_queries: List[str] = Field([], example=["SELECT * FROM sales", "SELECT category, SUM(amount) FROM orders GROUP BY category"])
    debug_logs: Optional[str] = Field(None, example="Detailed logs from the LangChain callback.")

class ChartResponse(BaseModel):
    chart_data: List[Dict[str, Any]] = Field(..., description="List of Plotly chart JSON objects.")
    summary_statistics: Dict[str, Any] = Field(..., description="Basic statistics about the dataframe.")

class HealthCheckResponse(BaseModel):
    status: str = Field(..., example="ok")
    message: str = Field(..., example="API is running smoothly")
    db_connected: bool = Field(..., example=True)
    llm_initialized: bool = Field(..., example=True)
    db_tables: List[str] = Field(..., example=["sales", "products", "customers"])