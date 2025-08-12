from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    prompt: str = Field(..., min_length=10, example="Show total sales per product category from the sales table")