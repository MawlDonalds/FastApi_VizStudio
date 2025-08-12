from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
import pandas as pd
from typing import List, Dict, Any, Optional
from app.models.response_models import ChartResponse
from app.services.chart_services import ChartService
from app.utils.data_analyzer import get_dataframe_summary
from app.core.exceptions import DataProcessingError

router = APIRouter()

class ChartRequest(BaseModel):
    data: List[Dict[str, Any]] = Field(..., description="Data as a list of dictionaries (e.g., from /query endpoint).")
    prompt: Optional[str] = Field(None, description="Original natural language prompt to help contextualize chart generation.")

@router.post("/visualize", response_model=ChartResponse, summary="Generate Visualizations from Data")
async def generate_visualizations(
    request: ChartRequest,
    chart_service: ChartService = Depends(ChartService)
):
    if not request.data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No data provided for visualization."
        )
    
    try:
        df = pd.DataFrame(request.data)
        
        charts_json = chart_service.create_smart_visualization(df, request.prompt or "")
        summary_stats = get_dataframe_summary(df)

        return ChartResponse(
            chart_data=charts_json,
            summary_statistics=summary_stats
        )
    except Exception as e:
        raise DataProcessingError(detail=f"Error generating visualizations: {str(e)}")