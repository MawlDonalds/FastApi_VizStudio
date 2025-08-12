from fastapi import HTTPException, status

class DatabaseConnectionError(HTTPException):
    def __init__(self, detail: str = "Failed to connect to the database."):
        super().__init__(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail)

class SQLGenerationError(HTTPException):
    def __init__(self, detail: str = "Failed to generate a valid SQL query."):
        super().__init__(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail)

class QueryExecutionError(HTTPException):
    def __init__(self, detail: str = "Failed to execute the SQL query."):
        super().__init__(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail)

class DataProcessingError(HTTPException):
    def __init__(self, detail: str = "Error processing data for visualization."):
        super().__init__(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail)

class NoDataFoundError(HTTPException):
    def __init__(self, detail: str = "No data found for the given query."):
        super().__init__(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

class InvalidPromptError(HTTPException):
    def __init__(self, detail: str = "Please provide a valid prompt."):
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)