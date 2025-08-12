import pandas as pd

def detect_column_types(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric_cols = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    date_cols = [col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])]
    
    for col in categorical_cols.copy():
        if any(keyword in col.lower() for keyword in ['date', 'time', 'created', 'updated', 'at']):
            try:
                pd.to_datetime(df[col].head(10))
                date_cols.append(col)
                categorical_cols.remove(col)
            except:
                pass
                
    return numeric_cols, categorical_cols, date_cols

def get_dataframe_summary(df: pd.DataFrame) -> dict:
    numeric_cols, categorical_cols, date_cols = detect_column_types(df)
    
    summary = {
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "columns": df.columns.tolist(),
        "data_types_summary": {
            "numeric": len(numeric_cols),
            "categorical": len(categorical_cols),
            "date": len(date_cols)
        },
        "descriptive_statistics": {}
    }
    
    if len(df.select_dtypes(include=['number']).columns) > 0:
        summary["descriptive_statistics"] = df.describe().to_dict()
        
    return summary