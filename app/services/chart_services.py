import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from app.utils.data_analyzer import detect_column_types
from app.core.exceptions import DataProcessingError

class ChartService:
    def create_smart_visualization(self, df: pd.DataFrame, prompt: str) -> list[dict]:
        if df.empty:
            return []

        charts_json = []
        prompt_lower = prompt.lower()

        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                df[col] = pd.to_datetime(df[col], errors='coerce')

        numeric_cols, categorical_cols, date_cols = detect_column_types(df)

        # 1. Line chart for time trends (if date and numeric)
        if date_cols and numeric_cols:
            try:
                for date_col in date_cols:
                    for num_col in numeric_cols:
                        df_time = df.groupby(date_col).agg({num_col: 'sum'}).reset_index()
                        fig = px.line(df_time, x=date_col, y=num_col,
                                    title=f"📈 Trend {num_col.replace('_', ' ').title()} Over Time",
                                    labels={date_col: 'Date', num_col: num_col.replace('_', ' ').title()})
                        fig.update_layout(xaxis_title="Date", yaxis_title=num_col.replace('_', ' ').title())
                        charts_json.append(fig.to_json())
            except Exception as e:
                print(f"Warning: Error creating line chart: {e}")

        # 2. Bar chart for categorical and numeric data
        if categorical_cols and numeric_cols:
            try:
                for cat_col in categorical_cols[:2]:  # Max 2 categories
                    for num_col in numeric_cols[:2]:  # Max 2 numerics
                        df_cat = df.groupby(cat_col).agg({num_col: 'sum'}).reset_index()
                        df_cat = df_cat.sort_values(num_col, ascending=False).head(10) # Top 10
                        fig = px.bar(df_cat, x=cat_col, y=num_col,
                                    title=f"📊 {num_col.replace('_', ' ').title()} per {cat_col.replace('_', ' ').title()}",
                                    labels={cat_col: cat_col.replace('_', ' ').title(), num_col: num_col.replace('_', ' ').title()})
                        fig.update_layout(xaxis_title=cat_col.replace('_', ' ').title(), yaxis_title=num_col.replace('_', ' ').title())
                        charts_json.append(fig.to_json())
            except Exception as e:
                print(f"Warning: Error creating bar chart: {e}")

        # 3. Pie chart for categorical distribution (if suitable)
        if categorical_cols and numeric_cols and len(df) <= 50 and any(df[col].nunique() < 15 for col in categorical_cols):
            try:
                for cat_col in categorical_cols[:1]:  # Max 1 category
                    for num_col in numeric_cols[:1]:  # Max 1 numeric
                        if df[cat_col].nunique() < 15: # Only if categories are not too many
                            df_cat = df.groupby(cat_col).agg({num_col: 'sum'}).reset_index()
                            fig = px.pie(df_cat, names=cat_col, values=num_col,
                                        title=f"🥧 Distribution of {num_col.replace('_', ' ').title()} by {cat_col.replace('_', ' ').title()}")
                            charts_json.append(fig.to_json())
            except Exception as e:
                print(f"Warning: Error creating pie chart: {e}")

        # 4. Histogram for numerical data
        if numeric_cols:
            try:
                for num_col in numeric_cols[:2]:  # Max 2 numeric columns
                    fig = px.histogram(df, x=num_col, nbins=20,
                                    title=f"📊 Distribution of {num_col.replace('_', ' ').title()}",
                                    labels={num_col: num_col.replace('_', ' ').title()})
                    fig.update_layout(xaxis_title=num_col.replace('_', ' ').title(), yaxis_title="Frequency")
                    charts_json.append(fig.to_json())
            except Exception as e:
                print(f"Warning: Error creating histogram: {e}")
        
        return charts_json