from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.utilities import SQLDatabase
from app.config.setting import settings
from app.utils.callbacks import SQLCaptureCallback
from app.services.sql_parser import brute_force_extract_sql
from app.core.exceptions import SQLGenerationError

class AIService:
    def __init__(self, langchain_db: SQLDatabase):
        if not settings.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is not set in environment variables.")
        self.llm = ChatGoogleGenerativeAI(
            model=settings.LLM_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=settings.LLM_TEMPERATURE
        )
        self.langchain_db = langchain_db

    def generate_sql_query(self, prompt: str) -> tuple[str, str | None, list[str]]:
        """
        Generates an SQL query from a natural language prompt using a LangChain SQL agent.
        Returns the agent's response, the extracted SQL query, and all captured queries for debugging.
        """
        sql_callback = SQLCaptureCallback()
        agent = create_sql_agent(
            llm=self.llm,
            db=self.langchain_db,
            agent_type="tool-calling",
            verbose=True,
            callbacks=[sql_callback]
        )

        try:
            response = agent.invoke({"input": prompt})
            
            sql_query = None
            all_queries = sql_callback.get_all_queries()

            # Attempt to find the best SQL query from various sources
            if sql_callback.get_sql_query():
                sql_query = sql_callback.get_sql_query()
            elif all_queries:
                sql_query = all_queries[-1] # Take the last captured query
            
            # Brute force search in the response if not found yet
            if not sql_query and isinstance(response, dict):
                sql_query = brute_force_extract_sql(response.get("output"))
            
            if not sql_query:
                sql_query = brute_force_extract_sql(response)

            return response, sql_query, all_queries

        except Exception as e:
            # You might want to log the full callback logs here for debugging
            print(f"Error during SQL generation: {e}")
            print(f"Callback logs: {sql_callback.get_logs()}")
            raise SQLGenerationError(detail=f"Error generating SQL query: {str(e)}")

    def try_manual_query_generation(self, user_prompt: str) -> str | None:
        """
        Attempts to generate a SQL query manually with a more specific prompt
        as a fallback.
        """
        manual_agent = create_sql_agent(
            llm=self.llm,
            db=self.langchain_db,
            agent_type="tool-calling",
            verbose=False # Set to False for manual attempt, less verbose output
        )
        
        specific_prompt = f"""
        Generate ONLY a SQL query for this request: {user_prompt}
        
        Return only the SQL query without any explanation or formatting.
        The query should be a valid PostgreSQL SELECT statement.
        """
        
        try:
            response = manual_agent.invoke({"input": specific_prompt})
            if isinstance(response, dict) and "output" in response:
                return brute_force_extract_sql(response["output"])
            return brute_force_extract_sql(response)
        except Exception as e:
            print(f"Error in manual query generation attempt: {e}")
            return None