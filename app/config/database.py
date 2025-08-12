from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase
from app.config.setting import settings

class DatabaseConfig:
    _engine = None
    _langchain_db = None

    @classmethod
    def get_engine(cls):
        if cls._engine is None:
            connection_string = f"postgresql+psycopg://{settings.DB_USER}:{settings.DB_PASSWORD}@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"
            cls._engine = create_engine(connection_string)
        return cls._engine

    @classmethod
    def get_langchain_db(cls):
        if cls._langchain_db is None:
            connection_string = f"postgresql+psycopg://{settings.DB_USER}:{settings.DB_PASSWORD}@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"
            cls._langchain_db = SQLDatabase.from_uri(connection_string)
        return cls._langchain_db

    @classmethod
    def get_table_names(cls):
        try:
            db = cls.get_langchain_db()
            return db.get_usable_table_names()
        except Exception as e:
            print(f"Error getting table names: {e}")
            return []

try:
    _ = DatabaseConfig.get_engine()
    _ = DatabaseConfig.get_langchain_db()
    print("✅ Successfully connected to the database.")
    print(f"📊 Tables detected: {', '.join(DatabaseConfig.get_table_names())}")
except Exception as e:
    print(f"❌ Failed to connect to database: {e}")
