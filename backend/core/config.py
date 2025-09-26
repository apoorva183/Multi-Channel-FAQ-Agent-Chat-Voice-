from pydantic import BaseModel
from dotenv import load_dotenv
import os
from typing import Optional

load_dotenv()

class Settings(BaseModel):
    db_url: str = os.getenv("DB_URL", "sqlite+aiosqlite:///./data/app.db")
    embed_model: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    index_dir: str = os.getenv("INDEX_DIR", "./data")
    provider: str = os.getenv("PROVIDER", "none")
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY") or None
    groq_api_key: Optional[str] = os.getenv("GROQ_API_KEY") or None

    class Config:
        arbitrary_types_allowed = True  # prevent pydantic complaining about unexpected types

settings = Settings()
