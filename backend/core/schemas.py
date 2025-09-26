from pydantic import BaseModel
from typing import List, Optional

class Msg(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    context: List[str]
    history: List[Msg]
