from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from ..core.db import get_session
from ..core.schemas import ChatRequest, ChatResponse, Msg
from ..core.models import ChatSession, Message
from ..core.retriever import retriever
from ..core.llm import llm

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("/", response_model=ChatResponse)
async def chat(req: ChatRequest, session: AsyncSession = Depends(get_session)):
    # ensure session exists or create one
    sess_id = req.session_id
    if not sess_id:
        s = ChatSession()
        session.add(s)
        await session.commit()
        await session.refresh(s)
        sess_id = s.id

    # save user message
    m_user = Message(session_id=sess_id, role="user", content=req.message)
    session.add(m_user)

    # retrieve context
    hits = retriever.search(req.message, k=3)
    context = [t for _, t in hits]
    # get last few messages for history
    # get last few messages for history
    q = select(Message).where(Message.session_id == sess_id).order_by(Message.created_at.desc()).limit(8)
    rows = (await session.execute(q)).scalars().all()
    brief_history = [{"role": r.role, "content": r.content} for r in reversed(rows) if r.role in ("user", "assistant")]

    # ask LLM using retrieved context
    answer = llm.chat(context=context, history=brief_history, question=req.message)



    # save assistant message
    m_asst = Message(session_id=sess_id, role="assistant", content=answer)
    session.add(m_asst)

    await session.commit()

    # load short history
    q = select(Message).where(Message.session_id == sess_id).order_by(Message.created_at.desc()).limit(6)
    rows = (await session.execute(q)).scalars().all()
    history = [Msg(role=r.role, content=r.content) for r in reversed(rows)]

    return ChatResponse(session_id=sess_id, answer=answer, context=context, history=history)
