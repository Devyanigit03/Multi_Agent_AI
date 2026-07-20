import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

import database as db
import agents

app = FastAPI(title="TechMart Multi-Agent AI Support API", version="1.0.0")

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    response: str
    agents_involved: List[str]
    sources: List[str]
    escalated: bool

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    session_id = payload.session_id.strip()
    user_msg = payload.message.strip()
    
    if not session_id or not user_msg:
        raise HTTPException(status_code=400, detail="session_id and message are required fields.")
        
    # 1. Save user message to database
    db.save_message(session_id, "user", user_msg)
    
    # 2. Run multi-agent router & aggregator
    try:
        agent_out = agents.route_and_aggregate(user_msg)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in multi-agent routing: {str(e)}")
        
    aggregated_text = agent_out["text"]
    meta = agent_out["meta"]
    
    # 3. Save assistant aggregated response to database
    db.save_message(session_id, "assistant", aggregated_text, meta)
    
    return ChatResponse(
        session_id=session_id,
        response=aggregated_text,
        agents_involved=meta["agents_involved"],
        sources=meta["sources"],
        escalated=meta["escalated"]
    )

@app.get("/history/{session_id}")
async def history_endpoint(session_id: str):
    history = db.get_history(session_id)
    return {"session_id": session_id, "history": history}

@app.get("/health")
async def health_endpoint():
    # Basic check on file requirements
    index_exists = os.path.exists(agents.retrieve_context.__globals__["INDEX_PATH"])
    return {
        "status": "healthy",
        "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        "faiss_index_built": index_exists
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
