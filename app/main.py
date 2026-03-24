from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from app.database import init_db
from app.graph.builder import chatbot


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="PetChat 상품 추천 챗봇", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    query: str
    intent: str
    response: str
    search_results: list[dict] = []


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    result = chatbot.invoke({"query": req.query})
    return ChatResponse(
        query=result["query"],
        intent=result["intent"],
        response=result["response"],
        search_results=result.get("search_results", []),
    )


@app.get("/health")
def health():
    return {"status": "ok"}
