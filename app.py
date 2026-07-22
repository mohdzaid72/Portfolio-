from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from llm import ask_llm
app = FastAPI(title="Mohd Zaid Portfolio")
app.mount("/", StaticFiles(directory=".", html=True), name="static")
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(directory=BASE_DIR)

@app.get("/", response_class=HTMLResponse)
async def Home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )
    
class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def Chat(request:ChatRequest):
    answer = await run_in_threadpool(ask_llm, request.message)
    return {
        "response":answer
    }
    
@app.get("/health")
def health():
    return {"status": "ok"}