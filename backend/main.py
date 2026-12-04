import json
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

from core import AISettings, BotPersona, OmniAIAgent

PERSONA_FILE = Path(__file__).resolve().parent / "persona_config.json"


def _load_persona() -> BotPersona:
    if PERSONA_FILE.exists():
        try:
            data = json.loads(PERSONA_FILE.read_text(encoding="utf-8"))
            return BotPersona(**data)
        except Exception:
            pass
    return BotPersona()


agent = OmniAIAgent(AISettings(), persona=_load_persona())
SAMPLE_KB_PATH = Path(__file__).resolve().parent.parent / "core" / "sample_data" / "store_knowledge_en.md"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load default English store knowledge on startup
    if SAMPLE_KB_PATH.exists():
        agent.rag.index_knowledge_markdown(SAMPLE_KB_PATH.read_text(encoding="utf-8"))

    # Optionally sync products from an external Store API on startup
    products_url = os.getenv("PRODUCTS_SYNC_URL", "http://127.0.0.1:7860/api/products")
    if products_url:
        try:
            with httpx.Client(timeout=3.0) as client:
                res = client.get(products_url)
            if res.status_code == 200:
                prods = res.json()
                if isinstance(prods, list) and prods:
                    agent.rag.index_products(prods)
        except Exception:
            pass
    yield


app = FastAPI(title="Omni AI Service (Reusable RAG + OCR + DeepSeek)", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessageIn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessageIn]


class IngestKnowledgeRequest(BaseModel):
    markdown: str


class IngestProductsRequest(BaseModel):
    products: List[Dict[str, Any]]


class PersonaUpdateRequest(BaseModel):
    bot_name: str
    gender: Literal["male", "female", "neutral"] = "male"
    ending_particle: str = ""
    intro_message: str = ""
    forbidden_words: List[str] = []


@app.get("/")
def serve_playground():
    html_path = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return {"status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "omni-ai-service",
        "kb_chunks": len(agent.rag._kb_chunks),
        "indexed_products": len(agent.rag._products),
    }


@app.get("/api/config/persona")
def get_persona():
    return asdict(agent.persona)


@app.put("/api/config/persona")
def update_persona(req: PersonaUpdateRequest):
    agent.persona = BotPersona(
        bot_name=req.bot_name.strip() or "KabBot",
        gender=req.gender,
        ending_particle=req.ending_particle.strip(),
        intro_message=req.intro_message.strip(),
        forbidden_words=[w.strip() for w in req.forbidden_words if w.strip()],
    )
    PERSONA_FILE.write_text(
        json.dumps(asdict(agent.persona), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"status": "ok", "persona": asdict(agent.persona)}


@app.post("/api/ingest/knowledge")
def ingest_knowledge(req: IngestKnowledgeRequest):
    count = agent.rag.index_knowledge_markdown(req.markdown)
    return {"status": "ok", "kb_chunks": count}


@app.post("/api/ingest/products")
def ingest_products(req: IngestProductsRequest):
    count = agent.rag.index_products(req.products)
    return {"status": "ok", "indexed_products": count}


@app.post("/api/ocr")
async def ocr_only(file: UploadFile = File(...)):
    img_bytes = await file.read()
    return agent.ocr.extract_text(img_bytes)


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    return agent.handle_chat(msgs)


@app.post("/api/chat/ocr")
async def chat_with_ocr(
    message: str = Form(default="Please check this payment slip or document."),
    file: UploadFile = File(...),
):
    img_bytes = await file.read()
    ocr_res = agent.ocr.extract_text(img_bytes)
    if ocr_res.get("engine") == "ocr-error":
        return {
            "reply": f"⚠️ ระบบ OCR ยังไม่พร้อมใช้งาน: {ocr_res.get('error', 'Unknown error')}",
            "productIds": [],
            "engine_tier": "ocr-error",
            "ocr_engine": "ocr-error",
            "ocr_text": None,
        }
    extracted = ocr_res.get("text", "")
    result = agent.handle_chat([{"role": "user", "content": message}], ocr_text=extracted)
    if result.get("engine_tier", "").startswith("tier3"):
        result["reply"] = f"📄 ข้อความที่อ่านได้จากภาพ ({ocr_res.get('engine')}):\n\n{extracted or '(ไม่พบข้อความในภาพ)'}"
        result["productIds"] = []
    result["ocr_engine"] = ocr_res.get("engine")
    return result
