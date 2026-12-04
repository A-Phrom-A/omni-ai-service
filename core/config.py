import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class BotPersona:
    bot_name: str = "KabBot"
    gender: str = "male"  # male | female | neutral
    ending_particle: str = "ครับ"
    intro_message: str = (
        "สวัสดีครับ! ผมชื่อ KabBot ผู้ช่วยแนะนำสินค้าของร้าน KabShop ✨ "
        "สามารถช่วยแนะนำเครื่องเขียน, ตอบคำถามร้าน (เวลาเปิด-ปิด, ใบกำกับภาษี, การเคลม), "
        "และอ่านสลิป/เอกสารผ่าน OCR ได้ครับ"
    )
    forbidden_words: List[str] = field(default_factory=list)


@dataclass
class AISettings:
    # Tier 1: Cloud LLM (DeepSeek-V3 / OpenRouter / Groq)
    llm_api_key: str = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or ""
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    llm_model: str = os.getenv("LLM_MODEL", "deepseek-chat")

    # Tier 2: Local Small English LLM (Ollama / llama.cpp OpenAI-compatible server)
    local_llm_base_url: str = os.getenv("LOCAL_LLM_BASE_URL", "")
    local_llm_model: str = os.getenv("LOCAL_LLM_MODEL", "llama3.2:3b")

    # Language Gate Translator (Qwen2.5-1.5B-Instruct OpenAI-compatible or same local server)
    translator_base_url: str = os.getenv("TRANSLATOR_BASE_URL", "")
    translator_model: str = os.getenv("TRANSLATOR_MODEL", "qwen2.5:1.5b")

    # Hybrid OCR
    typhoon_ocr_api_key: str = os.getenv("TYPHOON_OCR_API_KEY", "")
    typhoon_ocr_url: str = os.getenv("TYPHOON_OCR_URL", "https://api.opentyphoon.ai/v1/ocr")

    # RAG Embedding
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    rag_confidence_threshold: float = float(os.getenv("RAG_CONFIDENCE_THRESHOLD", "0.62"))

    # External Store Webhook (for check_order_status)
    order_webhook_url: str = os.getenv("ORDER_WEBHOOK_URL", "http://127.0.0.1:7860/api/orders")
