# Omni AI Service (Reusable AI Concierge, Dual RAG & Hybrid OCR)

บริการ AI สำเร็จรูปที่แยกออกจาก Core Storefront/Backend เพื่อให้พัฒนา ทดสอบ และนำไปใช้ซ้ำในโปรเจกต์อื่นได้ทันที

## โครงสร้างโปรเจกต์ (3 ส่วนอิสระ)
- `core/` — Pure Reusable AI Engine (`OmniAIAgent`, `DualIndexRAG`, `HybridOCR`, `LanguageGate`)
- `backend/` — FastAPI Microservice + `Dockerfile` (พร้อม Deploy บน Hugging Face Spaces 16GB)
- `frontend/` — Standalone Test Playground (`index.html`) สำหรับทดสอบแชทและ OCR แยกจากเว็บหลัก

## วิธีรันทดสอบในเครื่อง
1. รัน Backend (พอร์ต 7861):
   ```bash
   uvicorn backend.main:app --reload --port 7861
   ```
2. ทดสอบ Automated Tests:
   ```bash
   pytest backend/tests
   ```
3. เปิดหน้าทดสอบ `frontend/index.html` ในเบราว์เซอร์ (หรือเสิร์ฟด้วย `python -m http.server 3001 -d frontend`)
