import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient
from backend.main import app, agent

SAMPLE_PRODUCTS = [
    {
        "id": "p-1",
        "name": "Emerald Gold 18K Fountain Pen",
        "sku": "KAB-PEN-001",
        "description": "Luxury emerald green resin fountain pen with 18k gold nib for smooth executive writing.",
        "price": 1890.0,
        "stock": 25,
        "tags": ["Premium", "Luxury"],
    },
    {
        "id": "p-2",
        "name": "A5 Emerald Hardcover Notebook",
        "sku": "KAB-NBK-001",
        "description": "100gsm eye-care cream paper, 160 pages, 180-degree lay-flat binding.",
        "price": 240.0,
        "stock": 60,
        "tags": ["Premium", "Education"],
    },
]


def test_health_and_ingest():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200

    r_kb = client.post(
        "/api/ingest/knowledge",
        json={"markdown": (Path(__file__).resolve().parents[2] / "core" / "sample_data" / "store_knowledge_en.md").read_text(encoding="utf-8")},
    )
    assert r_kb.status_code == 200
    assert r_kb.json()["kb_chunks"] >= 5

    r_p = client.post("/api/ingest/products", json={"products": SAMPLE_PRODUCTS})
    assert r_p.status_code == 200
    assert r_p.json()["indexed_products"] == 2


def test_chitchat_store_qa_and_product_rag():
    client = TestClient(app)
    agent.rag.index_products(SAMPLE_PRODUCTS)

    # 1. Greeting should not dump products
    r1 = client.post("/api/chat", json={"messages": [{"role": "user", "content": "HI"}]})
    assert r1.status_code == 200
    assert r1.json()["productIds"] == []

    # 2. Store Q&A (Tax invoice / opening hours)
    r2 = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Do you issue tax invoice and what are your opening hours?"}]})
    assert r2.status_code == 200
    assert "09:00" in r2.json()["reply"] or "Tax Invoice" in r2.json()["reply"]

    # 3. Product RAG
    r3 = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Looking for a smooth luxury fountain pen"}]})
    assert r3.status_code == 200
    assert "p-1" in r3.json()["productIds"]

    # 4. Thai greeting typo ("สวสดี") & identity ("นายคือใคร") should respond in Thai and NOT dump products
    r4 = client.post("/api/chat", json={"messages": [{"role": "user", "content": "สวสดี"}]})
    assert r4.status_code == 200
    assert r4.json()["productIds"] == []
    assert "สวัสดี" in r4.json()["reply"]

    r5 = client.post("/api/chat", json={"messages": [{"role": "user", "content": "นายคือใคร"}]})
    assert r5.status_code == 200
    assert r5.json()["productIds"] == []
    assert "KabShop" in r5.json()["reply"]


def test_persona_and_guardrails(tmp_path, monkeypatch):
    import backend.main as bm
    monkeypatch.setattr(bm, "PERSONA_FILE", tmp_path / "persona.json")
    client = TestClient(app)

    r_put = client.put(
        "/api/config/persona",
        json={
            "bot_name": "NongJade",
            "gender": "female",
            "ending_particle": "นะค่ะ",
            "intro_message": "สวัสดีค่ะ ชื่อน้องหยก ผู้ช่วยร้าน KabShop (ห้ามพูดคำว่า คู่แข่ง)",
            "forbidden_words": ["คู่แข่ง"],
        },
    )
    assert r_put.status_code == 200

    r_chat = client.post("/api/chat", json={"messages": [{"role": "user", "content": "คุณคือใคร"}]})
    assert r_chat.status_code == 200
    reply = r_chat.json()["reply"]
    assert "น้องหยก" in reply
    assert "คู่แข่ง" not in reply
    assert "***" in reply
    assert reply.endswith("นะค่ะ")


def test_budget_bundle_builder():
    client = TestClient(app)
    prods = [
        {
            "id": f"b-{i}",
            "name": f"Stationery Item {i}",
            "sku": f"KAB-TST-{i:03d}",
            "description": "Back to school essential stationery item",
            "price": float(40 + i * 15),
            "stock": 20,
            "tags": ["Education"],
        }
        for i in range(1, 13)
    ]
    agent.rag.index_products(prods)

    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "มี 1500 จัดของ 10 อย่างให้หน่อย"}]})
    assert r.status_code == 200
    data = r.json()
    assert len(data["productIds"]) == 10
    assert data["engine_tier"] == "tier3-bundle-builder"
    price_map = {p["id"]: p["price"] for p in prods}
    total = sum(price_map[pid] for pid in data["productIds"])
    assert total <= 1500.0

    # Back-to-school bundle ("เปิดเทอม" should NOT trigger store opening hours)
    r2 = client.post("/api/chat", json={"messages": [{"role": "user", "content": "ช่วยจัดชุดต้อนรับเปิดเทอม งบ 1000"}]})
    assert r2.status_code == 200
    assert r2.json()["engine_tier"] == "tier3-bundle-builder"
    assert len(r2.json()["productIds"]) == 5

    r_open = client.post("/api/chat", json={"messages": [{"role": "user", "content": "ร้านเปิดไหม"}]})
    assert r_open.status_code == 200
    assert r_open.json()["engine_tier"] == "tier3-store-rag"
    assert "09:00" in r_open.json()["reply"]
