import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional
import httpx

from core.config import AISettings, BotPersona
from core.ocr import HybridOCR
from core.rag import DualIndexRAG
from core.translator import LanguageGate


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_store_knowledge",
            "description": (
                "Search store policies, opening hours, phone/contact info, promotions, tax invoice rules, "
                "warranty claim evidence, or troubleshooting steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Clean English search query."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_products_rag",
            "description": "Search the product catalog for items matching user needs, category, style, or budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Clean English product search query."},
                    "max_price": {"type": "number", "description": "Optional max price filter."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_order_status",
            "description": "Check shipping status and tracking number for an order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID or partial prefix."}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_product_bundle",
            "description": (
                "Curate a multi-item bundle or starter kit (e.g. back-to-school, art set, office set) "
                "fitting a specific total budget and desired number of items."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "theme": {"type": "string", "description": "Theme or use-case (e.g. 'back to school', 'stationery', 'drawing')."},
                    "budget": {"type": "number", "description": "Total maximum budget in THB."},
                    "item_count": {"type": "integer", "description": "Desired number of distinct items (default 5)."},
                },
                "required": ["theme", "budget"],
            },
        },
    },
]

GREETING_RE = re.compile(
    r"^(hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|ok|bye|สวัสดี|หวัดดี|ดีครับ|ดีค่ะ|ขอบคุณ|บาย)[\s!?.ครับค่ะ]*$",
    re.IGNORECASE,
)


class OmniAIAgent:
    """
    Reusable English-Core Multi-Tool AI Agent:
    Language Gate -> 3-Tier LLM (DeepSeek-V3 -> Local EN Model -> Fuzzy Fallback) -> Dual FAISS + OCR -> Translate Back
    """

    def __init__(self, settings: Optional[AISettings] = None, persona: Optional[BotPersona] = None):
        self.settings = settings or AISettings()
        self.persona = persona or BotPersona()
        self.rag = DualIndexRAG(self.settings.embedding_model)
        self.ocr = HybridOCR(self.settings.typhoon_ocr_api_key, self.settings.typhoon_ocr_url)
        self.translator = LanguageGate(
            base_url=self.settings.translator_base_url or self.settings.local_llm_base_url or (self.settings.llm_base_url if self.settings.llm_api_key else ""),
            model=self.settings.translator_model if (self.settings.translator_base_url or self.settings.local_llm_base_url) else self.settings.llm_model,
            api_key=self.settings.llm_api_key,
        )

    def _check_order_webhook(self, order_id: str) -> Dict[str, Any]:
        if not self.settings.order_webhook_url:
            return {"error": "Order webhook not configured"}
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(f"{self.settings.order_webhook_url}/{order_id}")
            if res.status_code == 200:
                return res.json()
            return {"status": "not_found_or_protected", "message": "Please login or contact Admin to inspect this order."}
        except Exception as e:
            return {"error": str(e)}

    def _run_tool(self, name: str, args: Dict[str, Any], collected_product_ids: List[str]) -> str:
        if name == "search_store_knowledge":
            hits = self.rag.search_knowledge(args.get("query", ""), top_k=2)
            if not hits or hits[0][1] < self.settings.rag_confidence_threshold:
                return json.dumps({"confident": False, "matches": []})
            return json.dumps(
                {
                    "confident": True,
                    "matches": [{"title": c["title"], "content": c["content"], "score": s} for c, s in hits],
                },
                ensure_ascii=False,
            )

        if name == "search_products_rag":
            hits = self.rag.search_products(
                args.get("query", ""), top_k=4, max_price=args.get("max_price")
            )
            for p, _ in hits:
                if p.get("id") and p["id"] not in collected_product_ids:
                    collected_product_ids.append(p["id"])
            return json.dumps(
                [
                    {
                        "id": p.get("id"),
                        "name": p.get("name"),
                        "sku": p.get("sku"),
                        "price": p.get("price"),
                        "stock": p.get("stock"),
                        "description": p.get("description"),
                    }
                    for p, _ in hits
                ],
                ensure_ascii=False,
            )

        if name == "check_order_status":
            return json.dumps(self._check_order_webhook(args.get("order_id", "")), ensure_ascii=False)

        if name == "build_product_bundle":
            bundle = self.rag.build_bundle(
                query=args.get("theme", "stationery"),
                budget=float(args.get("budget", 1000)),
                item_count=int(args.get("item_count", 5)),
            )
            for p in bundle["items"]:
                if p.get("id") and p["id"] not in collected_product_ids:
                    collected_product_ids.append(p["id"])
            return json.dumps(bundle, ensure_ascii=False)

        return json.dumps({"error": f"Unknown tool: {name}"})

    def _call_openai_compatible(
        self,
        base_url: str,
        api_key: str,
        model: str,
        en_messages: List[Dict[str, str]],
        use_tools: bool = True,
    ) -> tuple[Optional[str], List[str]]:
        from openai import OpenAI

        client = OpenAI(base_url=base_url, api_key=api_key or "local-key", timeout=25.0)
        forbidden_rule = (
            f"6. NEVER use these forbidden words/phrases: {', '.join(self.persona.forbidden_words)}.\n"
            if self.persona.forbidden_words
            else ""
        )
        system_msg = {
            "role": "system",
            "content": (
                f"You are {self.persona.bot_name} (persona gender: {self.persona.gender}), KabShop's helpful, warm AI concierge. "
                "Think and respond in clear English.\n"
                "Rules:\n"
                "1. For normal greetings/thanks/chit-chat, reply naturally WITHOUT calling any tool.\n"
                "2. For store hours, contact info, promotions, tax invoices, warranty claim evidence, or troubleshooting, call `search_store_knowledge`.\n"
                "3. For product recommendations or searches, call `search_products_rag`.\n"
                "4. When the customer asks to curate a set/bundle of items within a budget or for a theme (e.g. '1500 THB for 10 items', 'back-to-school starter kit'), ALWAYS call `build_product_bundle`.\n"
                "5. If the user's message is very vague (e.g. 'help', 'time') or tool confidence is low, ask 1 polite clarifying question with 2-3 options.\n"
                "6. Keep exact product names, SKUs, prices, phone numbers, and order IDs unchanged. If human intervention is needed (refund/claim submission), advise switching to 'Talk to Admin'.\n"
                f"{forbidden_rule}"
            ),
        }

        msgs: List[Dict[str, Any]] = [system_msg] + en_messages[-8:]
        collected_product_ids: List[str] = []

        kwargs: Dict[str, Any] = {"model": model, "messages": msgs, "temperature": 0.4}
        if use_tools:
            kwargs["tools"] = TOOLS_SCHEMA

        resp = client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message

        if use_tools and getattr(msg, "tool_calls", None):
            msgs.append(msg.model_dump())
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                tool_out = self._run_tool(tc.function.name, args, collected_product_ids)
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": tool_out})
            resp2 = client.chat.completions.create(model=model, messages=msgs, temperature=0.4)
            return (resp2.choices[0].message.content or "").strip(), collected_product_ids

        return (msg.content or "").strip(), collected_product_ids

    @staticmethod
    def _extract_bundle_params(text: str) -> Optional[Dict[str, Any]]:
        low = text.lower()
        bundle_triggers = ["จัด", "เซต", "ชุด", "เปิดเทอม", "starter", "bundle", "set", "อย่าง", "งบ", "budget"]
        if not any(t in low for t in bundle_triggers):
            return None

        budget = None
        m_budget = (
            re.search(r"(?:งบ|มี|ไม่เกิน|budget|under)\s*(\d+(?:\.\d+)?)", low)
            or re.search(r"(\d+(?:\.\d+)?)\s*(?:บาท|thb)", low)
        )
        if m_budget:
            budget = float(m_budget.group(1))

        count = 5
        m_count = re.search(r"(\d+)\s*(?:อย่าง|ชิ้น|รายการ|items?)", low)
        if m_count:
            count = max(1, min(20, int(m_count.group(1))))

        if budget is None:
            return None
        return {"budget": budget, "item_count": count}

    @staticmethod
    def _is_fuzzy_greeting(text: str) -> bool:
        cleaned = re.sub(r"[\s!?.ครับค่ะนะจ๊ะๆ]+", "", text.strip().lower())
        if not cleaned:
            return False
        if GREETING_RE.match(text.strip()):
            return True
        thai_greetings = ["สวัสดี", "หวัดดี", "ทักทาย", "ขอบคุณ", "ดีจ้า", "hello", "hi", "thanks"]
        return any(SequenceMatcher(None, cleaned, g).ratio() >= 0.72 for g in thai_greetings)

    def _deterministic_fallback(
        self, raw_query: str, en_query: str, lang: str = "en"
    ) -> tuple[str, List[str], str]:
        combined = f"{raw_query} {en_query}".strip()
        low = combined.lower()
        is_th = lang == "th"

        # 1. Greeting / Identity / Chit-chat
        identity_hints = ["ใคร", "who are you", "what can you do", "ทำอะไรได้", "ชื่ออะไร", "ชื่อไร"]
        if any(h in low for h in identity_hints):
            if is_th and self.persona.intro_message:
                return self.persona.intro_message, [], "tier3-identity"
            msg = (
                f"สวัสดีครับ! ผมชื่อ {self.persona.bot_name} ผู้ช่วยร้าน KabShop ✨ ช่วยแนะนำสินค้า ตอบคำถามร้าน และอ่านสลิป OCR ได้"
                if is_th
                else f"Hello! I'm {self.persona.bot_name} ({self.persona.gender}), KabShop's AI Assistant. I can recommend stationery, answer store policies, and read slips/documents via OCR."
            )
            return msg, [], "tier3-identity"

        if self._is_fuzzy_greeting(raw_query):
            msg = (
                f"สวัสดี! ผมชื่อ {self.persona.bot_name} ยินดีต้อนรับสู่ KabShop ✨ มีอะไรให้ช่วยดูแลไหม"
                if is_th
                else f"Hello! I'm {self.persona.bot_name}, welcome to KabShop. How can I assist you today?"
            )
            return msg, [], "tier3-chitchat"

        # 2. Ambiguous / too short
        if len(raw_query.strip()) <= 4 and not any(k in low for k in ["pen", "book", "ปากกา", "สมุด"]):
            msg = (
                "ยินดีช่วยดูแลครับ! ไม่ทราบว่าต้องการสอบถามเรื่องไหนเอ่ย?\n"
                "1. เวลาเปิด-ปิดร้าน, เบอร์ติดต่อ, ใบกำกับภาษี หรือการเคลมสินค้า\n"
                "2. แนะนำสินค้า (ปากกา, สมุด, อุปกรณ์เครื่องเขียน, หนังสือ)\n"
                "3. แก้ปัญหาการใช้งาน หรือตรวจสอบสลิป/ออเดอร์"
                if is_th
                else "I'd love to help! Could you clarify what you're looking for?\n"
                "1. Opening hours, contact info, or tax invoice / warranty policy\n"
                "2. Product recommendations (pens, notebooks, tools, books)\n"
                "3. Troubleshooting or checking an order / payment slip"
            )
            return msg, [], "tier3-clarify"

        # 3. Budget / Bundle Builder (check BEFORE store hints so "เปิดเทอม" doesn't collide with "เปิดร้าน")
        bundle_params = self._extract_bundle_params(raw_query) or self._extract_bundle_params(en_query)
        if bundle_params:
            bundle = self.rag.build_bundle(
                query=combined,
                budget=bundle_params["budget"],
                item_count=bundle_params["item_count"],
            )
            items = bundle["items"]
            if items:
                lines = [
                    f"{idx+1}. {p.get('name')} (SKU: {p.get('sku', 'N/A')}) — {p.get('price'):,.0f} บาท"
                    if is_th
                    else f"{idx+1}. {p.get('name')} (SKU: {p.get('sku', 'N/A')}) — {p.get('price'):,.0f} THB"
                    for idx, p in enumerate(items)
                ]
                if is_th:
                    reply = (
                        f"จัดชุดสินค้า {len(items)} รายการให้อยู่ในงบ {bundle_params['budget']:,.0f} บาทเรียบร้อยแล้ว:\n\n"
                        + "\n".join(lines)
                        + f"\n\n💰 ยอดรวมทั้งหมด: {bundle['total_price']:,.0f} บาท (คงเหลืองบ {bundle['remaining_budget']:,.0f} บาท)"
                    )
                else:
                    reply = (
                        f"Here is your curated {len(items)}-item bundle within your {bundle_params['budget']:,.0f} THB budget:\n\n"
                        + "\n".join(lines)
                        + f"\n\nTotal: {bundle['total_price']:,.0f} THB (Remaining: {bundle['remaining_budget']:,.0f} THB)"
                    )
                return reply, [p["id"] for p in items if p.get("id")], "tier3-bundle-builder"

        # 3.5 Store Knowledge / Policy / Troubleshooting check
        store_hints = [
            "open", "close", "hour", "time", "phone", "contact", "line", "promo", "free", "ship",
            "tax", "invoice", "claim", "warranty", "return", "cart", "login", "guest", "qr", "promptpay",
            "กี่โมง", "กี้โม่ง", "เบอร์", "ติดต่อ", "โปรโมชั่น", "ส่งฟรี", "ค่าส่ง", "ภาษี", "เคลม", "ตะกร้า", "จ่ายเงิน",
        ]
        is_store_hours = ("เปิด" in low or "ปิด" in low or "ปืด" in low) and "เปิดเทอม" not in low
        if is_store_hours or any(h in low for h in store_hints):
            kb_hits = self.rag.search_knowledge(combined, top_k=2)
            if kb_hits:
                top_text = "\n\n".join(c["content"] for c, _ in kb_hits)
                prefix = "ข้อมูลและเงื่อนไขของร้าน KabShop มีดังนี้ครับ:\n\n" if is_th else "Here is our store information:\n\n"
                return f"{prefix}{top_text}", [], "tier3-store-rag"

        # 4. Product RAG search (require product intent OR high similarity >= 0.81)
        product_intent_words = [
            "ปากกา", "ดินสอ", "สมุด", "หนังสือ", "ยางลบ", "คัตเตอร์", "ไม้บรรทัด", "เทป", "ลบคำผิด",
            "แนะนำ", "หา", "ซื้อ", "ราคา", "บาท", "ชุด", "เครื่องเขียน",
            "pen", "pencil", "notebook", "book", "eraser", "ruler", "cutter", "tape", "recommend", "buy", "price", "stationery",
        ]
        has_prod_intent = any(w in low for w in product_intent_words)
        prod_threshold = 0.70 if has_prod_intent else 0.82
        prod_hits = self.rag.search_products(combined, top_k=4)
        confident_hits = [(p, s) for p, s in prod_hits if s >= prod_threshold]
        if confident_hits:
            lines = [
                f"- {p.get('name')} (SKU: {p.get('sku', 'N/A')}, {p.get('price')} THB): {p.get('description', '')}"
                for p, _ in confident_hits
            ]
            prefix = "สินค้าที่ตรงกับความต้องการของคุณมีดังนี้ครับ:\n\n" if is_th else "Here are the best matching products I found for you:\n\n"
            return (
                f"{prefix}" + "\n".join(lines),
                [p["id"] for p, _ in confident_hits if p.get("id")],
                "tier3-product-rag",
            )

        msg = (
            "ขออภัยครับ ยังไม่แน่ใจว่าต้องการสอบถามเรื่องใด สามารถพิมพ์รายละเอียดเพิ่มเติม (เช่น ชื่อสินค้า งบประมาณ หรือคำถามเกี่ยวกับร้าน) ได้เลยนะครับ"
            if is_th
            else "I couldn't find an exact match. Could you share a bit more detail—such as a product category, budget, or store question?"
        )
        return msg, [], "tier3-clarify"

    def _apply_persona_guardrails(self, text: str, target_lang: str) -> str:
        cleaned = text.strip()
        # 1. Remove any forbidden words/phrases
        for bad in self.persona.forbidden_words:
            bad_s = bad.strip()
            if bad_s:
                cleaned = re.sub(re.escape(bad_s), "***", cleaned, flags=re.IGNORECASE)

        # 2. Append custom ending particle if configured (mainly for Thai replies)
        ending = (self.persona.ending_particle or "").strip()
        if ending and target_lang == "th" and not cleaned.endswith(ending):
            cleaned = f"{cleaned} {ending}"
        return cleaned

    def handle_chat(
        self,
        messages: List[Dict[str, str]],
        ocr_text: str = "",
    ) -> Dict[str, Any]:
        last_raw = messages[-1]["content"].strip() if messages else ""
        if ocr_text:
            last_raw = f"{last_raw}\n[Attached Slip/Document OCR Text]:\n{ocr_text}".strip()

        target_lang, en_last = self.translator.to_english(last_raw)
        en_messages = [
            {"role": m["role"], "content": en_last if i == len(messages) - 1 else m["content"]}
            for i, m in enumerate(messages)
        ]

        tier_used = "tier3-fallback"
        en_reply = None
        product_ids: List[str] = []

        # Tier 1: Cloud LLM (DeepSeek-V3)
        if self.settings.llm_api_key:
            try:
                en_reply, product_ids = self._call_openai_compatible(
                    self.settings.llm_base_url,
                    self.settings.llm_api_key,
                    self.settings.llm_model,
                    en_messages,
                    use_tools=True,
                )
                tier_used = f"tier1-{self.settings.llm_model}"
            except Exception:
                en_reply = None

        # Tier 2: Local Small English LLM (when API quota exhausted / unavailable)
        if not en_reply and self.settings.local_llm_base_url:
            try:
                kb_ctx = "\n".join(c["content"] for c, _ in self.rag.search_knowledge(en_last, top_k=2))
                prod_hits = self.rag.search_products(en_last, top_k=4)
                prod_ctx = "\n".join(
                    f"- {p.get('name')} (SKU: {p.get('sku')}, {p.get('price')} THB)" for p, _ in prod_hits
                )
                augmented = list(en_messages[:-1]) + [
                    {
                        "role": "user",
                        "content": f"{en_last}\n\n[Store Context]:\n{kb_ctx}\n\n[Matching Products]:\n{prod_ctx}",
                    }
                ]
                en_reply, _ = self._call_openai_compatible(
                    self.settings.local_llm_base_url,
                    "local-key",
                    self.settings.local_llm_model,
                    augmented,
                    use_tools=False,
                )
                product_ids = [p["id"] for p, _ in prod_hits if p.get("id")]
                tier_used = f"tier2-local-{self.settings.local_llm_model}"
            except Exception:
                en_reply = None

        # Tier 3: Deterministic Fuzzy + Dual-FAISS Fallback
        if not en_reply:
            en_reply, product_ids, tier_used = self._deterministic_fallback(last_raw, en_last, lang=target_lang)
            final_reply = en_reply if target_lang == "th" and not self.translator.base_url else self.translator.from_english(en_reply, target_lang)
        else:
            final_reply = self.translator.from_english(en_reply, target_lang)

        final_reply = self._apply_persona_guardrails(final_reply, target_lang)

        return {
            "reply": final_reply,
            "english_reply": en_reply,
            "detected_lang": target_lang,
            "productIds": product_ids,
            "engine_tier": tier_used,
            "ocr_text": ocr_text or None,
        }
