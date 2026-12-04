import json
import re
from typing import Tuple


class LanguageGate:
    """
    Language detection + translation bridge keeping the core engine 100% English.
    Uses Qwen2.5-1.5B (or cloud LLM) when available, with deterministic fallback.
    """

    def __init__(self, base_url: str = "", model: str = "qwen2.5:1.5b", api_key: str = ""):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key or "local-key"

    @staticmethod
    def detect_language(text: str) -> str:
        if re.search(r"[\u0E00-\u0E7F]", text):
            return "th"
        if re.search(r"[\u3040-\u30FF\u4E00-\u9FFF]", text):
            return "cjk"
        return "en"

    def to_english(self, text: str) -> Tuple[str, str]:
        lang = self.detect_language(text)
        if lang == "en":
            return "en", text.strip()

        if self.base_url:
            try:
                from openai import OpenAI

                client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=12.0)
                resp = client.chat.completions.create(
                    model=self.model,
                    temperature=0.1,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a translation & typo-fixing gate. Fix any Thai/foreign slang or typos "
                                "and translate the user message into clear, concise English. "
                                "Return JSON only: {\"lang\": \"th\", \"english\": \"...\"}"
                            ),
                        },
                        {"role": "user", "content": text},
                    ],
                )
                raw = (resp.choices[0].message.content or "").strip()
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    return parsed.get("lang", lang), parsed.get("english", text)
            except Exception:
                pass

        return lang, text.strip()

    def from_english(self, english_text: str, target_lang: str) -> str:
        if target_lang == "en" or not english_text:
            return english_text

        if self.base_url:
            try:
                from openai import OpenAI

                client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=15.0)
                resp = client.chat.completions.create(
                    model=self.model,
                    temperature=0.2,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"Translate this customer-support reply naturally into '{target_lang}' (if 'th', use polite Thai). "
                                "CRITICAL: Keep all SKUs (e.g. KAB-...), prices, numbers, order IDs, phone numbers, and URLs EXACTLY unchanged."
                            ),
                        },
                        {"role": "user", "content": english_text},
                    ],
                )
                translated = (resp.choices[0].message.content or "").strip()
                if translated:
                    return translated
            except Exception:
                pass

        return english_text
