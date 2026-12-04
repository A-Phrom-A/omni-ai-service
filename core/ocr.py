import io
from typing import Dict, Any
from PIL import Image, ImageOps


class HybridOCR:
    """
    Hybrid Thai + English OCR:
    1. Primary: Typhoon OCR API (SCB 10X via opentyphoon.ai)
    2. Fallback: EasyOCR ['th', 'en'] offline
    """

    def __init__(self, typhoon_api_key: str = "", typhoon_url: str = "https://api.opentyphoon.ai/v1/ocr"):
        self.typhoon_api_key = typhoon_api_key
        self.typhoon_url = typhoon_url
        self._easyocr_reader = None

    def _preprocess(self, image_bytes: bytes) -> bytes:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
        max_dim = 1600
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    def _get_easyocr(self):
        if self._easyocr_reader is None:
            import easyocr

            self._easyocr_reader = easyocr.Reader(["th", "en"], gpu=False)
        return self._easyocr_reader

    def extract_text(self, image_bytes: bytes) -> Dict[str, Any]:
        clean_bytes = self._preprocess(image_bytes)

        # 1. Try Typhoon OCR API if key is configured
        if self.typhoon_api_key:
            try:
                import httpx

                files = {"file": ("document.jpg", clean_bytes, "image/jpeg")}
                headers = {"Authorization": f"Bearer {self.typhoon_api_key}"}
                with httpx.Client(timeout=20.0) as client:
                    res = client.post(self.typhoon_url, files=files, headers=headers)
                if res.status_code == 200:
                    data = res.json()
                    text = data.get("text") or data.get("markdown") or str(data)
                    return {"engine": "typhoon-ocr-api", "text": text.strip()}
            except Exception:
                pass

        # 2. Fallback to EasyOCR offline
        try:
            reader = self._get_easyocr()
            lines = reader.readtext(clean_bytes, detail=0, paragraph=True)
            return {"engine": "easyocr-offline", "text": "\n".join(lines).strip()}
        except Exception as e:
            return {"engine": "ocr-error", "text": "", "error": str(e)}
