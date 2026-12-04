from typing import Any, Dict, List, Tuple
import numpy as np
import faiss


class DualIndexRAG:
    """
    Reusable Dual-Index FAISS RAG:
    - Index 1: Store Knowledge & Policies (Markdown chunks split by ##)
    - Index 2: Product Catalog (generic dict list)
    """

    def __init__(self, embedding_model: str = "intfloat/multilingual-e5-small"):
        self.embedding_model = embedding_model
        self._embedder = None

        self._kb_index = None
        self._kb_chunks: List[Dict[str, str]] = []

        self._prod_index = None
        self._products: List[Dict[str, Any]] = []

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model)
        return self._embedder

    def index_knowledge_markdown(self, markdown_text: str) -> int:
        sections = [s.strip() for s in markdown_text.split("\n## ") if s.strip()]
        chunks: List[Dict[str, str]] = []
        for sec in sections:
            lines = sec.splitlines()
            title = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
            if body:
                chunks.append({"title": title, "content": f"{title}\n{body}"})

        if not chunks:
            self._kb_index = None
            self._kb_chunks = []
            return 0

        embedder = self._get_embedder()
        vecs = embedder.encode([f"passage: {c['content']}" for c in chunks], normalize_embeddings=True)
        vecs = np.asarray(vecs, dtype="float32")
        idx = faiss.IndexFlatIP(vecs.shape[1])
        idx.add(vecs)

        self._kb_index = idx
        self._kb_chunks = chunks
        return len(chunks)

    def index_products(self, products: List[Dict[str, Any]]) -> int:
        if not products:
            self._prod_index = None
            self._products = []
            return 0

        texts = []
        for p in products:
            tags = ", ".join(p.get("tags") or [])
            texts.append(
                f"passage: {p.get('name', '')}. {p.get('description', '')}. "
                f"SKU: {p.get('sku', '')}. Tags: {tags}. Price: {p.get('price', 0)}."
            )

        embedder = self._get_embedder()
        vecs = embedder.encode(texts, normalize_embeddings=True)
        vecs = np.asarray(vecs, dtype="float32")
        idx = faiss.IndexFlatIP(vecs.shape[1])
        idx.add(vecs)

        self._prod_index = idx
        self._products = list(products)
        return len(products)

    def search_knowledge(self, query: str, top_k: int = 3) -> List[Tuple[Dict[str, str], float]]:
        if self._kb_index is None or not self._kb_chunks:
            return []
        embedder = self._get_embedder()
        q_vec = np.asarray(embedder.encode([f"query: {query}"], normalize_embeddings=True), dtype="float32")
        k = min(top_k, len(self._kb_chunks))
        scores, indices = self._kb_index.search(q_vec, k)
        return [
            (self._kb_chunks[i], float(s))
            for i, s in zip(indices[0], scores[0])
            if 0 <= i < len(self._kb_chunks)
        ]

    def search_products(
        self, query: str, top_k: int = 4, max_price: float | None = None
    ) -> List[Tuple[Dict[str, Any], float]]:
        if self._prod_index is None or not self._products:
            return []
        embedder = self._get_embedder()
        q_vec = np.asarray(embedder.encode([f"query: {query}"], normalize_embeddings=True), dtype="float32")
        k = min(max(top_k * 3, 8), len(self._products))
        scores, indices = self._prod_index.search(q_vec, k)
        results: List[Tuple[Dict[str, Any], float]] = []
        for i, s in zip(indices[0], scores[0]):
            if not (0 <= i < len(self._products)):
                continue
            prod = self._products[i]
            if max_price is not None and float(prod.get("price", 0)) > max_price:
                continue
            if int(prod.get("stock", 1)) <= 0:
                continue
            results.append((prod, float(s)))
            if len(results) >= top_k:
                break
        return results

    def build_bundle(
        self,
        query: str,
        budget: float,
        item_count: int = 5,
    ) -> Dict[str, Any]:
        """Select up to `item_count` distinct in-stock items whose total price <= `budget`."""
        in_stock = [p for p in self._products if int(p.get("stock", 1)) > 0 and float(p.get("price", 0)) > 0]
        if not in_stock:
            return {"items": [], "total_price": 0.0, "remaining_budget": budget}

        # Score relevance using FAISS across all products
        score_map: Dict[str, float] = {}
        if self._prod_index is not None and self._products:
            embedder = self._get_embedder()
            q_vec = np.asarray(embedder.encode([f"query: {query}"], normalize_embeddings=True), dtype="float32")
            scores, indices = self._prod_index.search(q_vec, len(self._products))
            for i, s in zip(indices[0], scores[0]):
                if 0 <= i < len(self._products):
                    pid = self._products[i].get("id")
                    if pid:
                        score_map[pid] = float(s)

        # Sort cheapest-first to check feasibility, but bias by relevance when budget allows
        by_price = sorted(in_stock, key=lambda p: float(p.get("price", 0)))
        by_rel = sorted(in_stock, key=lambda p: (-score_map.get(p.get("id", ""), 0.0), float(p.get("price", 0))))

        picked: List[Dict[str, Any]] = []
        picked_ids = set()
        remaining = float(budget)

        for slot in range(item_count):
            slots_left = item_count - slot - 1

            # Prefer highest-relevance item that keeps `slots_left` OTHER items affordable
            chosen = None
            for cand in by_rel:
                cid = cand.get("id")
                cprice = float(cand.get("price", 0))
                if cid in picked_ids or cprice > remaining:
                    continue
                if slots_left > 0:
                    other_cheapest = [
                        float(p.get("price", 0))
                        for p in by_price
                        if p.get("id") not in picked_ids and p.get("id") != cid
                    ]
                    if len(other_cheapest) < slots_left:
                        continue
                    min_reserve = sum(other_cheapest[:slots_left])
                    if cprice + min_reserve > remaining:
                        continue
                chosen = cand
                break

            if not chosen:
                # Fallback to cheapest remaining item if still <= remaining
                for cand in by_price:
                    cid = cand.get("id")
                    cprice = float(cand.get("price", 0))
                    if cid not in picked_ids and cprice <= remaining:
                        chosen = cand
                        break

            if not chosen:
                break

            picked.append(chosen)
            picked_ids.add(chosen.get("id"))
            remaining -= float(chosen.get("price", 0))

        total = sum(float(p.get("price", 0)) for p in picked)
        return {
            "items": picked,
            "total_price": round(total, 2),
            "remaining_budget": round(float(budget) - total, 2),
        }
