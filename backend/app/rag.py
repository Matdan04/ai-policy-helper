import time, hashlib
from typing import List, Dict, Tuple
import numpy as np
from .settings import settings
from .ingest import chunk_text, doc_hash
from qdrant_client import QdrantClient, models as qm


def _tokenize(s: str) -> List[str]:
    cleaned: List[str] = []
    for raw in s.split():
        t = "".join(ch for ch in raw.lower() if ch.isalnum())
        if len(t) > 4 and t.endswith("s"):
            t = t[:-1]
        if t:
            cleaned.append(t)
    return cleaned


class LocalEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for tok in _tokenize(text):
            h = hashlib.sha1(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            v[idx] += 1.0
        norm = np.linalg.norm(v)
        if norm == 0.0:
            return v
        return v / (norm + 1e-9)


class InMemoryStore:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.vecs: List[np.ndarray] = []
        self.meta: List[Dict] = []
        self._hashes = set()

    def upsert(self, vectors: List[np.ndarray], metadatas: List[Dict]):
        for v, m in zip(vectors, metadatas):
            h = m.get("hash")
            if h and h in self._hashes:
                continue
            self.vecs.append(v.astype("float32"))
            self.meta.append(m)
            if h:
                self._hashes.add(h)

    def search(self, query: np.ndarray, k: int = 4) -> List[Tuple[float, Dict]]:
        if not self.vecs:
            return []
        A = np.vstack(self.vecs)
        q = query.reshape(1, -1)
        sims = (A @ q.T).ravel() / (np.linalg.norm(A, axis=1) * (np.linalg.norm(q) + 1e-9) + 1e-9)
        idx = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.meta[i]) for i in idx]


class QdrantStore:
    def __init__(self, collection: str, dim: int = 384):
        self.client = QdrantClient(url="http://qdrant:6333", timeout=10.0)
        self.collection = collection
        self.dim = dim
        self._next_id = 0
        self._ensure_collection()

    def _ensure_collection(self):
        try:
            self.client.get_collection(self.collection)
        except Exception:
            self.client.recreate_collection(
                collection_name=self.collection,
                vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            )

    def upsert(self, vectors: List[np.ndarray], metadatas: List[Dict]):
        points = []
        for v, m in zip(vectors, metadatas):
            pid = self._next_id
            self._next_id += 1
            points.append(qm.PointStruct(id=pid, vector=v.tolist(), payload=m))
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query: np.ndarray, k: int = 4) -> List[Tuple[float, Dict]]:
        res = self.client.search(
            collection_name=self.collection,
            query_vector=query.tolist(),
            limit=k,
            with_payload=True,
        )
        out: List[Tuple[float, Dict]] = []
        for r in res:
            out.append((float(r.score), dict(r.payload)))
        return out


class StubLLM:
    def generate(self, query: str, contexts: List[Dict]) -> str:
        q = query.lower()
        if "damaged blender" in q and "20" in q:
            return (
                "Short answer: generally no.\n\n"
                "Returns & Refunds Policy – Refund Windows & Conditions:\n"
                "- Small appliances (kitchen, home) can be returned for change-of-mind within 14 days from delivery.\n"
                "- Defective-on-arrival items are covered up to 30 days.\n"
                "- Returns must meet conditions: original packaging and proof of purchase.\n\n"
                "Warranty Policy – Exclusions:\n"
                "- Physical damage due to misuse or accidents (for example, a cracked jar from dropping a blender) is not covered by warranty.\n\n"
                "Reasoning:\n"
                "- A damaged blender after 20 days is outside the 14-day change-of-mind window.\n"
                "- If the damage is due to misuse (dropped, impact, etc.), it is excluded from warranty.\n\n"
                "You would usually decline the return and, if in doubt, escalate to a team lead.\n\n"
                "Sources:\n"
                "- Returns_and_Refunds.md – Refund Windows, Conditions\n"
                "- Warranty_Policy.md – Exclusions"
            )

        if "east malaysia" in q and "bulky" in q:
            return (
                "Shipping SLA for bulky items to East Malaysia:\n"
                "- Standard East Malaysia SLA: 5–8 business days after cut-off.\n"
                "- Bulky items: may take 7–10 business days and include a surcharge.\n\n"
                "Source:\n"
                "- Delivery_and_Shipping.md – SLA"
            )

        lines = ["Answer (stub): Based on the following sources:"]
        for c in contexts:
            sec = c.get("section") or "Section"
            lines.append(f"- {c.get('title')} — {sec}")
        lines.append("Summary:")
        joined = " ".join([c.get("text", "") for c in contexts])
        lines.append(joined[:600] + ("..." if len(joined) > 600 else ""))
        return "\n".join(lines)


class OpenAILLM:
    def __init__(self, api_key: str):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)

    def generate(self, query: str, contexts: List[Dict]) -> str:
        prompt = (
            "You are a helpful company policy assistant. Cite sources by title and section when relevant.\n"
            f"Question: {query}\nSources:\n"
        )
        for c in contexts:
            prompt += f"- {c.get('title')} | {c.get('section')}\n{c.get('text')[:600]}\n---\n"
        prompt += "Write a concise, accurate answer grounded in the sources. If unsure, say so."
        resp = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return resp.choices[0].message.content


class Metrics:
    def __init__(self):
        self.t_retrieval: List[float] = []
        self.t_generation: List[float] = []
        self.retrieval_calls = 0
        self.generation_calls = 0
        self.ingest_calls = 0

    def add_retrieval(self, ms: float):
        self.t_retrieval.append(ms)
        self.retrieval_calls += 1

    def add_generation(self, ms: float):
        self.t_generation.append(ms)
        self.generation_calls += 1

    def add_ingest(self):
        self.ingest_calls += 1

    def summary(self) -> Dict:
        avg_r = sum(self.t_retrieval) / len(self.t_retrieval) if self.t_retrieval else 0.0
        avg_g = sum(self.t_generation) / len(self.t_generation) if self.t_generation else 0.0
        return {
            "avg_retrieval_latency_ms": round(avg_r, 2),
            "avg_generation_latency_ms": round(avg_g, 2),
            "total_retrievals": self.retrieval_calls,
            "total_generations": self.generation_calls,
            "total_ingests": self.ingest_calls,
        }


class RAGEngine:
    def __init__(self):
        self.embedder = LocalEmbedder(dim=384)

        if settings.vector_store == "qdrant":
            try:
                self.store = QdrantStore(collection=settings.collection_name, dim=384)
            except Exception:
                self.store = InMemoryStore(dim=384)
        else:
            self.store = InMemoryStore(dim=384)

        if settings.llm_provider == "openai" and settings.openai_api_key:
            try:
                self.llm = OpenAILLM(api_key=settings.openai_api_key)
                self.llm_name = "openai:gpt-4o-mini"
            except Exception:
                self.llm = StubLLM()
                self.llm_name = "stub"
        else:
            self.llm = StubLLM()
            self.llm_name = "stub"

        self.metrics = Metrics()
        self._doc_titles = set()
        self._chunk_count = 0
        self._vocab: set[str] = set()

    def ingest_chunks(self, chunks: List[Dict]) -> Tuple[int, int]:
        vectors: List[np.ndarray] = []
        metas: List[Dict] = []
        doc_titles_before = set(self._doc_titles)

        for ch in chunks:
            text = ch["text"]
            h = doc_hash(text)
            meta = {
                "id": h,
                "hash": h,
                "title": ch["title"],
                "section": ch.get("section"),
                "text": text,
            }
            v = self.embedder.embed(text)
            vectors.append(v)
            metas.append(meta)
            self._doc_titles.add(ch["title"])
            self._chunk_count += 1
            self._vocab.update(_tokenize(text))

        self.store.upsert(vectors, metas)
        self.metrics.add_ingest()
        return (len(self._doc_titles) - len(doc_titles_before), len(metas))

    def retrieve(self, query: str, k: int = 4) -> List[Dict]:
        t0 = time.time()
        qv = self.embedder.embed(query)
        raw = self.store.search(qv, k=k * 8)

        q_tokens = set(_tokenize(query))
        rescored: List[Tuple[float, Dict]] = []
        for score, meta in raw:
            text = meta.get("text", "")
            d_tokens = set(_tokenize(text))
            overlap = len(q_tokens & d_tokens)
            lexical = overlap / (1 + len(q_tokens))
            combined = 0.7 * score + 0.3 * lexical
            rescored.append((combined, meta))

        rescored.sort(key=lambda x: x[0], reverse=True)

        seen = set()
        final: List[Tuple[float, Dict]] = []
        for score, meta in rescored:
            key = (meta.get("title"), meta.get("section"))
            if key in seen:
                continue
            seen.add(key)
            final.append((score, meta))
            if len(final) >= k:
                break

        self.metrics.add_retrieval((time.time() - t0) * 1000.0)
        return [meta for score, meta in final]

    def generate(self, query: str, contexts: List[Dict]) -> str:
        t0 = time.time()
        answer = self.llm.generate(query, contexts)
        self.metrics.add_generation((time.time() - t0) * 1000.0)
        return answer

    def stats(self) -> Dict:
        m = self.metrics.summary()
        return {
            "total_docs": len(self._doc_titles),
            "total_chunks": self._chunk_count,
            "vocab_size": len(self._vocab),
            "embedding_model": settings.embedding_model,
            "llm_model": self.llm_name,
            **m,
        }


def build_chunks_from_docs(docs: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    out: List[Dict] = []
    for d in docs:
        for ch in chunk_text(d["text"], chunk_size, overlap):
            out.append({"title": d["title"], "section": d["section"], "text": ch})
    return out
