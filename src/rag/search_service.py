import os
import json
import math
from datetime import date

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import uvicorn

app = FastAPI(title="Pure LangChain Read-Only Service")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.json")

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

cfg = load_config()

# Параметры поиска: из векторной БД забираем больше кандидатов, чем просит
# клиент, чтобы после переранжирования по свежести вернуть лучшие из них.
search_cfg = cfg.get("search", {})
FETCH_K = max(1, int(search_cfg.get("fetch_k", 10)))

freshness_cfg = search_cfg.get("freshness", {})
# origin: "collection" — дата самого свежего документа во всей коллекции
# (фиксированная точка отсчёта), "candidates" — среди полученной выборки.
ORIGIN_MODE = str(freshness_cfg.get("origin", "collection")).lower()
if ORIGIN_MODE not in {"collection", "candidates"}:
    ORIGIN_MODE = "collection"
DECAY = float(freshness_cfg.get("decay", 0.5))
SCALE_DAYS = float(freshness_cfg.get("scale_days", 3650))
OFFSET_DAYS = float(freshness_cfg.get("offset_days", 0))
if not 0 < DECAY < 1:
    DECAY = 0.5
if SCALE_DAYS <= 0:
    SCALE_DAYS = 3650.0
if OFFSET_DAYS < 0:
    OFFSET_DAYS = 0.0

# λ для формулы exp decay: S = exp(λ * max(0, |value - origin| - offset)).
# На расстоянии offset + scale_days оценка равна decay (как в Elasticsearch).
DECAY_LAMBDA = math.log(DECAY) / SCALE_DAYS

embedding_cache_dir = os.path.abspath(
    cfg["embeddings"].get("cache_dir", "./.cache/huggingface")
)
os.makedirs(embedding_cache_dir, exist_ok=True)

embeddings = HuggingFaceEmbeddings(
    model_name=cfg["embeddings"]["model_name"],
    cache_folder=embedding_cache_dir,
)

vector_store = Chroma(
    collection_name=cfg["chroma"]["collection_name"],
    embedding_function=embeddings,
    persist_directory=cfg["chroma"]["persist_directory"],
    collection_metadata=cfg["chroma"].get("collection_metadata"),
)

class QueryRequest(BaseModel):
    text: str
    k: int = 3


def _parse_document_date(value: str | None) -> date | None:
    """Дата документа из метаданных парсера (ISO-формат YYYY-MM-DD)."""
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _exp_decay_score(age_days: float) -> float:
    """Свежесть документа: S = exp(λ * max(0, |value - origin| - offset)).

    В пределах offset дней от самой свежей даты оценка равна 1.0, на
    расстоянии offset + scale_days — decay, дальше экспоненциально убывает.
    """
    return math.exp(DECAY_LAMBDA * max(0.0, abs(age_days) - OFFSET_DAYS))


def _max_metadata_date(vector_store: Chroma) -> date | None:
    """Самая свежая дата среди всех документов коллекции (origin)."""
    try:
        records = vector_store.get(include=["metadatas"])
    except Exception:
        return None
    dates = [
        doc_date
        for meta in records.get("metadatas") or []
        if meta and (doc_date := _parse_document_date(meta.get("date"))) is not None
    ]
    return max(dates) if dates else None


ORIGIN_DATE = _max_metadata_date(vector_store) if ORIGIN_MODE == "collection" else None
print(
    f"[LOG] origin ({ORIGIN_MODE}): "
    f"{ORIGIN_DATE.isoformat() if ORIGIN_DATE else 'дат в коллекции нет'}"
)


def _rank_documents(
    docs_with_scores: list[tuple], k: int, origin: date | None = None
) -> list[dict]:
    """Переранжирует кандидатов по свежести и возвращает top-k.

    origin — дата самого свежего документа (по умолчанию берётся из коллекции,
    иначе — среди кандидатов), |value - origin| — возраст документа в днях.
    Итоговая оценка — семантическая релевантность, умноженная на оценку
    свежести (аналог function_score в Elasticsearch).
    """
    if origin is None:
        dates = [
            doc_date
            for doc, _ in docs_with_scores
            if (doc_date := _parse_document_date(doc.metadata.get("date"))) is not None
        ]
        origin = max(dates) if dates else None

    ranked: list[tuple] = []
    for doc, relevance in docs_with_scores:
        doc_date = _parse_document_date(doc.metadata.get("date"))
        if origin is None or doc_date is None:
            decay_score = 1.0  # без даты затухание не применяем
        else:
            decay_score = _exp_decay_score((origin - doc_date).days)
        ranked.append((doc, relevance, decay_score, relevance * decay_score))

    ranked.sort(key=lambda item: item[3], reverse=True)
    
    return [
        {
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": score,
            "relevance_score": relevance,
            "decay_score": decay_score,
        }
        for doc, relevance, decay_score, score in ranked[:k]
    ]


@app.post("/search")
async def search_context(request: QueryRequest):
    try:
        # relevance score: 0 — нерелевантно, 1 — максимально похоже
        # (для косинусной метрики коллекции это косинусное сходство).
        candidates = vector_store.similarity_search_with_relevance_scores(
            request.text, k=FETCH_K
        )
        return _rank_documents(candidates, request.k, ORIGIN_DATE)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    server_cfg = cfg["server"]
    uvicorn.run(app, host=server_cfg["host"], port=int(server_cfg["port"]))