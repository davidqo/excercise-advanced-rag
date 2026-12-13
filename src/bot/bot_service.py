import os
import json
from collections.abc import AsyncIterator
import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

app = FastAPI(title="LangChain Bot Service")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.json")

def load_bot_config():
    if not os.path.exists(CONFIG_PATH):
        raise RuntimeError(f"Конфигурация бота {CONFIG_PATH} не найдена!")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

# Загружаем настройки конкретно этого микросервиса
bot_cfg = load_bot_config()
RAG_URL = bot_cfg["rag"]["service_url"]
RAG_TIMEOUT = float(bot_cfg["rag"].get("timeout", 5))
DEFAULT_K = int(bot_cfg["rag"].get("k", 3))

SOURCES_MARKER = "<<<SOURCES_JSON>>>"

NO_CONTEXT = (
    "Context from the database is temporarily unavailable. "
    "Answer that you do not know the answer."
)

prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful AI assistant. "
                "Answer the user's question based ONLY on the provided context.\n\n"
                "If the answer is not in the context, "
                "honestly state that you do not know the answer.\n\n"
                "For every fact you state, cite the source you took it from. "
                "The citation format must be strictly: [file name, document date]. "
                "Use only the file name and document date from the context blocks below; "
                "never invent sources.\n\n"
                "After the full answer, output the marker <<<SOURCES_JSON>>> on its own line, "
                "followed by a JSON array of ONLY the sources you actually used, for example: "
                '[{{"file": "<file name>", "date": "<document date>"}}]. '
                "Use exact file names and dates from the context blocks. "
                "Output nothing after the JSON array.\n\n"
                "Context:\n"
                "{context}"
            ),
        ),
        ("human", "{question}"),
    ]
)

llm = ChatOllama(
    model=bot_cfg["llm"]["model_name"],
    temperature=bot_cfg["llm"]["temperature"],
    base_url=f"http://{bot_cfg['llm']['provider_host']}"
)

chain = prompt_template | llm | StrOutputParser()


def _partial_marker_suffix(text: str) -> str:
    """Хвост text, который может оказаться началом SOURCES_MARKER."""
    for size in range(min(len(text), len(SOURCES_MARKER) - 1), 0, -1):
        if text.endswith(SOURCES_MARKER[:size]):
            return text[-size:]
    return ""


async def ask_llm_raw(context: str, question: str) -> AsyncIterator[str]:
    """Транспорт над chain.astream.

    Отдаёт чанки ответа и гарантирует, что SOURCES_MARKER придёт отдельным
    чанком и никогда не будет разрезан между соседними чанками. Пока маркер
    не найден — хвост, похожий на начало маркера, придерживаем в буфере.
    После обнаружения маркера отдаём: текст до маркера, сам маркер, текст
    после маркера; всё последующее пропускаем как есть.
    """
    buffer = ""
    seen_marker = False

    async for chunk in chain.astream({"context": context, "question": question}):
        if not chunk:
            continue

        if seen_marker:
            yield chunk
            continue

        buffer += chunk
        if SOURCES_MARKER in buffer:
            before, after = buffer.split(SOURCES_MARKER, 1)
            if before:
                yield before
            yield SOURCES_MARKER
            if after:
                yield after
            seen_marker, buffer = True, ""
            continue

        pending = _partial_marker_suffix(buffer)
        ready = buffer[: len(buffer) - len(pending)]
        if ready:
            yield ready
        buffer = pending
 
    if buffer:
        yield buffer


class BotQuery(BaseModel):
    question: str
    session_id: str
    k: int = Field(default=DEFAULT_K, ge=1, le=10)


def sse_event(event: str, data: dict) -> str:
    """Формирует один фрейм Server-Sent Events (тип события + JSON-данные)."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _source_key(name: str, date: str) -> tuple[str, str]:
    return os.path.basename(str(name)), str(date)


def _parse_sources_json(tail: str) -> list[dict]:
    """Терпимо достаём JSON-массив из хвоста (снимаем ```-заборы, берём [...])."""
    text = tail.strip().strip("`").strip()
    if text[:4].lower() == "json":
        text = text[4:]
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [item for item in data if isinstance(item, dict)]


def _enrich_sources(used: list[dict], retrieved: list[dict]) -> list[dict]:
    """Дополняем {file, date} из ответа модели полным content/metadata из RAG."""
    index = {
        _source_key(s["metadata"]["source"], s["metadata"].get("date", "")): s
        for s in retrieved
    }
    result: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for item in used:
        name = item.get("file") or item.get("source") or item.get("title") or ""
        date = item.get("date", "")
        key = _source_key(name, date)
        if not key[0] or key in seen:
            continue
        seen.add(key)
        result.append(
            index.get(key)
            or {
                "title": key[0],
                "content": "",
                "metadata": {"source": key[0], "date": date},
                "score": None,
            }
        )
    return result


def _sources_from_citations(answer: str, retrieved: list[dict]) -> list[dict]:
    """Фолбэк: оставляем только источники, чьи [файл, дата] реально есть в ответе."""
    result: list[dict] = []
    for source in retrieved:
        name = source["metadata"]["source"]
        date = source["metadata"].get("date", "")
        if f"[{name}, {date}]" in answer:
            result.append(source)
    return result


def _resolve_sources(answer: str, tail: str, retrieved: list[dict]) -> list[dict]:
    """Хвост ответа модели → список использованных источников с метаданными.

    Приоритет — JSON после маркера; если модель его не дала, откатываемся
    к поиску инлайн-цитат [файл, дата] в тексте ответа.
    """
    requested = _parse_sources_json(tail)
    if requested:
        return _enrich_sources(requested, retrieved)
    return _sources_from_citations(answer, retrieved)


async def ask_llm(
    context: str,
    question: str,
    retrieved: list[dict],
    has_context: bool,
) -> AsyncIterator[str]:
    """Отдаёт поток SSE-событий ответа.

    Пока модель не дошла до SOURCES_MARKER — каждый чанк сразу уходит как `token`.
    Содержимое после маркера (JSON использованных источников) склеиваем
    и отдаём одним событием `sources`.
    """
    answer_parts: list[str] = []
    tail_parts: list[str] = []
    after_marker = False

    async for chunk in ask_llm_raw(context, question):
        if chunk == SOURCES_MARKER:
            after_marker = True
        elif after_marker:
            tail_parts.append(chunk)
        else:
            answer_parts.append(chunk)
            yield sse_event("token", {"text": chunk})

    sources = _resolve_sources("".join(answer_parts), "".join(tail_parts), retrieved)
    yield sse_event("sources", {"has_context": has_context, "sources": sources})


async def fetch_context(question: str, k: int) -> tuple[str, list[dict], bool]:
    try:
        async with httpx.AsyncClient(timeout=RAG_TIMEOUT) as client:
            response = await client.post(
                RAG_URL,
                json={"text": question, "k": k},
            )
            response.raise_for_status()
            docs = response.json()
    except Exception as e:
        print(f"[RAG Connection Error] {e}")
        return NO_CONTEXT, [], False

    if not docs:
        return NO_CONTEXT, [], False

    blocks: list[str] = []
    sources: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for index, doc in enumerate(docs, start=1):
        metadata = doc.get("metadata") or {}
        raw_name = (
            metadata.get("source")
            or metadata.get("file")
            or metadata.get("path")
            or f"Document {index}"
        )
        file_name = os.path.basename(str(raw_name))
        date = str(metadata.get("date") or "unknown date")
        content = doc.get("content") or ""

        # Заголовок блока повторяет требуемый формат ссылки
        # [Название файла, дата документа], чтобы модель копировала его дословно.
        blocks.append(f"[{file_name}, {date}]\n{content}")

        key = (file_name, date)
        if key in seen:
            continue
        seen.add(key)

        # Не отдаём клиенту абсолютные пути — оставляем только безопасные поля.
        safe_metadata = {
            field: metadata[field]
            for field in ("date", "header", "document_type", "page")
            if field in metadata
        }
        safe_metadata["source"] = file_name
        safe_metadata["date"] = date
        sources.append(
            {
                "title": file_name,
                "content": content,
                "metadata": safe_metadata,
                "score": doc.get("score"),
            }
        )

    return "\n\n---\n\n".join(blocks), sources, True


@app.post("/ask")
async def ask_bot(request: BotQuery):
    """Единый потоковый ответ: токены ответа LLM, затем использованные источники."""

    async def event_stream():
        # RAG вызывается ровно один раз: его ответ идёт и в контекст, и в источники.
        context, retrieved, has_context = await fetch_context(request.question, request.k)
        try:
            async for event in ask_llm(context, request.question, retrieved, has_context):
                yield event
        except Exception as e:
            yield sse_event("error", {"message": str(e)})
            yield sse_event("sources", {"has_context": has_context, "sources": []})
        yield sse_event("done", {})

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=headers,
    )


if __name__ == "__main__":
    server_cfg = bot_cfg["server"]
    uvicorn.run(app, host=server_cfg["host"], port=int(server_cfg["port"]))