import os
import json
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

class BotQuery(BaseModel):
    question: str
    session_id: str
    k: int = Field(default=DEFAULT_K, ge=1, le=10)


def sse_event(event: str, data: dict) -> str:
    """Формирует один фрейм Server-Sent Events (тип события + JSON-данные)."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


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
    """Единый потоковый ответ: сначала источники, затем токены ответа LLM."""

    async def event_stream():
        # RAG вызывается ровно один раз: его ответ идёт и в контекст, и в источники.
        context, sources, has_context = await fetch_context(request.question, request.k)
        yield sse_event("sources", {"has_context": has_context, "sources": sources})

        try:
            async for chunk in chain.astream(
                {"context": context, "question": request.question}
            ):
                if chunk:
                    yield sse_event("token", {"text": chunk})
        except Exception as e:
            yield sse_event("error", {"message": str(e)})
            return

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