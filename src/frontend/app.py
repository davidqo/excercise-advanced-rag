import json
import time
import uuid
from pathlib import Path
from typing import Any

import chainlit as cl
import httpx
from chainlit.input_widget import Select, Slider, Switch


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config.json"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


frontend_cfg = load_config()
BOT_API_URL = frontend_cfg["bot"]["service_url"]
HTTP_TIMEOUT = float(frontend_cfg["http"]["timeout"])


def default_settings() -> dict[str, Any]:
    return {
        "show_sources": True,
        "show_stats": True,
        "show_history": False,
        "rag_k": 3,
        "appearance": "Comfortable",
    }


def get_settings() -> dict[str, Any]:
    settings = default_settings()
    settings.update(cl.user_session.get("settings") or {})
    return settings


async def send_settings() -> None:
    settings = get_settings()
    await cl.ChatSettings(
        [
            Switch(
                id="show_sources",
                label="Show RAG sources",
                initial=settings["show_sources"],
            ),
            Switch(
                id="show_stats",
                label="Show bot diagnostics",
                initial=settings["show_stats"],
            ),
            Switch(
                id="show_history",
                label="Show session history widget",
                initial=settings["show_history"],
            ),
            Slider(
                id="rag_k",
                label="Source documents",
                initial=settings["rag_k"],
                min=1,
                max=5,
                step=1,
            ),
            Select(
                id="appearance",
                label="Interface density",
                values=["Compact", "Comfortable", "Spacious"],
                initial_index=["Compact", "Comfortable", "Spacious"].index(
                    settings["appearance"]
                ),
            ),
        ]
    ).send()


def get_bot_session_id() -> str:
    session_id = cl.user_session.get("bot_session_id")
    if not session_id:
        session_id = cl.user_session.get("id") or str(uuid.uuid4())
        cl.user_session.set("bot_session_id", session_id)
    return str(session_id)


def normalize_sources(raw_sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for index, source in enumerate(raw_sources, start=1):
        metadata = source.get("metadata") or {}
        source_name = (
            metadata.get("source")
            or metadata.get("file")
            or metadata.get("path")
            or metadata.get("filename")
            or f"Document {index}"
        )
        title = Path(str(source_name)).name
        safe_metadata = {
            key: Path(str(value)).name
            if key in {"source", "file", "path", "filename"}
            else value
            for key, value in metadata.items()
        }
        normalized.append(
            {
                "title": title,
                "content": str(source.get("content") or ""),
                "metadata": safe_metadata,
            }
        )
    return normalized


def append_history(role: str, content: str) -> list[dict[str, str]]:
    history = cl.user_session.get("history") or []
    history.append({"role": role, "content": content})
    cl.user_session.set("history", history)
    return history


async def stream_answer(
    question: str,
    session_id: str,
    k: int,
    message: cl.Message,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Один запрос к bot_service с потоковым чтением SSE.

    Токены ответа LLM сразу пишутся в `message`, источники собираются из
    события `sources`. Возвращает (sources, has_context, error).
    """
    sources: list[dict[str, Any]] = []
    has_context = False
    error: str | None = None

    async def handle_event(event: str | None, data_lines: list[str]) -> None:
        nonlocal sources, has_context, error
        if not event or not data_lines:
            return
        data = json.loads("\n".join(data_lines))
        if event == "sources":
            has_context = bool(data.get("has_context"))
            sources = normalize_sources(data.get("sources") or [])
        elif event == "token":
            await message.stream_token(data.get("text", ""))
        elif event == "error":
            error = str(data.get("message") or "stream error")

    payload = {"question": question, "session_id": session_id, "k": k}
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        async with client.stream(
            "POST",
            BOT_API_URL,
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as response:
            response.raise_for_status()
            event: str | None = None
            data_lines: list[str] = []
            async for line in response.aiter_lines():
                if line == "":
                    await handle_event(event, data_lines)
                    event, data_lines = None, []
                    continue
                if line.startswith("event:"):
                    event = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:") :].strip())
            # Финальный фрейм на случай, если поток закончился без пустой строки.
            await handle_event(event, data_lines)

    return sources, has_context, error


@cl.on_chat_start
async def on_chat_start() -> None:
    cl.user_session.set("history", [])
    cl.user_session.set("settings", default_settings())
    await send_settings()
    await cl.Message(
        content=(
            "Ask a question. The bot streams its answer and the RAG sources "
            "in a single request."
        )
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, Any]) -> None:
    merged = default_settings()
    merged.update(settings)
    merged["rag_k"] = int(merged.get("rag_k") or 3)
    cl.user_session.set("settings", merged)
    await cl.Message(content="Interface settings updated.").send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    question = message.content.strip()
    if not question:
        await cl.Message(content="Please send a non-empty question.").send()
        return

    settings = get_settings()
    session_id = get_bot_session_id()
    append_history("user", question)

    answer_message = cl.Message(content="")
    await answer_message.send()

    started = time.perf_counter()
    async with cl.Step(name="Calling bot_service", type="tool") as step:
        step.input = question
        try:
            sources, has_context, error = await stream_answer(
                question,
                session_id,
                int(settings["rag_k"]),
                answer_message,
            )
        except Exception as exc:  # network / HTTP / parse errors
            sources, has_context, error = [], False, str(exc)
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        step.output = (
            f"Streamed answer with {len(sources)} source(s) in {elapsed_ms} ms."
        )

    if error:
        answer_message.content = (
            f"{answer_message.content}\n\nError: {error}".strip()
        )
    if not answer_message.content:
        answer_message.content = "The bot returned an empty answer."

    history = append_history("assistant", answer_message.content)

    elements: list[cl.Element] = []
    if settings["show_stats"]:
        elements.append(
            cl.CustomElement(
                name="BotStats",
                props={
                    "elapsedMs": elapsed_ms,
                    "hasContext": has_context,
                    "sourceCount": len(sources),
                    "messageCount": len(history),
                    "appearance": settings["appearance"],
                },
                display="inline",
            )
        )
    if settings["show_sources"] and sources:
        elements.append(
            cl.CustomElement(
                name="RagSources",
                props={"sources": sources, "appearance": settings["appearance"]},
                display="inline",
            )
        )
    if settings["show_history"]:
        elements.append(
            cl.CustomElement(
                name="SessionHistory",
                props={
                    "items": history[-8:],
                    "appearance": settings["appearance"],
                },
                display="inline",
            )
        )

    answer_message.elements = elements
    await answer_message.update()