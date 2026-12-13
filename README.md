# excercise-advanced-rag

RAG demo with three services: search API, bot API, and Chainlit web UI.

## Requirements

- Docker and Docker Compose
- Python 3.11 with `uv` for local document indexing
- Local Ollama-compatible LLM. Configure it in `src/bot/config.json`:
  - `llm.provider_host`, for example `127.0.0.1:11434`
  - `llm.model_name`, for example `local-qwen`

## Index Documents

Put source documents into `documents/`, then build the Chroma index.

Supported document formats:

- `.txt`: plain text or markdown-like text with headings
- `.pdf`: parsed page by page
- `.xml`: MediaWiki-style dumps/articles
- `.html`: split by HTML headings

Documents can be placed directly in `documents/` or in nested folders inside it.

```bash
uv venv
uv pip install -r src/rag/requirements.txt
./index_documents.sh
```

To rebuild the collection from scratch:

```bash
./index_documents.sh --recreate
```

The first indexing run can download the embedding model into `.cache/huggingface`.
After rebuilding the index with `--recreate`, restart `search-api` so it reopens the Chroma collection.

## Search Ranking

Search first retrieves candidates by vector similarity, then reranks them with a freshness score based on the document date. Final score is:

```text
score = relevance_score * decay_score
```

The document date is stored in Chroma metadata and can come from the file name, document metadata, or the parsed document content depending on the format. Freshness settings are configured in `src/rag/config.json`.

## Run

```bash
./start.sh
```

Open the UI at http://127.0.0.1:8000.

Default service ports:

- RAG API: `127.0.0.1:8080`
- Bot API: `127.0.0.1:8081`
- Web UI: `127.0.0.1:8000`

Service settings live in `src/rag/config.json`, `src/bot/config.json`, and `src/frontend/config.json`.

====================================================================

Отчет по домашнему заданию.

1. Кусок кода, демонстрирующий, как именно вы извлекаете и прикрепляете метаданные (номера страниц) при парсинге PDF.
```
src/rag/document_parser.py функция _load_pdf(...)
Сначала пытаемся найти дату непосредственно в названии файла, затем в pdf.metadata.get("creationDate"), затем в pdf.metadata.get("modDate")  
```

2. Текст итогового системного промпта.
```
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
```
Ответ пользователю отдаётся в потоковом виде. <<<SOURCES_JSON>>> - специальный маркер, благодаря которому источники в структурированном виде отделяются от потокового ответа пользователю. Исходники клиентское приложение форматирует специальным образом.

3. Логи тестирования
См. директорию report/*

4. Вывод
Для того чтобы получить систему, дающую качественные ответы на вопросы, необходимо правильно подготавливать сохраняемые документы.
Например, если мы опираемся при отделении актуальной информации от устаревшей на дату, очень важно корректно извлекать правильную дату для реранкинга документов после получения ответа от БД.
В данной работе эксперименты проводились над txt (вымыленные корпоративные правила), pdf (сгенерированные автоматически из корпуса статей lenta.ru), а также xml документы - статьи Википедии.
В ходе экпериментов стало видно, что характер хранимого документа сильно влияет на желательную работу с датой. Если в случае новостной статьи или коропоративного правила, очень удобно брать время публикации документа, для определения актуальности, то в случае статьи на википедии это МОЖЕТ быть полезным, но очень плохо себя показывает, если статья описывает некоторую историческую хронологию: какую брать дату? Публикации? Тогда статья об экономических реформах 19-го века в теории может оказаться выше в выдаче, чем статья о реформах 21-го века, в зависимости от даты их публикации. А если брать дату из статьи, то какую, ведь их там может быть десятки?
Также для поддержки сложных запросов, состоящих из более одного утверждения, следует также определенным образом подготавливать запрос, чтобы не "размывать" итоговый вектор.

В рамках данной работы сделано:
1. Сохранение различных документов с метаданными.
2. Поиск документов по косинусному расстоянию
3. Коррекция итогового score с учетом экспоненциального затухания (как это описано применительно к elastic search). S = exp(λ * max(0, |value - origin| - offset)). S - корректирующий score, на который будет умножен score, полученный из косинусного расстояния. origin - это самая свежая дата документа в выборке, и для неё корректирующий score всегда будет равен 1. Для всех остальных дат он будет меньше 1.
4. Далее из N найденных документов (по умолчанию 10) возвращаем K наиболее подходящих (по умолчанию 3)
5. LLM на основании этих документов генерирует ответ
6. Web интерфейс отображает ответ с отформатированными ссылками на документы

Скриншоты с запросами / ответами модели:
1. report/01 - Простой запрос - ответ верный.png
2. report/02 - Простой запрос более старой информации - ответ верный.png
3. report/03 - Сложный запрос - ответ верный.png
4. report/04 - Галлюцинация - модель взяла данные из пиратского кодекса, но не приложила источник.png
5. report/05 - Много фактов для маленькой модели. Забыла что пользователь спросил на русском.png

Чего не хватает:
1. Подготовка запроса пользователя (разбиение на подзапросы)
2. Более тщательный парсинг и вычленение метаданных и статей википедии (нужен принципиально другой подход, нежели к новостным публикациям или корпоративным правилам)
3. Лучше использовать opensource библиотеку для RAG, так как приходится писать очень много обвязок. 
