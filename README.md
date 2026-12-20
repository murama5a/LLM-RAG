# RAG Knowledge Assistant Service
RAG Knowledge Assistant Service - сервис для поиска информации по документам с оценкой качества ответов и наблюдаемостью. Сервис отвечает на вопросы по загруженным документам, не выдумывая факты: ответ строится только на найденных фрагментах, а качество ответов измеряется при помощи RAGAS.

**TL;DR**: ключевое решение - замена реранкера на мультиязычный (`context_precision` 0.57 → 0.95, полные результаты в разделе "Эксперименты")

Сервис содержит в себе:
- модель `qwen3:8b` для генерации ответов + эмбеддинги `nomic-embed-text` с префиксами `search_document:` / `search_query:`
- reranker: `BAAI/bge-reranker-v2-m3`
- модель `qwen2.5:14b` для оценки ответов + эмбеддинги `BAAI/bge-m3`

RAG построен по следующей схеме:
```text
documents → ingestion (load + chunk) → vectorstore (embeddings + FAISS) → retrieval (top-k + reranking) → generation (LLM) → evaluation (RAGAS)
```
#### Сервисы:
- **ingestion**: загрузка документов в форматах `.pdf`/`.txt`/`.md`, нарезка на чанки с указанными значениями `chunk_size` и `chunk_overlap`
- **vectorstore**: построение/загрузка векторного хранилища FAISS
- **retrieval**: top-k поиск кандидатов, пересортировка кандидатов вторым более точным проходом
- **generation**: генерация финального ответа на основе контекста
- **evaluation**: оценка ответа при помощи RAGAS на основе подготовленного тестового набора
- **experiment**: запуск эксперимента Langfuse для оценки работы RAG на основе подготовленного тестового набора
- **model registry**: конфигурация LLM, эмбеддингов, реранкера; предоставляет модели остальным сервисам
- **evaluation buffer**: буфер для передачи оцениваемых данных из generation-эндпоинта в evaluation-эндпоинт
- **testset**: генерация тестового набора на основе чанков загруженного индекса

## Содержание
- [Технологии](#технологии)
- [Требования](#требования)
- [Установка](#установка)
- [Конфигурация](#конфигурация)
- [Запуск](#запуск)
- [Docker](#docker)
- [API](#api)
- [Ключевые решения](#ключевые-решения)
- [Ограничения](#ограничения)
- [Эксперименты](#эксперименты)

## Технологии
- [Python](https://www.python.org/)
- [Ollama](https://ollama.com/)
- [LangChain](https://www.langchain.com/)
- [FAISS](https://pypi.org/project/faiss/)
- [RAGAS](https://www.ragas.io)
- [Langfuse](https://langfuse.com/)

## Требования

Для установки и запуска проекта, необходим [Python](https://www.python.org/) v3.12.9+, предустановленные локальные модели [Ollama](https://ollama.com/), а также настроенное виртуальное окружение.

1. Установите Ollama, загрузите модели:
    ```sh
    ollama pull qwen3:8b
    ollama pull qwen2.5:14b
    ollama pull nomic-embed-text 
    ```
    > модель BAAI/bge-m3 скачается автоматически при первом запуске 

2. Создайте виртуальное окружение в папке вашего проекта:
    - Linux / macOS:
    ```sh
    python3 -m venv .venv
    ```
    - Windows (PowerShell/CMD)
    ```sh
    python -m venv .venv
    ```

3. Активируйте окружение:
    - Linux/macOS (Bash/Zsh):
    ```sh
    source .venv/bin/activate
    ```
    - Windows (PowerShell):
    ```PowerShell
    .venv\Scripts\Activate.ps1
    ```
    - Windows (CMD):
    ```cmd
    .venv\Scripts\activate.bat
    ```

## Установка
Для установки зависимостей, выполните команду:
```sh
pip install -r requirements.txt
```

## Конфигурация

Конфигурационные файлы сервиса находятся в директории `src/config/`:
- `src/config/config.yaml`: содержит конфигурационные параметры моделей 
- `src/config/.env`: содержит параметры инфраструктуры и секреты

`src/config/.env` должен иметь следующую структуру:

```env
# - Docker: http://host.docker.internal:11434
# - Local:  http://localhost:11434
OLLAMA_BASE_URL="http://host.docker.internal:11434"

# Hugging Face token (https://huggingface.co/settings/tokens)
HF_TOKEN="your_huggingface_token"

# Langfuse (https://cloud.langfuse.com → Settings → API Keys)
LANGFUSE_SECRET_KEY="your_secret_key"
LANGFUSE_PUBLIC_KEY="your_public_key"
LANGFUSE_BASE_URL="https://cloud.langfuse.com"
LANGFUSE_TIMEOUT=2

#prompts
#src/core/prompts/
ACTIVE_PROMPT="chat"

#testsets
#ground_truth/
ACTIVE_TESTSET="testset"
```
Конфигурационный файл **обязательно** должен содержать следующие поля:
 - `OLLAMA_BASE_URL`: для запуска сервиса из docker-контейнера (для локальных запусков можно исключить из конфига, будет использоваться значение по умолчанию из `settings`)
 - `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_BASE_URL`, `LANGFUSE_TIMEOUT`: для работы Langfuse
 > `LANGFUSE_BASE_URL`: при использовании **облачной версии** Langfuse необходимо указать значение "https://cloud.langfuse.com", если Langfuse **развернут на собственных серверах**, необходимо указать адрес вашего хоста \
 > `LANGFUSE_TIMEOUT`: таймаут (в секундах) для `auth_check()` в `/health`. Если Langfuse недоступен, эндпоинт не будет отвечать дольше указанного времени
 - `ACTIVE_PROMPT`: для генеративной LLM
 - `ACTIVE_TESTSET`: для оценки ответа генеративной LLM (референс)
 - `HF_TOKEN`: для доступа к ресурсам платформы Hugging Face

## Запуск

Для локального запуска выполните команду:
```sh
fastapi run src/main.py
```
или
```sh
uvicorn src.main:app
```

## Docker
Для создания образа Docker и запуска сервиса в контейнере выполните команду:
```sh
docker compose --env-file src/config/.env up --build
```

## API
* **GET** `/health`
* **Описание:** возвращает информацию о текущем состоянии сервиса

#### Пример запроса (cURL):
```bash
curl http://127.0.0.1:8000/api/v1/health
```

#### Пример ответа, status = 'healthy' (`200 OK`):
```json
{
    "status": "healthy",
    "version": "1.0.0",
    "environment": "dev",
    "services": {
        "ingestion": {
            "type": "service",
            "version": "1.0.0",
            "status": "healthy",
            "details": {
                "supported_formats": [
                    ".txt",
                    ".md",
                    ".pdf"
                ],
                "total_available": 1,
                "available_sources": [
                    "progit.pdf"
                ]
            }
        },
        "vectorstore": {
            "type": "FAISS",
            "version": "1.15.1",
            "status": "healthy",
            "details": {
                "index_chunks": 1296
            }
        },
        "model_registry": {
            "type": "service",
            "version": "1.0.0",
            "status": "healthy",
            "details": {
                "generation_llm": {
                    "model": "qwen3:8b",
                    "family": "qwen3",
                    "parameter_size": "8.2B",
                    "quantization_level": "Q4_K_M"
                },
                "evaluation_llm": {
                    "model": "qwen2.5:14b",
                    "family": "qwen2",
                    "parameter_size": "14.8B",
                    "quantization_level": "Q4_K_M"
                },
                "generation_embeddings": {
                    "model": "nomic-embed-text",
                    "family": "nomic-bert",
                    "parameter_size": "137M",
                    "quantization_level": "F16"
                },
                "evaluation_embeddings": {
                    "model": "BAAI/bge-m3",
                    "family": "SentenceTransformer",
                    "embedding_dimension": 1024,
                    "max_seq_length": 8192,
                    "device": "cpu"
                },
                "reranker": {
                    "model": "BAAI/bge-reranker-v2-m3",
                    "details": {
                        "max_length": 8192,
                        "device": "cpu"
                    }
                }
            }
        },
        "observer": {
            "type": "Langfuse",
            "version": "5.0.4",
            "status": "healthy"
        }
    }
}
```

#### Пример ответа, status = 'degraded' (`200 OK`):
```json
{
    "status": "degraded",
    "version": "1.0.0",
    "environment": "dev",
    "services": {
        "ingestion": {
            "type": "service",
            "version": "1.0.0",
            "status": "healthy",
            "details": {
                "supported_formats": [
                    ".txt",
                    ".md",
                    ".pdf"
                ],
                "total_available": 0
            }
        },
        "vectorstore": {
            "type": "FAISS",
            "version": "1.15.1",
            "status": "degraded",
            "details": {
                "index_chunks": 1296
            },
            "description": "warning: index loaded, but sources not found, index rebuild is not available"
        },
        "model_registry": {
            "type": "service",
            "version": "1.0.0",
            "status": "healthy",
            "details": {
                "generation_llm": {
                    "model": "qwen3:8b",
                    "family": "qwen3",
                    "parameter_size": "8.2B",
                    "quantization_level": "Q4_K_M"
                },
                "evaluation_llm": {
                    "model": "qwen2.5:14b",
                    "family": "qwen2",
                    "parameter_size": "14.8B",
                    "quantization_level": "Q4_K_M"
                },
                "generation_embeddings": {
                    "model": "nomic-embed-text",
                    "family": "nomic-bert",
                    "parameter_size": "137M",
                    "quantization_level": "F16"
                },
                "evaluation_embeddings": {
                    "model": "BAAI/bge-m3",
                    "family": "SentenceTransformer",
                    "embedding_dimension": 1024,
                    "max_seq_length": 8192,
                    "device": "cpu"
                },
                "reranker": {
                    "model": "BAAI/bge-reranker-v2-m3",
                    "details": {
                        "max_length": 8192,
                        "device": "cpu"
                    }
                }
            }
        },
        "observer": {
            "type": "Langfuse",
            "version": "5.0.4",
            "status": "healthy"
        }
    }
}
```

#### Пример ответа, status = 'unhealthy' (`200 OK`):
```json
{
    "status": "unhealthy",
    "version": "1.0.0",
    "environment": "dev",
    "services": {
        "ingestion": {
            "type": "service",
            "version": "1.0.0",
            "status": "healthy",
            "details": {
                "supported_formats": [
                    ".pdf",
                    ".md",
                    ".txt"
                ],
                "total_available": 1,
                "available_sources": [
                    "progit.pdf"
                ]
            }
        },
        "vectorstore": {
            "type": "FAISS",
            "version": "1.15.1",
            "status": "unhealthy",
            "details": {
                "index_chunks": 0
            },
            "description": "index not loaded, rebuild required"
        },
        "model_registry": {
            "type": "service",
            "version": "1.0.0",
            "status": "degraded",
            "details": {
                "generation_llm": "unable to fetch data",
                "evaluation_llm": "unable to fetch data",
                "generation_embeddings": "unable to fetch data",
                "evaluation_embeddings": {
                    "model": "BAAI/bge-m3",
                    "family": "SentenceTransformer",
                    "embedding_dimension": 1024,
                    "max_seq_length": 8192,
                    "device": "cpu"
                },
                "reranker": {
                    "model": "BAAI/bge-reranker-v2-m3",
                    "details": {
                        "max_length": 8192,
                        "device": "cpu"
                    }
                }
            }
        },
        "observer": {
            "type": "Langfuse",
            "version": "5.0.4",
            "status": "healthy"
        }
    }
}
```

* **POST** `/index/rebuild`
* **Описание:** пересобирает индекс на основе загруженных документов

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/index/rebuild \
  -H "Content-Type: application/json" \
  -d '{
        "batch_size": 64,
        "chunk_size": 1000,
        "chunk_overlap": 200
      }'
```

> **CMD (Windows):** используйте экранирование `\"` или сохраните тело в файл и передайте через `-d @body.json` \
> **Git Bash (Windows):** если возникают проблемы с кодировкой, используйте файл: `curl -X POST ... -d @body.json`


Параметры `batch_size`, `chunk_size` и `chunk_overlap` являются необязательными, поэтому если передать в запрос пустое тело, то пересборка индекса будет выполнена со значениями параметров, указанными в `src/config/config.yaml`.

#### Пример ответа (`200 OK`):
```json
{
    "status": "rebuilt",
    "total_chunks": 1296,
    "total_pages_loaded": 541,
    "loaded_sources": {
        "your_source_name.pdf": 541
    },
    "failed_sources": {
        "failed_source_name.txt": "skipping reason"
    }
}
```
> `failed_sources` - опционален и не будет отображаться в случае, если ни одного источника пропущено не было

#### Пример ответа (`400 Bad Request`):
```json
{
    "detail": "unable to build the index, try to change chunking settings or load another docs",
    "code": "INDEX_NOT_BUILT"
}
```

* **POST** `/query`
* **Описание:** отправляет запрос в RAG, возвращает сгенерированный ответ на основе контекста

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "ваш вопрос", "reasoning": true}'
```

В запрос также в качестве параметра можно передать имя промпта, чтобы использовать его в качестве основного при генерации ответа. Если промпт в запросе явно не указан, по умолчанию используется тот, что указан в `.env` в качестве `ACTIVE_PROMPT`.

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "ваш вопрос", "prompt": "your_prompt"}'
```

#### Пример ответа (`200 OK`):
```json
{
    "request_id": "lc_run--01a1df1c-69ff-7aa0-b252-6a8150f44384-0",
    "answer": "ответ на ваш вопрос",
    "generated_at": "2026-11-15T12:09:22.783559Z",
    "timings": {
        "retrieval_ms": 6205,
        "reranking_ms": 2154,
        "prompt_ms": 1,
        "generation_ms": 8638,
        "total_ms": 16998
    },
    "chunk_relevancy": "high",
    "sources": [
        {
            "document": "название документа",
            "page_number": "1",
            "chunk_index": 0,
            "reranker_score": 0.9999,
            "relative_score": 1.0,
            "chunk": "фрагмент текста, находящийся в топ-1 чанке..."
        },
        {
            "document": "название документа",
            "page_number": "2",
            "chunk_index": 1,
            "reranker_score": 0.9998,
            "relative_score": 0.999,
            "chunk": "фрагмент текста, находящийся в топ-2 чанке..."
        }
    ]
}
```

#### Пример ответа (`503 Service Unavailable`):
```json
{
    "detail": "generation LLM/embeddings provider is unavailable",
    "code": "OLLAMA_UNAVAILABLE"
}
```

* **POST** `/eval/run`
* **Описание:** оценивает ранее сгенерированный ответ по `request_id` при помощи RAGAS, возвращает метрики качества

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/eval/run \
  -H "Content-Type: application/json" \
  -d '{"request_id": "lc_run--01a1df1c-69ff-7aa0-b252-6a8150f44384-0"}'
```

#### Пример ответа (`200 OK`):
```json
{
    "request_id": "lc_run--01a1df1c-69ff-7aa0-b252-6a8150f44384-0",
    "judge_model": "qwen2.5:14b",
    "evaluated_at": "2026-10-23T18:59:53.708726Z",
    "metrics": {
        "faithfulness": 1.0,
        "answer_relevancy": 0.6933,
        "context_precision": 0.7,
        "context_recall": 1.0
    }
}
```
В запрос также в качестве параметра можно явно передать список необходимых вам метрик. По умолчанию (если параметр явно не указан) оценка ответа будет производиться согласно полному набору метрик.

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/eval/run \
  -H "Content-Type: application/json" \
  -d '{
        "request_id": "lc_run--01a1df1c-69ff-7aa0-b252-6a8150f44384-0", 
        "metrics": ["answer_relevancy", "context_recall"]
      }'
```

#### Пример ответа (`200 OK`):
```json
{
    "request_id": "lc_run--01a1df1c-69ff-7aa0-b252-6a8150f44384-0",
    "judge_model": "qwen2.5:14b",
    "evaluated_at": "2026-10-23T18:59:53.708726Z",
    "metrics": {
        "answer_relevancy": 0.6933,
        "context_recall": 1.0
    }
}
```

#### Пример ответа (`404 NOT FOUND`):
```json
{
    "detail": "request with the provided ID not found",
    "code": "REQUEST_ID_NOT_FOUND"
}
```

* **POST** `/eval/experiment`
* **Описание:** запускает эксперимент в Langfuse на основе заданного датасета

Если датасет предварительно не загружен в Langfuse, то он будет сгенерирован автоматически. Название датасета должно полностью совпадать с названием тестового набора, который будет выбран в качестве основы для его генерации.

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/eval/experiment \
  -H "Content-Type: application/json" \
  -d '{"dataset": "dataset_name"}'
```

В запрос также в качестве параметров можно передать промпт и список метрик. Если промпт и метрики явно не указаны, эксперимент будет запущен с промптом, указанным в `.env` в качестве `ACTIVE_PROMPT` и оценка будет произведена согласно полному набору метрик.

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/eval/experiment \
  -H "Content-Type: application/json" \
  -d '{
        "dataset": "dataset_name",
        "prompt": "your_prompt",
        "metrics": ["context_recall"]
      }'
```

#### Пример ответа (`200 OK`):
```json
{
    "status": "running",
    "started_at": "2026-12-06T09:26:14.335798Z",
    "run_name": "experiment--6d73365d-d3ad-4f14-a95c-681da6a10564"
}
```

#### Пример ответа (`404 Not Found`):
```json
{
    "detail": "testset not found: non_existing_testset_name",
    "code": "TESTSET_NOT_FOUND"
}
```

* **POST** `/testset/generate`
* **Описание:** генерирует тестовый набор на основе загруженных в индекс документов

#### Пример запроса (cURL):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/testset/generate \
  -H "Content-Type: application/json" \
  -d '{
        "testset_name": "your_testset_name",
        "chunks_range": 200,
        "testset_size": 10
      }'
```

Параметр `testset_name` в запросе **обязателен**, параметры `chunks_range` и `testset_size` **опциональны**. Если не указать значение `testset_size`, то запрос выполнится с учетом значения, указанного в `src/config/config.yaml`. Если не указать значение параметра `chunks_range`, для генерации тестового набора будут использованы все чанки из индекса.

#### Пример ответа (`200 OK`):
```json
{
    "status": "created",
    "created_at": "2026-12-06T09:39:20.051964Z",
    "testset_name": "your_testset_name"
}
```

#### Пример ответа (`400 Bad Request`):
```json
{
    "detail": "testset already exists: your_testset_name",
    "code": "TESTSET_ALREADY_EXISTS"
}
```

## Ключевые решения
- `chunk_size` зависит от размера документа: оптимальные значения для документов небольшого размера - 300-500, для более объемных документов - 1000-1500. Слишком маленькие чанки теряют контекст, слишком большие - размывают эмбеддинги
- двухступенчатый поиск релевантных чанков: bi-encoder (FAISS) для быстрого поиска top-50, cross-encoder для реранка top-5, т.к. для RAG полнота (context_recall) важнее точности (context_precision), потому что модель может отфильтровать нерелевантные чанки, но не может восстановить пропущенную информацию
- для проверки адекватности поиска релевантных чанков нужен документ на 50+ страниц: документы небольшого размера (например, резюме) дают ~5 чанков при `chunk_size=1000`. `top_k_retrieve=50` возвращает все чанки, а реранкер при `top_k_final=5` выбирает из всех 5 чанков, то есть не фильтрует
- значения параметров `temperature=0.1`, `top_p=0.8`, `top_k=20` для RAG-генерации помогают снизить галлюцинации и сделать ответы более детерминированными
- изначально qwen3:8b использовался одновременно и в роли генератора, и в роли судьи, поэтому модель не ловила собственные галлюцинации. Замена судьи на qwen2.5:14b с `temperature=0` дала осмысленные метрики (self-preference bias при этом полностью не исключен, т.к. судья и генератор все еще принадлежат к одному семейству моделей)
- Langfuse используется для трассировки поиска релевантных чанков и генерации ответа на основе контекста, а также для привязки RAGAS-метрик к конкретным запросам при помощи trace_id
- `CallbackHandler` создаётся лениво (через `lru_cache` на модульной функции чтобы избежать удержания `self` в кэше, что может привести к утечке памяти), потому что в Langfuse SDK v5 используется глобальный клиент. Если создать его до инициализации Langfuse, `CallbackHandler` падает с ошибкой `public_key not set`
- установка значения `reasoning_effort="none"` для `llm_factory` при генерации тестового набора помогла стабилизировать структурированный ответ модели (в противном случае могли возникнуть проблемы с RAGAS при парсинге JSON)
- для снижения галлюцинаций добавлено условие завершения работы RAG-пайплайна (guard clause): если значение `max(reranker_score)` среди найденных чанков ниже значения `low_threshold`, LLM не вызывается и возвращается фиксированный ответ *"В контексте нет ответа."*

## Ограничения
- недетерминированность qwen3:8b: при `temperature=0.1` метрики между прогонами на одном тестовом наборе расходятся на ±0.1, в связи с чем RAGAS на Ollama нестабилен
- абсолютные значения `reranker_score` для `bge-reranker-v2-m3` зависят от вопроса: для более общих вопросов top-1 чанк обычно принимает значение оценки `~0.99`, для более узконаправленных вопросов оценки top-1 чанка могут принимать значения `0.2-0.4` даже если чанк релевантен
- при **высоких** значениях `low_threshold` "мусорные" чанки будут фильтроваться, но при фильтрации могут быть пропущены релевантные чанки, содержащие ответ на узконаправленные вопросы (модель будет отвечать, что в контексте нет ответа, хотя на самом деле он может там находиться, даже частично); при **низких** значениях `low_threshold` в контекст могут попасть нерелевантные чанки и модель может начать галлюцинировать. В текущей реализации выбраны значения `low_threshold = 0.1`, `relative_threshold = 0.5`, `strong_threshold = 0.5`, что позволяет модели отвечать на узконаправленные вопросы ценой попадания нерелевантных чанков в контекст


## Эксперименты

### Документы небольшого размера

Для первоначальной проверки пайплайна использовался документ небольшого размера (резюме, 5 страниц, тестовый набор из 10 вопросов), модель реранкера - `cross-encoder/ms-marco-MiniLM-L-6-v2`.

| temperature | faithfulness | answer_relevancy | context_precision | context_recall |
| :---------: | :----------: | :--------------: | :---------------: | :------------: |
| 0.3         | 0.93         | 0.63             | 0.53              | 0.91           |
| 0.1         | 0.99         | 0.62             | 0.64              | 0.95           |

После очистки документа от "мусорных" данных (водяные знаки, сноски и т.п.):

| temperature | faithfulness | answer_relevancy | context_precision | context_recall |
| :---------: | :----------: | :--------------: | :---------------: | :------------: |
| 0.1         | 1.00         | 0.61             | 0.60              | 1.00           |

**Вывод:** на документе небольшого размера реранкер не является узким местом: поиск релевантных чанков возвращает все 5 чанков, и `ms-marco` справляется. Чем ниже значение параметра `temperature`, тем лучше средние значения оценок практически для всех метрик.

### Документы большого размера ([Pro Git Book](https://git-scm.com/book/ru/v2))

Результат при переходе на реальный документ (Pro Git Book, страницы 10–531, тестовый набор из 15 вопросов) с тем же реранкером `ms-marco`:

| метрика           | min (> 0) | max (< 1) | avg   |
| :---------------- | :-------: | :-------: | :---: |
| answer_relevancy  | 0.8       | 0.94      | 0.42  |
| context_precision | 0.2       | 0.87      | 0.57  |
| context_recall    | 0.4       | 0.67      | 0.40  |
| faithfulness      | 0.14      | 0.83      | 0.31  |

**Проблема:** ~50% ответов модели - "В контексте нет ответа/информации": модель либо не находила нужные чанки, либо находила "мусор". Включение режима рассуждений (`reasoning = true`) дает лишь небольшой прирост для `faithfulness` (avg 0.31 → 0.46), но не решает проблему.

**Причина:** `ms-marco-MiniLM-L-6-v2` обучен на английском языке и плохо работает на русском. Это не так заметно на документе небольшого размера, т.к. в этом случае все чанки релевантны, зато довольно критично проявляется при работе с документами большего размера.

### Решение: замена реранкера на `BAAI/bge-reranker-v2-m3`

Результат после замены реранкера, оптимизации тестового набора и доработки промпта (тестовый набор из 12 вопросов, `reasoning = false`):

| метрика           | min (> 0) | max (< 1) | avg   |
| :---------------- | :-------: | :-------: | :---: |
| answer_relevancy  | 0.69      | 0.99      | 0.85  |
| context_precision | 0.5       | 0.95      | 0.95  |
| context_recall    | 0.4       | 0.75      | 0.88  |
| faithfulness      | 0.33      | 0.93      | 0.89  |

**Вывод:** замена модели реранкера - ключевое решение: средние значения оценок для всех метрик выросли, модель стала отвечать на все вопросы. Включение режима рассуждений (`reasoning = true`) не меняет общей картины, т.к. поиск релевантных чанков перестал быть узким местом.