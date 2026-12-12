# Sistema Intelligence: agentes con RAG, API y trazas

Entrega final del programa AI Engineering. Es un sistema que responde consultas sobre productos combinando tres fuentes: las **reseñas de clientes** de un catálogo, una **base documental** (manuales, garantía, devoluciones y soporte) y **cálculos** sobre esos datos.

Un **supervisor** en LangGraph delega en un **investigador**, que consulta el catálogo y busca en la documentación con RAG híbrido (BM25 + Pinecone), y en un **analista**, que calcula estadísticas y sentimiento. Un **validador** determinista revisa la coherencia antes de que un **redactor** responda con las fuentes citadas.

Todo corre detrás de una **API FastAPI asíncrona**: las tareas se encolan en **Redis**, un worker ejecuta el grafo con **checkpoints en Redis**, y cada ejecución deja una traza en **Arize Phoenix**. Las conversaciones sobreviven a un reinicio, y publicar un informe exige **aprobación humana**. Se levanta con `docker compose up`.

## Arquitectura

```mermaid
flowchart LR
    client([Cliente]) -->|POST /tasks| api[FastAPI]
    api -->|job PENDING + cola| redis[(Redis)]
    api -->|202 + job_id| client
    client -->|GET /tasks/id| api
    worker[Worker asíncrono] -->|BRPOP| redis
    worker --> graph[Grafo LangGraph]
    graph -->|checkpoints por conversación| redis
    graph --> sqlite[(SQLite<br/>catálogo y reseñas)]
    graph --> rag[RAG híbrido<br/>BM25 + Pinecone]
    rag --> pinecone[(Pinecone<br/>Serverless)]
    graph -.->|spans OpenInference| phoenix[(Arize Phoenix)]
    client -->|POST /tasks/id/approve| api
```

| Capa | Carpeta | Responsabilidad |
|---|---|---|
| API | `app/main.py`, `app/schemas.py` | Contratos HTTP validados con Pydantic; nunca ejecuta el grafo dentro de una petición |
| Cola y estado | `app/jobs.py`, `app/worker.py` | Trabajos en Redis, worker concurrente y paso a `FAILED` ante excepciones |
| Grafo | `app/graph/` | Estado compartido, construcción del grafo y aprobación humana |
| Agentes | `app/agents/` | Supervisor, investigador, analista, validador y redactor |
| Herramientas | `app/tools/` | Catálogo, documentación y cálculo, con entradas y salidas Pydantic |
| Conocimiento | `app/rag/` | Fragmentación, ingesta incremental en Pinecone y recuperación híbrida |
| Dominio | `app/domain/` | Acceso de solo lectura al catálogo y cálculos estadísticos |
| Configuración | `app/settings.py`, `app/llm.py` | Variables de entorno validadas y modelos por rol |
| Observabilidad | `app/observability.py` | Phoenix o LangSmith, y metadatos de cada ejecución |

### De dónde sale cada pieza

| Módulo | Qué aporta al sistema |
|---|---|
| M1: interfaz asíncrona | `app/llm.py`: el proveedor se elige por configuración, con clientes asíncronos y `max_retries=0` |
| M2: LCEL y validación | Salidas estructuradas con Pydantic, reintentos selectivos con backoff y respaldo por defecto |
| M3: RAG local | Chunking por tokens, prompt "filtro de veracidad" y fuentes tomadas de los metadatos, no del texto del LLM |
| M4: RAG en Pinecone | Recuperación híbrida BM25 + Pinecone, ingesta idempotente y metadatos estrictos, ahora asíncronos y como herramienta del investigador |
| M5: agente ReAct | Subgrafo ReAct de cada especialista, con `RemainingSteps` y errores de herramientas devueltos al modelo |
| M6: multi-agente | Supervisor, contratos, validador determinista y escritura aislada en el estado |
| M7: producción | API, cola y estado en Redis, checkpoints `AsyncRedisSaver`, aprobación humana y trazas |

## Grafo de agentes

Diagrama generado con `graph.get_graph().draw_mermaid()`, con las condiciones agregadas a las aristas punteadas:

```mermaid
graph TD;
	__start__([__start__])
	start_turn(start_turn)
	supervisor(supervisor)
	researcher(researcher)
	analyst(analyst)
	validator(validator)
	synthesizer(synthesizer)
	human_approval(human_approval)
	publisher(publisher)
	__end__([__end__])
	__start__ --> start_turn;
	start_turn --> supervisor;
	supervisor -.->|researcher| researcher;
	supervisor -.->|analyst| analyst;
	supervisor -.->|finish| validator;
	researcher --> supervisor;
	analyst --> supervisor;
	validator -.->|rechazado y quedan pasos| supervisor;
	validator -.->|aprobado o sin pasos| synthesizer;
	synthesizer -.->|publicar = false| __end__;
	synthesizer -.->|publicar = true| human_approval;
	human_approval -.->|aprobado| publisher;
	human_approval -.->|rechazado| __end__;
	publisher --> __end__;
```

| Nodo | Qué hace | Escribe en el estado |
|---|---|---|
| `start_turn` | Abre un turno de la conversación y reinicia los contadores del turno | `turn`, `supervisor_steps`, `validation`, `final_answer` |
| `supervisor` | Decide quién actúa con una decisión estructurada y una rúbrica; no busca ni calcula | `next_agent`, `instruction` |
| `researcher` | Agente ReAct con `buscar_producto`, `obtener_resenas` y `buscar_documentacion` | `research` (productos y fragmentos, versionado) |
| `analyst` | Agente ReAct con `estadisticas_calificaciones` y `sentimiento_resenas` | `analysis` (con la versión de investigación usada) |
| `validator` | Comprobaciones deterministas, sin LLM | `validation` |
| `synthesizer` | Respuesta estructurada con citas `[n]` a los fragmentos | `final_answer`, `sources` |
| `human_approval` | `interrupt()`: pausa hasta la decisión humana | `approval` |
| `publisher` | Publica el informe en Redis: la única acción con efectos externos | `published` |

Todos los nodos agregan su aporte, con el número de turno, a `contributions`.

## Puesta en marcha

Requisitos: Docker, una clave de LLM (Anthropic u OpenAI) y una clave gratuita de Pinecone. Ollama también funciona sin clave.

```bash
cp .env.example .env        # en Windows: copy .env.example .env; luego completa ANTHROPIC_API_KEY y PINECONE_API_KEY
docker compose up --build
```

Con esa sola instrucción se levantan tres servicios:

| Servicio | Dirección | Para qué |
|---|---|---|
| API | http://localhost:8000/docs | Documentación interactiva de los endpoints |
| Arize Phoenix | http://localhost:6006 | Trazas, latencia, tokens y costo de cada ejecución |
| Redis 8 | `localhost:6379` | Cola, estado de los trabajos y checkpoints |

La primera vez tarda unos minutos: construye la imagen (PyTorch en versión CPU), descarga el modelo de embeddings, crea el índice en Pinecone si no existe y sube la base documental. Los arranques siguientes no vuelven a vectorizar lo que ya está en el índice.

**Sin Docker para la API** (Redis y Phoenix en contenedores):

```bash
docker compose up -d redis phoenix
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

El worker corre dentro de la API. Para correrlo como proceso aparte, define `RUN_WORKER_IN_API=false` y ejecuta `python -m app.worker`.

### Variables de entorno

Ningún modelo ni índice está escrito en el código: todo sale de `.env`. `app/settings.py` lo valida con Pydantic al arrancar y, si falta algo, se detiene con un mensaje claro.

| Variable | Descripción | Ejemplo o valor por defecto |
|---|---|---|
| `LLM_PROVIDER` | `anthropic`, `openai` u `ollama` | `anthropic` |
| `SUPERVISOR_MODEL` / `WORKER_MODEL` | Modelo del supervisor y de los especialistas | `claude-sonnet-5-5` / `claude-haiku-5-5` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Clave del proveedor; obligatoria según `LLM_PROVIDER` | — |
| `OLLAMA_BASE_URL` | Servidor de Ollama | — |
| `PINECONE_API_KEY` | Clave de Pinecone | — |
| `PINECONE_INDEX_NAME` / `PINECONE_NAMESPACE` | Índice Serverless y partición de la base documental | `sistema-inteligencia-e5` / `base-documental` |
| `PINECONE_CLOUD` / `PINECONE_REGION` | Ubicación del índice | `aws` / `us-east-1` |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | Modelo de embeddings y su dimensión, que se comprueba al arrancar | `huggingface` / `intfloat/multilingual-e5-small` / `384` |
| `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_PASSAGE_PREFIX` | Prefijos que pide el modelo e5 | `"query: "` / `"passage: "` |
| `INGEST_ON_STARTUP` | Sincroniza la base documental con Pinecone al arrancar | `true` |
| `REDIS_URL` | Conexión a Redis; Docker Compose la reemplaza por el servicio `redis` | `redis://localhost:6379/0` |
| `WORKER_CONCURRENCY` / `RUN_WORKER_IN_API` / `JOB_TTL_S` | Paralelismo, ubicación del worker y vida de los trabajos | `5` / `true` / `604800` |
| `TRACING_BACKEND` | `phoenix`, `langsmith` o `none` | `phoenix` |
| `PHOENIX_COLLECTOR_ENDPOINT` / `PHOENIX_PROJECT_NAME` | Colector OTLP y proyecto de Phoenix | `http://localhost:6006/v1/traces` / `sistema-inteligencia` |
| `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | Solo si `TRACING_BACKEND=langsmith` | — |

## API

| Método y ruta | Qué hace | Respuesta |
|---|---|---|
| `POST /tasks` | Valida, registra el trabajo como `PENDING` y lo encola. Con `conversacion_id` continúa una conversación | `202` con `job_id` y `conversacion_id`; `409` si la conversación ya tiene un trabajo activo |
| `GET /tasks/{job_id}` | Estado, respuesta, fuentes citadas y delegación del turno | `200` o `404` |
| `POST /tasks/{job_id}/approve` | Registra la decisión humana y encola la reanudación | `202`; `409` si no espera aprobación o ya se decidió |
| `GET /conversations/{id}` | Turnos de la conversación, leídos del checkpointer | `200` o `404` |
| `GET /reports/{job_id}` | Informe publicado tras la aprobación | `200` o `404` |
| `GET /health` | Conexión con Redis | `200` o `503` |

Estados de un trabajo: `PENDING → RUNNING → DONE | FAILED`, y `RUNNING → WAITING_APPROVAL → (approve) → PENDING → RUNNING → DONE`.

```bash
curl -X POST http://localhost:8000/tasks -H "Content-Type: application/json" -d "{\"solicitud\": \"Los Nimbus Pro dejaron de funcionar al mes. ¿Qué dicen las reseñas y qué cubre la garantía?\"}"
curl http://localhost:8000/tasks/<job_id>
curl -X POST http://localhost:8000/tasks -H "Content-Type: application/json" -d "{\"solicitud\": \"¿Y cómo hago el reclamo?\", \"conversacion_id\": \"<conversacion_id>\"}"
```

**Ejemplo ilustrativo de `GET /tasks/{job_id}`, no es una salida registrada:** las cifras son las que calculan las herramientas sobre los datos del repositorio, pero el texto depende del modelo.

```json
{
  "job_id": "8b1f0c2e4a6d4e0f9c3b5a7d9e1f2a4c",
  "conversacion_id": "2d4f6a8c0e1b3d5f7a9c1e3b5d7f9a1c",
  "estado": "DONE",
  "solicitud": "Los Nimbus Pro dejaron de funcionar al mes. ¿Qué dicen las reseñas y qué cubre la garantía?",
  "respuesta": "Las reseñas de los Nimbus Pro promedian 2,5 estrellas en 6 opiniones... Una falla dentro de los primeros 30 días permite elegir entre reemplazo inmediato o devolución del dinero [1]...",
  "fuentes": [{"numero": 1, "fuente": "garantia.md", "seccion": "Fallas tempranas", "pagina": 4}],
  "delegacion": [
    "[supervisor] -> researcher: Falta investigar reseñas y garantía.",
    "[researcher] Investigación v1: productos [Nimbus Pro (6 reseñas)]; 5 fragmentos de documentación [garantia.md, nimbus-pro.md]",
    "[supervisor] -> analyst: Hay reseñas que analizar.",
    "[analyst] Análisis v1 sobre investigación v1: Nimbus Pro (promedio 2.5)",
    "[supervisor] -> finish: La investigación y el análisis cubren la solicitud.",
    "[validator] Aprobado",
    "[synthesizer] Respuesta final redactada; 1 fuentes citadas"
  ],
  "publicado": false,
  "error": null
}
```

## Cinco pruebas y evidencia de trazas

`scripts/pruebas_sistema.py` ejecuta 5 escenarios de punta a punta contra la API y guarda sus resultados en `docs/evidencia/resultados_pruebas.json`:

| Escenario | Qué demuestra |
|---|---|
| 1. Opiniones con análisis | Delegación supervisor → investigador → analista → validador → redactor |
| 2. Conocimiento vía RAG | Búsqueda híbrida en la base documental y respuesta con fuentes citadas |
| 3. RAG más reseñas | Catálogo y documentación combinados en una misma tarea |
| 4. Conversación de dos turnos | El checkpointer conserva el contexto entre turnos |
| 5. Aprobación humana | Pausa en `human_approval`, aprobación por API y publicación |

```bash
python scripts/pruebas_sistema.py   # las 5 pruebas
python scripts/load_test.py         # 5 peticiones concurrentes, con p95 medido por el cliente
```

Cada traza de Phoenix lleva `job_id`, `conversacion_id` y la versión de los prompts en sus metadatos, así que se puede ubicar la de cada prueba. Las capturas van en `docs/evidencia/`; la lista está en [docs/evidencia/README.md](docs/evidencia/README.md).

## Cómo cumple el entregable

| Requisito | Dónde |
|---|---|
| Sistema que combina RAG, agentes con supervisor, API y trazas | Secciones "Arquitectura" y "Grafo de agentes" |
| 1. Lógica de los módulos 6 y 7 en una estructura unificada | `app/` separado por capas; tabla "De dónde sale cada pieza" |
| 2. Comunicación asíncrona con LLMs y bases de datos | Tabla "Todo asíncrono, sin bloqueos escondidos" |
| 3. Checkpointer para que las conversaciones sobrevivan al reinicio | `AsyncRedisSaver` en `app/runtime.py`; `GET /conversations/{id}` |
| 4. Pydantic en las entradas y salidas de la API y de las herramientas | `app/schemas.py` y los modelos `*Input`/`*Result` de `app/tools/` |
| 5. Al menos 5 pruebas con trazas en Phoenix o LangSmith | `scripts/pruebas_sistema.py` y `docs/evidencia/`; **capturas pendientes** |
| 6. README con diagrama de flujo del grafo de agentes | Sección "Grafo de agentes" |
| 7. Despliegue local con una sola instrucción | `docker compose up --build` |
| Sin IDs de índices ni modelos en el código | `app/settings.py` los exige como variables de entorno |
| Sin `requests` dentro de `async def` | `httpx.AsyncClient` y SDK asíncronos |
| Python 3.12 | `Dockerfile` (`python:3.12-slim`) y entorno de desarrollo |
| Sin claves en el repositorio | `.env` en `.gitignore`; `.env.example` sin valores |

## Decisiones de arquitectura

**Topología jerárquica.** El problema es casi determinista: primero reunir datos y después analizarlos. Un supervisor central es más simple de auditar que una red de pares, y pone un único punto de control antes de responder. El costo es que el supervisor puede convertirse en un cuello de botella; por eso solo decide, nunca ejecuta, y recibe un resumen del estado en lugar del historial completo.

**El RAG es una herramienta, no un nodo.** La base documental se consulta desde el investigador, igual que el catálogo. Así el supervisor razona sobre una sola fuente de datos (la investigación), y el investigador decide cuántas búsquedas hacer y con qué filtros.

**Las cifras salen de las herramientas, no del texto del LLM.** Los informes de investigación y de análisis se arman con las salidas de las herramientas, validadas con Pydantic. Las herramientas del analista leen las reseñas desde el estado, así que el modelo nunca copia números a mano. Las fuentes de la respuesta se construyen a partir de los metadatos, y se descartan las citas a fragmentos que no existen.

**Conflictos entre agentes.**

| Riesgo | Solución |
|---|---|
| Un agente sobrescribe lo de otro | Cada agente escribe solo su campo; las listas compartidas usan reducers que anexan |
| Análisis hecho sobre datos viejos | La investigación tiene versión y el análisis guarda la que usó; si no coinciden, el validador rechaza |
| El supervisor pide algo imposible | Contratos en código: no hay análisis sin productos investigados |
| El supervisor no devuelve una decisión válida | Se reintenta y, si sigue fallando, se aplica una regla por defecto |
| "Supervisor infinito" | Máximo de 8 pasos del supervisor y de 3 ejecuciones por especialista en cada turno |
| Dos turnos simultáneos en una conversación | Un candado `SET NX` por conversación responde `409` al segundo |

**Todo asíncrono, sin bloqueos escondidos.**

| Componente | Cómo |
|---|---|
| LLM | `ainvoke` en todos los nodos, con clientes asíncronos de Anthropic, OpenAI u Ollama |
| Pinecone | `PineconeAsyncio` e `IndexAsyncio` para crear el índice, ingerir y consultar |
| Redis | `redis.asyncio` y `AsyncRedisSaver` |
| Catálogo | `aiosqlite`, con conexión de solo lectura |
| HTTP del cliente | `httpx.AsyncClient` en los scripts; no se usa `requests` |
| Embeddings locales | `aembed_query` y `aembed_documents`; el modelo e5 corre en un hilo porque es cómputo de CPU, no red |
| BM25 | Se ejecuta en un hilo dentro de `EnsembleRetriever.ainvoke` |

**Pydantic en cada frontera.** Se validan la configuración (`Settings`), los cuerpos y respuestas de la API, las entradas y salidas de todas las herramientas, las decisiones del supervisor, la respuesta del redactor, los metadatos de cada fragmento y el estado compartido.

**Persistencia.** `AsyncRedisSaver` guarda un checkpoint por paso, con la conversación como `thread_id`. Un turno nuevo en la misma conversación reutiliza la investigación anterior, y `GET /conversations/{id}` la reconstruye después de un reinicio. El serializador del checkpointer solo reconstruye las clases del estado: sin esa lista, los informes volverían como diccionarios al reanudar.

**Aprobación humana.** Publicar es la única acción con efectos fuera del sistema, por eso es la única que se detiene. `interrupt()` deja el checkpoint en Redis, la aprobación llega por la API y el grafo se reanuda con `Command(resume=...)`. Un candado evita dos reanudaciones.

**Observabilidad.** Phoenix corre en Docker Compose y recibe spans OpenInference de cada nodo, cada llamada al LLM y cada herramienta, con sus tokens. No requiere cuenta externa. `TRACING_BACKEND=langsmith` envía las mismas trazas a LangSmith.

**Resiliencia.** Los errores transitorios de los LLM se reintentan con backoff exponencial y jitter; los SDK usan `max_retries=0` para que haya una sola política. Si Pinecone no responde, la búsqueda sigue solo con BM25. Si el redactor falla, se responde con un resumen armado desde los datos. Cualquier excepción no prevista deja el trabajo en `FAILED` con su causa. Si Redis se cae, el worker registra el error y vuelve a intentar en lugar de detenerse.

**Seguridad.** El catálogo se abre en modo de solo lectura y las consultas están parametrizadas. Los prompts tratan las reseñas y los documentos como datos, nunca como instrucciones; la base incluye una reseña con una instrucción incrustada para probarlo. Las claves son `SecretStr` y no aparecen en los logs.

### Limitaciones conocidas

- La cola usa `BRPOP`, que entrega cada trabajo una sola vez: si el proceso muere a mitad de un trabajo, este queda en `RUNNING`. Su checkpoint sigue en Redis, pero no se reencola solo, y su conversación queda bloqueada hasta que vence el candado (`JOB_TTL_S`).
- El sentimiento se calcula con un léxico y no entiende ironía ni contexto.
- No hay re-ranking con cross-encoder después de la fusión híbrida.
- Los datos del catálogo y de la base documental son ficticios.

## Estado real de las pruebas

**El sistema no se ha ejecutado con servicios reales**: ni LLM, ni Pinecone, ni Redis, ni Phoenix. Por eso todavía faltan las capturas de las 5 pruebas. El código se escribió para funcionar con esos servicios, y sus APIs se revisaron contra las versiones instaladas.

| Qué | Estado |
|---|---|
| El código compila, la API se importa con sus 6 rutas y el grafo compila; `pyflakes` sin observaciones | Verificado |
| APIs de `pinecone` 7.3 (asíncrono), `langgraph` 1.3, `langgraph-checkpoint-redis` 0.6, `arize-phoenix-otel` 0.17 y `pydantic-settings` 2.16 | Revisadas contra el código instalado |
| 16 pruebas con `pytest`: API, worker, delegación del supervisor, RAG con citas, conversación de dos turnos, `FAILED`, aprobación humana, configuración y fragmentación | **Pasan.** Usan Redis en memoria (`fakeredis`), `MemorySaver`, BM25 sobre la base documental real y un modelo guionizado; no prueban Pinecone, el modelo de embeddings ni un LLM real |
| Las 5 pruebas de punta a punta y sus trazas en Phoenix | **Pendientes**: requieren claves y Docker |

```bash
pip install -r requirements-dev.txt
pytest
```
