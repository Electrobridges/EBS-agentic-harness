# Investigación: orquestación de agentes entre distintos proveedores de modelos

Fecha: 2026-08-05. Investigación de respaldo para las decisiones de arquitectura de este
proyecto (motor de grafo propio, capa `Provider` por vendor). Cada afirmación cita su
fuente; donde no se pudo verificar de forma directa se indica explícitamente.

## 1. ¿Existe un estándar para que un agente de una compañía orqueste a un agente de otra?

Hay dos protocolos abiertos relevantes, y resuelven problemas distintos y complementarios:

- **Model Context Protocol (MCP)**, de Anthropic: estandariza cómo un agente accede a
  *herramientas y fuentes de datos externas* — es "integración vertical" (agente ↔
  herramienta/API), no orquestación entre agentes. Reduce el problema de integración de
  M aplicaciones × N herramientas a M+N implementaciones.
  [modelcontextprotocol.io/introduction](https://modelcontextprotocol.io/introduction),
  [Wikipedia — Model Context Protocol](https://en.wikipedia.org/wiki/Model_Context_Protocol)
- **Agent2Agent Protocol (A2A)**, de Google (anunciado abril 2025, donado a la Linux
  Foundation en junio 2025): estandariza que agentes construidos por *distintos
  proveedores/frameworks* se descubran, deleguen tareas y coordinen trabajo entre sí —
  es "integración horizontal" (agente ↔ agente). Usa HTTP + Server-Sent Events + JSON-RPC
  2.0, y "Agent Cards" para que cada agente anuncie sus capacidades.
  [Google Developers Blog — anuncio A2A](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/),
  [a2a-protocol.org — A2A and MCP](https://a2a-protocol.org/latest/topics/a2a-and-mcp/)

**Conclusión práctica:** A2A es, por diseño, el estándar más cercano a "que un agente
Claude orqueste a un agente MiniMax de forma estandarizada". Pero su adopción concreta del
lado "un agente-de-vendor-X llama nativamente a un agente-de-vendor-Y" sigue siendo
emergente en 2026 — no encontramos evidencia de que Claude Agent SDK ni MiniMax lo
implementen de forma nativa hoy. En la práctica, **la interoperabilidad real se sigue
resolviendo con un wrapper común en el código del orquestador**, que es exactamente el
enfoque de este proyecto (`Provider` + `ModelAgent`). Si en el futuro A2A gana adopción del
lado de los vendors, sería natural exponer cada `ModelAgent` también como un endpoint A2A
sin cambiar el núcleo del grafo.

## 2. Frameworks de orquestación multi-agente existentes — por qué no adoptamos uno

| Framework | Agnóstico de proveedor | Modelo de ejecución | Peso de dependencias |
|---|---|---|---|
| LangGraph (LangChain) | Sí | Grafo (`StateGraph`, nodos/aristas, ramas, paralelo, checkpointing) | Medio-alto: arrastra `langchain-core`, `langgraph-checkpoint`, `langgraph-prebuilt`, `langgraph-sdk`, `pydantic`, `xxhash` |
| AutoGen / AG2 (Microsoft) | Sí | Conversacional + grafo dirigido explícito vía `DiGraphGroupChat`/`GraphFlow` | Bajo por defecto; soporte por proveedor vía extras (`ag2[openai]`, `ag2[anthropic]`, ...) |
| CrewAI | Sí (OpenAI, Anthropic, Gemini, Azure, Bedrock nativos) | Híbrido: `Crew` es hub-and-spoke/jerárquico; `Flows` añade grafo orientado a eventos (`@start`/`@listen`/`@router`) | Bajo — standalone desde 2025, sin dependencia de LangChain |
| LiteLLM | Sí (es su función) | Ninguno — es un proxy/gateway de llamadas al modelo, no orquesta agentes | Bajo-medio |
| OpenRouter | Sí (servicio SaaS) | Ninguno — API unificada de acceso a >400 modelos de >60 proveedores | N/A |

Fuentes: [LangChain blog — LangGraph Multi-Agent Workflows](https://www.langchain.com/blog/langgraph-multi-agent-workflows),
[DeepWiki — langgraph package structure](https://deepwiki.com/langchain-ai/langgraph/2-core-architecture),
[Microsoft AutoGen docs — GraphFlow](https://microsoft.github.io/autogen/stable//user-guide/agentchat-user-guide/graph-flow.html),
[PyPI — ag2](https://pypi.org/project/ag2/),
[docs.crewai.com — Connect to any LLM](https://docs.crewai.com/en/learn/llm-connections),
[docs.crewai.com — Flows](https://docs.crewai.com/en/concepts/flows),
[GitHub — BerriAI/litellm](https://github.com/BerriAI/litellm),
[OpenRouter — Models overview](https://openrouter.ai/docs/guides/overview/models).

**Decisión:** ninguno de estos se adoptó como dependencia. LangGraph es la opción más
cercana en filosofía (grafo real, agnóstico de proveedor), pero arrastra todo el
ecosistema LangChain — demasiado peso para un harness cuyo único trabajo es coordinar
llamadas a distintas APIs de modelos. Por eso este proyecto implementa su propio motor de
grafo (`Workflow`/`Orchestrator`, sin dependencias) y su propia capa `Provider` — el mismo
patrón que CrewAI/AG2 resuelven con extras opcionales por proveedor.

## 3. Verificación de "Graphify" (graphify.net)

Se investigó específicamente [graphify.net](https://graphify.net/) (mismo proyecto que
[github.com/Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify) y
[graphify.com](https://graphify.com/)) para evaluar si aplicaba a este proyecto.

**Veredicto: no aplica.** Graphify convierte una base de código (con su documentación,
esquemas SQL, configs y PDFs) en un grafo de conocimiento *consultable*, mediante parsing
AST local con tree-sitter — es un skill/plugin (`/graphify`) para asistentes de codificación
como Claude Code, Cursor, Codex y Gemini CLI. Su propio repositorio se declara
explícitamente **"no un motor de orquestación multi-agente ni una plataforma de
automatización de workflows"** — su propósito es que un asistente de codificación entienda
una base de código, no coordinar agentes entre sí.
Es el mismo proyecto en graphify.net y graphify.com (open source vs. frente
empresarial), no productos distintos que coincidan solo en nombre.

Por lo tanto, la coincidencia de nombre con "grafo" es la única relación con este proyecto;
no se usó ni se referenció en el diseño del motor de `Workflow`.

## 4. API real de cada proveedor (para los adaptadores `Provider`)

### MiniMax

- **Dominio vigente:** `api.minimax.io` (internacional) / `api.minimaxi.com` (China) —
  `platform.minimax.io` es solo el portal de documentación/consola.
- **Sin SDK propio en PyPI.** La documentación oficial instruye usar el SDK `openai` (o el
  SDK `anthropic`) apuntando `base_url` a los servidores de MiniMax.
- MiniMax expone **dos** APIs compatibles simultáneas para el mismo modelo: una compatible
  con OpenAI Chat Completions (`/v1/chat/completions`) y otra compatible con Anthropic
  Messages (`/anthropic/v1/messages`).
- Implementado en `providers/minimax_provider.py` reutilizando el SDK `openai` con
  `base_url="https://api.minimax.io/v1"`.

### Anthropic (Claude)

- **Endpoint:** `https://api.anthropic.com/v1/messages` (Messages API).
- **Auth:** header `x-api-key: <API_KEY>` + `anthropic-version: <fecha>`.
- **SDK:** `pip install anthropic`, `import anthropic`, `anthropic.Anthropic(api_key=...)`.
- **Request:** `client.messages.create(model=..., max_tokens=..., system=<str opcional>,
  messages=[{"role": "user"|"assistant", "content": "..."}])`. `system` es un parámetro
  separado, no un mensaje con `role: "system"`.
- **Response:** el texto vive en `response.content`, una lista de bloques; cada bloque de
  texto tiene `type == "text"` y `.text`.
- Implementado en `providers/anthropic_provider.py`.

### OpenAI (GPT)

Investigado directamente contra el spec OpenAPI oficial
([raw.githubusercontent.com/openai/openai-openapi](https://raw.githubusercontent.com/openai/openai-openapi/master/openapi.yaml))
porque `platform.openai.com/docs/*` ahora redirige a `developers.openai.com/api/docs/*`.

- **Chat Completions** (lo que implementa este proyecto): `POST
  https://api.openai.com/v1/chat/completions`. Auth: `Authorization: Bearer $OPENAI_API_KEY`.
  Único requerido: `model` + `messages`. `max_tokens` está deprecado en favor de
  `max_completion_tokens` (ninguno de los dos es obligatorio). El texto de respuesta vive en
  `response.choices[0].message.content` (puede ser `null` si el modelo devolvió
  `tool_calls` en su lugar).
- **Responses API** (la que OpenAI recomienda para proyectos nuevos desde 2026, según el
  propio spec: *"Starting a new project? We recommend trying Responses..."*): `POST
  https://api.openai.com/v1/responses`, mismo header de auth. El prompt de sistema va en un
  campo `instructions` de nivel superior (en vez de un mensaje `role: system`). El texto de
  respuesta vive en `response.output[0].content[0].text` a nivel de HTTP crudo;
  `response.output_text` es una comodidad **solo del SDK** (Python/JS), no existe en el
  JSON crudo.
- **SDK:** `pip install openai`, `from openai import OpenAI`, lee `OPENAI_API_KEY` del
  entorno automáticamente.
- **Decisión:** este proyecto implementa `OpenAIProvider` sobre Chat Completions (API
  estable, sin fecha de retiro anunciada, y es la que usan también los adaptadores de
  MiniMax vía compatibilidad). Migrar a Responses API es un cambio aislado a
  `openai_provider.py` si en el futuro se necesitan sus features (respuestas con estado,
  herramientas integradas de OpenAI, etc.) — no afecta a `Provider`/`ModelAgent`.

### Panorama del resto de proveedores (nivel de detalle menor — para agregar en el futuro)

| Compañía | Endpoint base | Auth | SDK Python oficial |
|---|---|---|---|
| Google (Gemini) | `generativelanguage.googleapis.com/v1beta/...:generateContent` (o Vertex AI para uso empresarial) | header `x-goog-api-key` (Developer API) / OAuth2 Bearer (Vertex AI) | `google-genai` (`from google import genai`) — el antiguo `google-generativeai` está deprecado |
| Meta (Llama) | **Sin API pública propia de Meta.** La "Llama API" de Meta se retiró el 2026-07-06; Meta solo ofrece ahora la "Meta Model API" para su propio modelo Muse Spark, no Llama | — | Se accede a Llama vía terceros: AWS Bedrock, Together AI, Groq, Fireworks AI |
| Mistral AI | `api.mistral.ai/v1/chat/completions` | `Authorization: Bearer $MISTRAL_API_KEY` | `mistralai` (`from mistralai.client import Mistral`) |
| xAI (Grok) | `api.x.ai/v1/chat/completions` (compatible OpenAI/Anthropic) | `Authorization: Bearer $XAI_API_KEY` | `xai-sdk` oficial (gRPC); también soporta el SDK `openai` apuntado a su base URL |
| DeepSeek | `api.deepseek.com/chat/completions` | `Authorization: Bearer $DEEPSEEK_API_KEY` | Sin SDK propio — su documentación instruye usar el SDK `openai` |
| Alibaba (Qwen / DashScope) | `dashscope-intl.aliyuncs.com/compatible-mode/v1` (internacional) / `dashscope.aliyuncs.com/...` (China) — **no intercambiables entre regiones** | `Authorization: Bearer $DASHSCOPE_API_KEY` | `dashscope` (`from dashscope import Generation`); también compatible con el SDK `openai` |
| Cohere | `api.cohere.com/v2/chat` (la v1/`api.cohere.ai` está deprecada) | `Authorization: Bearer <API_KEY>` | `cohere` (`cohere.ClientV2()`) |

Nota: al menos cinco de estos siete (Mistral, xAI, DeepSeek, Qwen, y MiniMax visto arriba)
son explícitamente compatibles con el formato de OpenAI Chat Completions — es decir, el
mismo `OpenAIProvider` de este proyecto, apuntado a otro `base_url`, cubre la mayoría de
"los 10 modelos de compañías famosas" sin escribir un adaptador nuevo por cada uno. Solo
Anthropic (formato Messages propio) y Google Gemini (formato `generateContent` propio)
necesitan de verdad un adaptador distinto.

## Fuentes completas por sección

Ver los enlaces citados en línea arriba; todos fueron verificados por agentes de
investigación vía búsqueda web y lectura directa de documentación oficial (Anthropic,
OpenAI, Google, Mistral, xAI, DeepSeek, Alibaba Cloud, Cohere, MiniMax, LangChain,
Microsoft, CrewAI, BerriAI/LiteLLM, OpenRouter, a2a-protocol.org, modelcontextprotocol.io,
GitHub de Graphify-Labs) el 2026-08-05.
