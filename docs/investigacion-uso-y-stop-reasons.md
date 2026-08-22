# Investigación: contabilidad de tokens y razones de parada

Fecha: 2026-08-22. Investigación de respaldo para las mejoras de la fase 8 (`Usage`,
`stop_reason`, guarda de tool calls truncadas). El disparador no fue teórico: al usar el
harness para generar una app Flask completa con verificación por pruebas aparecieron tres
fricciones concretas —una respuesta vacía sin explicación, un `timeout` corto para
generación multi-archivo, y cero visibilidad de gasto a lo largo de cuatro corridas.

## 1. ¿Dónde ponen los otros frameworks la contabilidad de tokens?

| Proyecto | Dónde vive el dato | Granularidad |
|---|---|---|
| LangChain / LangGraph | `usage_metadata` **en el mensaje** (`AIMessage`), con claves normalizadas `input_tokens` / `output_tokens` / `total_tokens`; `response_metadata` lleva además el `finish_reason` crudo del vendor | por llamada |
| OpenAI Agents SDK | `result.context_wrapper.usage`: `requests`, `input_tokens`, `output_tokens`, `total_tokens`, más `request_usage_entries` con el desglose | por corrida + por request |
| CrewAI | `usage_metrics` agregado sobre todo el flow, incluidas las llamadas dentro de tools | por corrida |

Fuentes: [LangChain — `usage_metadata`](https://reference.langchain.com/python/langchain-core/messages/ai/AIMessage/usage_metadata),
[LangChain — Messages](https://docs.langchain.com/oss/python/langchain/messages),
[OpenAI Agents SDK — Usage](https://openai.github.io/openai-agents-python/usage/),
[CrewAI — Flows](https://docs.crewai.com/en/concepts/flows).

**Conclusión:** los tres coinciden en dos cosas. Primero, el dato lo normaliza el adaptador
del vendor, no el usuario (OpenAI dice `prompt_tokens`/`completion_tokens`, Anthropic dice
`input_tokens`/`output_tokens`). Segundo, el número que la gente realmente mira es el
agregado de la corrida, pero el desglose por llamada tiene que sobrevivir, porque cuatro
reintentos baratos y una llamada cara no son la misma factura.

## 2. ¿Cómo se detecta una respuesta truncada?

La guía oficial de Anthropic es explícita: **"branch on the stop reason before you trust the
content"**. Un `stop_reason == "max_tokens"` significa que la respuesta quedó cortada, y hay
un caso que no es cosmético sino de corrección:

> For tool calls: Truncation can corrupt tool calls by producing half-written arguments with
> invalid JSON. A max_tokens stop reason on a tool-use turn means the arguments are
> incomplete, so don't execute the tool.

Fuente: [Anthropic — Stop reasons and fallback](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons).

OpenAI expone lo mismo como `finish_reason`, con el valor `"length"` para el corte por
presupuesto de tokens; LangChain lo deja crudo en `response_metadata` sin unificar los dos
vocabularios.

## 3. Qué se implementó acá, y por qué

- **`Usage`** (`providers/base.py`) — `input_tokens` / `output_tokens` / `requests`, con
  `total_tokens` derivado. Sumable (`__add__`/`__radd__`, así `sum()` funciona) porque el
  agregado es el uso principal. Va **en el `Message`**, como LangChain, para quien usa un
  `Provider` directo.
- **`emit_usage()`** (`observability.py`) — el `Provider` reporta el gasto por el mismo canal
  de `ContextVar` que ya usaban `emit_tool_call`/`emit_progress`. Esto es lo que evita
  cambiar la firma de `Provider.complete()` o de `Agent.run()`, y hace que un nodo que
  itera (`ToolAgent`, `SelfHealingAgent`) quede facturado por **todas** sus llamadas.
- **`NodeResult.usage` / `WorkflowResult.usage` / `.usage_by_node`** — el agregado por nodo y
  por corrida, como el Agents SDK y CrewAI. Un nodo que falló también reporta lo que gastó:
  los tokens se pagaron igual, y una falla es justo cuando alguien quiere saber el costo.
- **`stop_reason` normalizado** — se adopta el vocabulario de Anthropic (`end_turn`,
  `max_tokens`, `tool_use`, `stop_sequence`, `content_filter`) por ser el más explícito, y el
  adaptador OpenAI traduce (`length` → `max_tokens`). `Message.truncated` es el atajo.
- **`TruncatedToolCallError`** (`tool_agent.py`) — aplicación directa de la regla de
  Anthropic: si el turno con tool calls se cortó por presupuesto, no se ejecuta ninguna.
  Antes el harness ejecutaba la tool con los argumentos que hubieran parseado.
- **`ModelAgent` reporta el truncamiento como `emit_progress("truncated", ...)`** en vez de
  fallar: una respuesta cortada suele seguir siendo útil, y hacerla fallar cambiaría el
  resultado de todos los workflows existentes. Pero deja de ser invisible — que era
  exactamente el problema con `MiniMax-M3`, que gasta todo el presupuesto en el bloque
  `<think>`, el proveedor lo quita, y devuelve `""` con aspecto de llamada exitosa.

## 4. Lo que se decidió NO copiar

- **Costo en dinero.** LangChain y CrewAI mapean tokens a USD con tablas de precios por
  modelo. Esas tablas envejecen mal y meterían una lista de precios de siete vendors en un
  paquete que no tiene dependencias. Con `Usage` en la mano, el cálculo es del que lo
  necesite.
- **Callbacks tipo `get_openai_callback()`** (un context manager global que acumula). El
  harness ya tiene el canal de observers, que es la misma idea sin estado global.
- **Continuación automática de respuestas truncadas** (reenviar la respuesta parcial pidiendo
  seguir). Anthropic lo sugiere como una opción; acá se prefirió reportar y dejar la decisión
  al workflow, porque reintentar en silencio duplica el gasto que el usuario recién ahora
  puede ver.
