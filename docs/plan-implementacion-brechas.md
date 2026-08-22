# Plan de implementación: cerrar las brechas del núcleo

Fecha: 2026-08-20. Documento de planificación. Describe **cómo** cerrar las cinco
limitaciones conocidas del harness sin romper el diseño actual (grafo agnóstico de
proveedor + capa `Provider` por vendor). Complementa a
[`orquestacion-multi-proveedor.md`](orquestacion-multi-proveedor.md), que justifica *por
qué* existe el motor propio.

## Principios que el plan no negocia

1. **Todo cambio es aditivo.** Los defaults preservan el comportamiento actual; los 17
   tests existentes deben pasar sin modificarse. Si un test hay que tocarlo, el cambio
   dejó de ser aditivo y se rediscute.
2. **El núcleo del grafo sigue sin dependencias.** `agent.py`, `workflow.py` y
   `orchestrator.py` no importan ningún SDK de vendor, ni ahora ni después.
3. **El grafo sigue siendo un DAG por construcción.** No se agregan ciclos reales ni
   detección de ciclos. La iteración se resuelve *dentro* de un nodo (ver Fase 4).
4. **Los agentes siguen siendo stateless.** El estado viaja por las aristas del grafo,
   no dentro de las instancias de `Agent` — esto es lo que hace seguro ejecutar cada ola
   en el `ThreadPoolExecutor`.

## Resumen de fases

| Fase | Brecha | Esfuerzo | Depende de |
|---|---|---|---|
| 0 | Entorno roto + `final` ambiguo + `content=None` | ~medio día | — |
| 1 | Sin reintentos, timeouts ni aislamiento de errores | ~1-2 días | 0 |
| 2 | Un solo turno, sin memoria conversacional | ~1 día | — |
| 3 | Sin tool use / function calling | ~3-4 días | 2 |
| 4 | Sin ciclos (patrón generador ↔ crítico) | ~1 día | 1 |
| 5 | Sin gestión formal de artefactos ni archivos de salida | ~1-2 días | 0 |
| 6 | Sin auto-corrección guiada por tests (*Self-Healing Code Loop*) | ~2 días | 3, 4, 5 |
| 7 | Sin observabilidad ni streaming en tiempo real para olas concurrentes | ~2-3 días | 1, 2 |
| 8 | Sin contabilidad de tokens ni manejo de respuestas truncadas | ~1 día | 3, 7 |

Fases 0-1 son prerrequisitos operativos: sin ellas, cualquier workflow real muere en el
primer rate limit. Fase 2 es barata y desbloquea la 3. Fase 3 es el grueso del trabajo.
Fases 5, 6 y 7 extienden el harness para desarrollo autónomo de software (artifacts, self-healing y observabilidad reactiva).
La fase 8 salió de usar el harness en un proyecto real (generar una app Flask verificada por
pruebas): apareció una respuesta vacía sin explicación y cero visibilidad de gasto en cuatro
corridas. Su investigación de respaldo está en
[`investigacion-uso-y-stop-reasons.md`](investigacion-uso-y-stop-reasons.md).

## Estado de implementación

Las ocho fases están implementadas. Dónde vive cada una:

| Fase | Módulo(s) | Tests |
|---|---|---|
| 0 | `orchestrator.py`, `providers/` | `test_orchestrator.py` |
| 1 | `retry.py`, `orchestrator.py`, cada `Provider` | `test_retry.py`, `test_orchestrator.py` |
| 2 | `providers/base.py` (`Conversation`), `model_agent.py` | `test_model_agent.py` |
| 3 | `tool_agent.py`, `providers/base.py`, adaptadores | `test_tool_agent.py`, `test_providers.py` |
| 4 | `loop_agent.py` | `test_loop_agent.py` |
| 5 | `artifacts.py` (+ `orchestrator.py`, `workflow.py`) | `test_artifacts.py` |
| 6 | `self_healing.py` | `test_self_healing.py` |
| 7 | `observability.py` (+ `orchestrator.py`, `tool_agent.py`) | `test_observability.py` |
| 8 | `providers/base.py` (`Usage`, `stop_reason`), adaptadores, `observability.py` (`emit_usage`), `orchestrator.py`, `model_agent.py`, `tool_agent.py` | `test_usage.py`, `test_providers.py` |

### Desviaciones respecto a lo planificado en las fases 5-7

Lo que el código hace distinto de lo escrito arriba, y por qué:

- **Cómo llegan los artefactos al `NodeResult`.** El plan define `NodeResult.artifacts`
  pero no cómo se pueblan, dado que `Agent.run()` devuelve `Any`. Se agregó
  `AgentOutput(value, artifacts)` como valor de retorno *opcional* de un agente. El
  `Orchestrator` proyecta `.artifacts` sobre `NodeResult`, pero deja el `AgentOutput`
  entero en `outputs[name]`: es lo que permite el `result.outputs[node].artifacts` que
  pide el plan y que un `input_map` aguas abajo alcance los archivos. Para que eso no
  contamine el prompt del nodo siguiente, `AgentOutput.__str__` delega en `value` y
  `ModelAgent` desempaqueta explícitamente (`split_output`).
- **`Workflow` ahora tiene `name`** (default `"workflow"`). Lo exigen las dos firmas del
  plan: `ArtifactHandler.save(..., workflow_name=...)` y `on_workflow_start(workflow_name, ...)`.
- **`LocalArtifactHandler` escribe plano** (`base_dir / artifact.path`) en vez de
  namespacear por nodo: el consumidor principal es un sandbox de código, donde el árbol
  que importan los tests tiene que ser el que describió el modelo. `subdir_per_node=True`
  para el caso de colisiones. Agrega validación de rutas — un `path` generado por un
  modelo puede ser `../../.ssh/authorized_keys` — y fuerza fin de línea LF.
- **`SelfHealingAgent` recibe `artifact_handler` y `feedback` opcionales** (el plan solo
  listaba `max_attempts`): el handler default es un `LocalArtifactHandler` sobre el
  `cwd` del runner, y `feedback` permite reemplazar el mensaje de corrección sin
  subclasear. El historial de diagnósticos que el plan pide en `SelfHealingError` se
  modeló como `HealingAttempt(task, output, artifacts, test_result)`, que además es el
  argumento que recibe `feedback`.
- **El historial de intentos también sobrevive al camino exitoso.** El plan solo lo
  guardaba en `SelfHealingError`, o sea únicamente cuando el ciclo fracasa. Pero
  "convergió" y "convergió al tercer intento, después de estas dos fallas" no pueden
  verse igual desde afuera, así que en éxito se devuelve un `SelfHealingOutput`
  (subclase de `AgentOutput`, para que artefactos y valor se comporten idéntico para el
  `Orchestrator` y para los nodos aguas abajo) con las mismas `.attempts` y un
  `.healed`. Y cada ronda emite `emit_progress("healing_attempt", {...})` en el momento
  en que ocurre.
- **`WorkflowObserver` tiene un hook más: `on_progress(node_name, kind, detail)`.** Un
  nodo que itera internamente (`SelfHealingAgent`, `LoopAgent`, `ToolAgent`) es, para el
  observer, un único par `on_node_start`/`on_node_finish` opaco, por más rondas y llamadas
  pagas al modelo que haya en el medio. Es genérico (`kind` + `detail`) a propósito: la
  alternativa era meter `on_healing_attempt` — un concepto de la Fase 6 — en la interfaz
  de la Fase 7, y repetir eso por cada feature futura.
- **`default_feedback` manda stdout *y* stderr.** El plan proponía solo `{stderr}`, pero
  pytest escribe los tracebacks en **stdout**: mandar stderr solo suele mandar nada útil.
- **`TestRunnerTool` fuerza `PYTHONDONTWRITEBYTECODE=1`.** No estaba previsto y es un bug
  real encontrado al escribir el test end-to-end: un `.pyc` se valida por mtime de la
  fuente (resolución de **1 segundo**) más tamaño, y un ciclo de sanación reescribe el
  mismo módulo en milisegundos — `return a - b` corregido a `return a + b` es
  indistinguible del cacheado, así que la iteración 2 re-testeaba el código de la 1 y el
  loop no convergía nunca. Sin bytecode en disco no hay caché que invalidar.
- **`on_token`/`on_tool_call` se emiten por `ContextVar`.** Para cumplir "sin alterar las
  firmas de `Agent` ni `Provider`", el `Orchestrator` publica `(observers, node_name)` en
  un `ContextVar` dentro del hilo que corre el nodo, y `emit_token()`/`emit_tool_call()`
  lo leen desde ahí. Así `ToolAgent` reporta sus llamadas sin recibir observers por
  parámetro. `on_token` no tiene emisor propio todavía (no hay streaming en el núcleo,
  sigue fuera de alcance): es el hook que llamaría un `Provider` con streaming.
- **`ObserverGroup`** envuelve la lista de observers del plan y absorbe las excepciones de
  cada hook en `.errors` (con tope) en lugar de descartarlas en silencio; un observer roto
  que no deja rastro se confunde con un workflow que nunca emitió nada. Se agregó también
  un `RecordingObserver` para tests y depuración.
- **`on_workflow_finish` se emite desde un `finally`**, así que también reporta la corrida
  que terminó en `WorkflowError`. Y todo nodo despachado emite exactamente un
  `on_node_start` y un `on_node_finish`, los salteados incluidos (con `input_value=None`,
  porque el input de un nodo salteado nunca se resuelve), para que el par se pueda tratar
  como un span.
- **`Orchestrator(max_workers=...)` mantiene su default actual** (`None`, que delega en el
  `ThreadPoolExecutor`) en vez del `4` que aparece en el fragmento de la Fase 7.

---

## Fase 0 — Correcciones previas

### 0.1 Reparar el entorno

El `.venv` del repo apunta a un intérprete que no existe en la máquina actual
(`C:\Users\DanielPuentes\...\pythoncore-3.14-64\python.exe`), así que **la suite no se
puede ejecutar hoy**. Antes de tocar código:

```
python -m venv .venv --clear
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest
```

Nada de lo que sigue se puede validar hasta que este paso dé verde. Además, el proyecto
completo figura como *untracked* en git: conviene un commit inicial que sirva de línea
base contra la cual medir los cambios de este plan.

### 0.2 `WorkflowResult.final` es ambiguo

**Problema.** `final` devuelve `history[-1].output`
([`orchestrator.py:23-25`](../src/ebs_agentic_harness/orchestrator.py#L23-L25)), y la
historia se ordena alfabéticamente dentro de cada ola
([`orchestrator.py:65-68`](../src/ebs_agentic_harness/orchestrator.py#L65-L68)). Con
varios nodos terminales, `final` devuelve el alfabéticamente último, no "el resultado
final"; si ese nodo fue saltado, devuelve `None` silenciosamente.

**Diseño.** El `Orchestrator` calcula los nodos hoja (aquellos de los que nadie depende) y
los pasa al resultado. `final` se vuelve explícito:

```python
@dataclass
class WorkflowResult:
    outputs: dict[str, Any] = field(default_factory=dict)
    history: list[NodeResult] = field(default_factory=list)
    terminal: tuple[str, ...] = ()   # nodos hoja, poblado por el Orchestrator

    @property
    def final(self) -> Any:
        if len(self.terminal) != 1:
            raise ValueError(
                f"el workflow tiene {len(self.terminal)} nodos terminales "
                f"({', '.join(self.terminal)}); usá result.outputs[<nombre>]"
            )
        return self.outputs.get(self.terminal[0])
```

**Compatibilidad.** Los grafos lineales (una sola hoja) siguen funcionando igual — el
test `test_linear_chain_threads_output_between_nodes` no cambia. Los grafos con varias
hojas pasan de devolver un valor arbitrario a fallar ruidosamente, que es lo correcto.

**Tests nuevos:** `final` con fan-out termina en `ValueError`; `final` sobre hoja saltada
devuelve `None`.

### 0.3 `content` nulo rompe los adaptadores OpenAI/MiniMax

**Problema.** En Chat Completions, `choices[0].message.content` puede ser `null` cuando el
modelo devuelve `tool_calls` (documentado en
[`orquestacion-multi-proveedor.md` §4](orquestacion-multi-proveedor.md)).
[`openai_provider.py:33`](../src/ebs_agentic_harness/providers/openai_provider.py#L33) lo
propaga como `None` dentro de un `Message` tipado como `str`, y
[`minimax_provider.py:65`](../src/ebs_agentic_harness/providers/minimax_provider.py#L65)
llama `_THINK_BLOCK_RE.sub(...)` sobre él, lo que lanza `TypeError`. Hoy no se dispara
porque nadie manda herramientas; en la Fase 3 se dispara siempre.

**Diseño.** Normalizar a cadena vacía en ambos adaptadores
(`content = response.choices[0].message.content or ""`). Es una línea por archivo y hay
que hacerla ahora, no en la Fase 3, para que el bug no quede enterrado bajo un cambio
grande.

---

## Fase 1 — Resiliencia

Tres problemas distintos que viven en **capas distintas**. Mezclarlos es el error clásico.

### 1.1 Reintentos y timeouts → capa `Provider`

**Por qué acá y no en el orquestador.** Solo el proveedor sabe qué error es reintentable
(429, 529, errores de conexión) y cuál es permanente (400, 401). Un reintento genérico en
el orquestador reintentaría un prompt malformado tres veces y cobraría tres veces.

**Diseño.** No escribir un bucle de reintento propio. Los SDKs de `anthropic` y `openai`
ya implementan reintento con backoff exponencial y respetan `Retry-After`; solo hay que
exponer los parámetros:

```python
class AnthropicProvider(Provider):
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        max_tokens: int = 1024,
        max_retries: int = 3,
        timeout: float | None = 60.0,
    ) -> None:
        ...
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            max_retries=max_retries,
            timeout=timeout,
        )
```

Idéntico en `OpenAIProvider` y `MiniMaxProvider` (ambos construyen `openai.OpenAI`, que
acepta los mismos dos parámetros). Costo: ~4 líneas por adaptador, cero código de
reintento propio, comportamiento correcto ante `Retry-After`.

**Tests:** los tests actuales ya monkeypatchean `.create()`; agregar uno que verifique que
`max_retries`/`timeout` llegan al constructor del cliente (monkeypatch de
`anthropic.Anthropic` / `openai.OpenAI` capturando kwargs).

**Límite honesto que hay que documentar:** un timeout a nivel de nodo *no* se puede
implementar en el `Orchestrator`. `ThreadPoolExecutor` no puede cancelar un hilo en curso;
`future.result(timeout=...)` solo deja de esperar, el hilo sigue vivo consumiendo la
conexión. El único timeout real es el HTTP del SDK. No prometer `Orchestrator(timeout=...)`.

### 1.2 Reintentos para agentes que no son LLM → agente decorador

Un `Agent` propio (llamada a una API interna de EBS, consulta a base de datos) no se
beneficia de 1.1. Para eso, un decorador opcional que no toca el núcleo:

```python
class Retrying(Agent):
    """Envuelve otro Agent y reintenta su run() con backoff exponencial."""

    def __init__(self, agent, *, attempts=3, backoff=1.0, retry_on=(Exception,)):
        super().__init__(name=agent.name)   # conserva el nombre → el grafo no cambia
        ...
```

Vive en un archivo nuevo `retry.py`. Es opt-in y no altera `orchestrator.py`.

### 1.3 Aislamiento de errores → capa `Orchestrator`

**Problema.** `_run_node` no captura nada, y `future.result()`
([`orchestrator.py:66`](../src/ebs_agentic_harness/orchestrator.py#L66)) repropaga la
excepción fuera del `with`, matando el workflow entero **sin devolver los resultados
parciales**. Si el nodo 9 de 10 falla, se pierden los 8 que sí costaron dinero.

**Diseño.** Dos cambios coordinados:

```python
@dataclass
class NodeResult:
    node_name: str
    output: Any = None
    skipped: bool = False
    error: BaseException | None = None
    reason: str | None = None   # "condition" | "upstream_skipped" | "upstream_failed" | "error"


class WorkflowError(RuntimeError):
    """Un nodo falló. .partial trae el WorkflowResult con lo que sí se completó."""

    def __init__(self, message: str, partial: WorkflowResult) -> None:
        super().__init__(message)
        self.partial = partial
```

`_run_node` envuelve `node.agent.run(step_input)` en `try/except Exception` y devuelve
`NodeResult(error=exc, reason="error")`. El `Orchestrator` gana una política:

```python
Orchestrator(on_error="raise")  # default: comportamiento actual, pero con .partial
Orchestrator(on_error="skip")   # el nodo fallido se propaga como salto; el resto sigue
```

Con `"raise"` (default) el workflow sigue muriendo — pero ahora la excepción es un
`WorkflowError` que carga el resultado parcial. Es estrictamente mejor y no rompe a nadie.
Con `"skip"`, el fallo se propaga a los dependientes igual que un `condition` falso
(reutilizando el mecanismo de `skipped` que ya existe), y al final
`result.failures -> dict[str, BaseException]` dice qué se rompió.

**Detalle de implementación.** El set `skipped` pasa a acompañarse de `failed`, y la
condición de salto de un dependiente es `dep in skipped or dep in failed`. El campo
`reason` es lo que permite distinguir "no corrió porque su condición dio False" de "no
corrió porque su padre explotó" — información que hoy se pierde.

**Tests nuevos:** nodo que lanza con `on_error="raise"` → `WorkflowError` con `.partial`
conteniendo los outputs previos; el mismo con `on_error="skip"` → el resto del grafo
completa y `failures` lo reporta; el dependiente de un nodo fallido queda con
`reason="upstream_failed"`.

---

## Fase 2 — Conversación multi-turno

**Problema.** `ModelAgent.run()` arma siempre `[Message(role="user", content=str(task))]`
([`model_agent.py:22-24`](../src/ebs_agentic_harness/model_agent.py#L22-L24)). Cada nodo
es un disparo aislado: no hay historial ni forma de continuar un intercambio.

**Diseño.** La memoria viaja por las aristas, no dentro del agente. Un `Conversation`
neutral en `providers/base.py`:

```python
@dataclass(frozen=True)
class Conversation:
    messages: tuple[Message, ...] = ()
    system: str | None = None

    def with_message(self, message: Message) -> Conversation:
        return replace(self, messages=(*self.messages, message))
```

`ModelAgent.run()` acepta varias formas de entrada y decide qué emitir:

```python
class ModelAgent(Agent):
    def __init__(self, provider, *, system=None, name=None, emit="text"):
        ...  # emit: "text" (default, comportamiento actual) | "conversation"

    def run(self, task):
        convo = _as_conversation(task, default_system=self.system)
        reply = self.provider.complete(list(convo.messages), system=convo.system)
        if self.emit == "conversation":
            return convo.with_message(reply)
        return reply.content
```

donde `_as_conversation` normaliza: `Conversation` → tal cual; `list[Message]` → envuelto;
`Message` → envuelto; **cualquier otra cosa** →
`Conversation((Message("user", str(task)),))`, que es exactamente el comportamiento de hoy.

**Por qué el estado no vive en el agente.** Guardar historial como atributo de
`ModelAgent` sería una condición de carrera en cuanto el mismo agente se reutilice entre
ejecuciones concurrentes, y rompería el principio 4. Con `emit="conversation"` el
historial es simplemente el valor que fluye por la arista, y el orquestador ya sabe
moverlo sin cambios.

**El pago cruzado de vendors.** Como `Message` y `Conversation` son neutrales, una
conversación iniciada por un nodo Claude se le puede pasar entera a un nodo MiniMax, que
la continúa. Eso es exactamente la promesa del proyecto, aplicada al historial y no solo
al último mensaje.

**Archivos:** `providers/base.py` (+`Conversation`), `model_agent.py`, `__init__.py`
(exportar `Conversation`).

**Tests nuevos:** `emit="text"` con entrada string se comporta idéntico al test actual;
`emit="conversation"` acumula el turno del asistente; una `Conversation` de tres mensajes
se envía completa al provider; encadenar dos `ModelAgent` de providers distintos preserva
el historial.

---

## Fase 3 — Tool use / function calling

La fase más grande. Se subdivide para poder mergear por partes.

### 3.1 Tipos neutrales y forma del `Provider`

En `providers/base.py`:

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict          # JSON Schema

@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict             # ya parseado a dict, nunca string JSON

@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False

@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()      # campos nuevos, con default
    tool_results: tuple[ToolResult, ...] = ()  # → no rompe construcciones existentes
```

`Message` es `frozen=True`, así que los campos nuevos van con default y con `tuple` (no
`list`) para no romper la inmutabilidad.

**La forma neutral sigue la convención de Anthropic** (resultados de herramienta como
bloques dentro de un mensaje de rol `user`), porque su modelo de bloques es el más general
de los dos: OpenAI necesita mensajes separados con `role: "tool"`, y expandir uno-a-muchos
en el adaptador es trivial, mientras que colapsar muchos-a-uno sería ambiguo.

Firma nueva del ABC:

```python
def complete(self, messages, *, system=None, tools: list[ToolSpec] | None = None) -> Message
```

**Riesgo de compatibilidad y su mitigación.** Agregar un kwarg al ABC rompe cualquier
`Provider` de terceros que no lo acepte. Mitigación: `ModelAgent` pasa `tools=` **solo
cuando hay herramientas configuradas**, así los providers antiguos siguen funcionando en
todos los workflows sin herramientas. Documentarlo en el docstring del ABC.

### 3.2 Traducción por vendor

| | Anthropic | OpenAI / MiniMax |
|---|---|---|
| Enviar tools | `tools=[{"name","description","input_schema"}]` | `tools=[{"type":"function","function":{"name","description","parameters"}}]` |
| Leer llamadas | bloques con `type == "tool_use"` → `.id`, `.name`, `.input` (ya es dict) | `message.tool_calls[i]` → `.id`, `.function.name`, `.function.arguments` (**string JSON, hay que parsear**) |
| Señal de parada | `stop_reason == "tool_use"` | `finish_reason == "tool_calls"` |
| Devolver resultados | mensaje `user` con bloques `{"type":"tool_result","tool_use_id",...}` | un mensaje `{"role":"tool","tool_call_id",...}` **por resultado** |

`MiniMaxProvider` reutiliza la traducción de OpenAI por compatibilidad de API — conviene
extraer las funciones de traducción a un `providers/_openai_compat.py` compartido en vez
de duplicarlas, ya que hoy `openai_provider.py` y `minimax_provider.py` ya repiten el
armado de `chat_messages`.

Ojo con el `<think>` de MiniMax: el stripping
([`minimax_provider.py:63-66`](../src/ebs_agentic_harness/providers/minimax_provider.py#L63-L66))
debe aplicarse al texto y dejar intactas las llamadas a herramienta.

### 3.3 El bucle de agente

Con lo anterior, un agente que realmente usa herramientas:

```python
class ToolAgent(ModelAgent):
    """ModelAgent que ejecuta las herramientas que el modelo pida, en bucle."""

    def __init__(self, provider, tools: dict[str, Callable[..., Any]],
                 specs: list[ToolSpec], *, max_iterations: int = 8, **kw):
        ...

    def run(self, task):
        convo = _as_conversation(task, default_system=self.system)
        for _ in range(self.max_iterations):
            reply = self.provider.complete(list(convo.messages), system=convo.system,
                                           tools=self.specs)
            convo = convo.with_message(reply)
            if not reply.tool_calls:
                return convo if self.emit == "conversation" else reply.content
            convo = convo.with_message(self._execute(reply.tool_calls))
        raise RuntimeError(f"{self.name}: se agotaron {self.max_iterations} iteraciones")
```

`_execute` corre cada callable y captura excepciones como `ToolResult(is_error=True)`,
para que el modelo pueda corregirse en vez de tumbar el nodo.

**`max_iterations` es obligatorio, no opcional.** Sin él, un modelo que insiste en llamar
la misma herramienta genera un bucle infinito de llamadas facturadas.

**Tests nuevos** (todos con SDK monkeypatcheado, sin red): traducción de `ToolSpec` al
formato de cada vendor; parseo de `arguments` string→dict en OpenAI; ida y vuelta completa
(respuesta con tool_call → ejecución → segunda llamada con el resultado en el historial);
excepción de herramienta → `is_error=True` y el bucle continúa; corte por
`max_iterations`.

---

## Fase 4 — Iteración sin romper el DAG

**Problema.** El patrón "generador produce → crítico revisa → si rechaza, volver al
generador" necesita un ciclo, y el grafo es acíclico por construcción
([`workflow.py:63-65`](../src/ebs_agentic_harness/workflow.py#L63-L65)).

**Diseño: no agregar ciclos al grafo.** Un `LoopAgent` que envuelve un *sub-workflow* y lo
reejecuta hasta que se cumpla un predicado. Como es un `Agent`, es **un solo nodo** en el
grafo padre, así que el invariante DAG sobrevive intacto:

```python
class LoopAgent(Agent):
    def __init__(self, workflow: Workflow, *, until: Callable[[dict, Any], bool],
                 max_iterations: int = 5, feedback: Callable[[dict, Any], Any] | None = None,
                 name: str | None = None, orchestrator: Orchestrator | None = None):
        ...

    def run(self, task):
        current = task
        for _ in range(self.max_iterations):
            result = self._orchestrator.run(self.workflow, current)
            if self.until(result.outputs, current):
                return result.outputs
            current = self.feedback(result.outputs, current) if self.feedback else result.outputs
        raise RuntimeError(f"{self.name}: no convergió en {self.max_iterations} iteraciones")
```

**Por qué esto y no ciclos reales.** Ciclos en el grafo obligarían a: detección de ciclos
en `add()`, un modelo de estado por iteración, checkpointing para no perder progreso, y
reglas nuevas de "listo" en el planificador de olas. Es rediseñar el orquestador entero.
El `LoopAgent` consigue el mismo patrón con ~30 líneas y cero cambios en
`workflow.py`/`orchestrator.py`.

**Interacción con la Fase 1.** Dentro del bucle conviene `on_error="skip"` para que un
fallo transitorio de una iteración no aborte todo; el `until` decide si el estado parcial
alcanza.

**Riesgo a vigilar: costo.** Un `LoopAgent(max_iterations=5)` que contiene un
`ToolAgent(max_iterations=8)` puede llegar a 40 llamadas al modelo por nodo. Ver la nota
de alcance abajo.

**Tests nuevos:** converge en la segunda vuelta; agota iteraciones → error; `feedback`
transforma la entrada entre vueltas; anidado dentro de un `Workflow` padre se comporta
como un nodo normal.

---

## Fase 5 — Soporte de Artifacts y Salidas Estructuradas

*Implementado en `artifacts.py`; ver desviaciones arriba.*

**Problema.** Actualmente los agentes emiten cadenas de texto plano dentro de
`history[i].output`. Cuando un agente genera código fuente (`server.py`, `app.js`),
reportes Markdown o esquemas JSON complejos, no existe un mecanismo tipado en el harness
para catalogar, validar y persistir estos archivos en disco ni para que los nodos aguas
abajo los consuman de forma diferenciada sin ensuciar el prompt de entrada.

**Diseño.** Introducir un tipo inmutable `Artifact` y un protocolo de persistencia desacoplado
que no imponga I/O obligatorio en el núcleo:

```python
@dataclass(frozen=True)
class Artifact:
    path: str                          # Ruta relativa o nombre del artefacto (ej: "src/server.py")
    content: str | bytes               # Contenido textual o binario
    media_type: str = "text/plain"     # MIME type ("application/json", "text/markdown", etc.)
    description: str | None = None


@dataclass
class NodeResult:
    node_name: str
    output: Any = None
    artifacts: tuple[Artifact, ...] = ()   # Colección inmutable de artefactos generados
    skipped: bool = False
    error: BaseException | None = None
    reason: str | None = None
```

Para la persistencia física sin acoplar el orquestador al sistema de archivos:

```python
class ArtifactHandler(ABC):
    @abstractmethod
    def save(self, artifact: Artifact, *, workflow_name: str, node_name: str) -> Path:
        ...


class LocalArtifactHandler(ArtifactHandler):
    """Guarda artefactos en un directorio raíz base configurado."""
    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)
```

`Orchestrator` acepta opcionalmente `artifact_handler: ArtifactHandler | None = None`. Si
está presente, persiste automáticamente los artefactos emitidos al terminar cada nodo exitoso.

**Compatibilidad.** `artifacts` tiene como default una tupla vacía `()`; ningún test existente
se altera. Si un nodo no genera artefactos, el flujo opera idéntico a hoy.

**Tests nuevos:** nodo emite `Artifact` textual → se propaga en `NodeResult.artifacts`;
`LocalArtifactHandler` escribe en directorio temporal preservando codificación UTF-8;
nodos dependientes acceden a `result.outputs[node].artifacts` sin ambigüedad.

---

## Fase 6 — Ciclos de Auto-Corrección y Ejecución de Pruebas (*Self-Healing Code Loop*)

*Implementado en `self_healing.py`; ver desviaciones arriba.*

**Problema.** En tareas de generación de software o refactorización, un LLM frecuentemente
produce código con errores sintácticos o tests fallidos. El harness necesita un patrón
robusto donde un agente genere código, un ejecutor valide el resultado en un entorno
aislado (ej. ejecutando `pytest`, `unittest` o analizadores estáticos), y si hay fallos,
el diagnóstico y *traceback* se inyecten automáticamente en una nueva iteración de corrección.

**Diseño.** Combinar `ToolAgent` (Fase 3), `LoopAgent` (Fase 4) y `Artifact` (Fase 5)
en un agente especializado `SelfHealingAgent` o un sub-workflow de convergencia guiada por pruebas:

```python
@dataclass(frozen=True)
class TestExecutionResult:
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float


class TestRunnerTool:
    """Herramienta segura para ejecutar suites de prueba en un subproceso aislado."""
    def __init__(self, cwd: Path | str, timeout: float = 30.0) -> None:
        self.cwd = Path(cwd)
        self.timeout = timeout

    def run_tests(self, command: list[str]) -> TestExecutionResult:
        ...  # subprocess.run con captura estricta de stdout/stderr y timeout


class SelfHealingAgent(Agent):
    """
    Coordina un ciclo de generación -> persistencia de artefactos -> ejecución de tests.
    Si los tests fallan, inyecta stdout/stderr como feedback y reintenta hasta converger.
    """
    def __init__(
        self,
        generator_agent: ModelAgent,
        test_runner: TestRunnerTool,
        test_command: list[str],
        *,
        max_attempts: int = 4,
        name: str | None = None
    ) -> None:
        ...
```

**Flujo de ejecución:**
1. `generator_agent` produce o edita artefactos de código (`Artifact`).
2. Se escriben en el directorio de trabajo del sandbox.
3. `test_runner` ejecuta la suite de validación (ej. `pytest tests/test_functional.py`).
4. Si `exit_code == 0`: el agente concluye exitosamente y emite el código validado.
5. Si `exit_code != 0`: se captura el error/traceback y se construye un mensaje de corrección
   estructurado: `"La suite falló con el siguiente error: {stderr}\nCorrige el archivo conservando la funcionalidad."`
6. Se repite hasta éxito o agotar `max_attempts` (lanzando `SelfHealingError` con los resultados parciales).

**Seguridad y Aislamiento:**
- Timeouts estrictos por ejecución de comando para evitar procesos colgados.
- Ejecución confinada a un directorio de trabajo (`sandbox_dir`).

**Tests nuevos:** suite pasa en primer intento (1 iteración); suite falla en intento 1 y pasa en
intento 2 tras inyectar traceback; agotamiento de `max_attempts` lanza `SelfHealingError` con
historial de diagnósticos.

---

## Fase 7 — Observabilidad y Streaming Basado en Eventos (`WorkflowObserver`)

*Implementado en `observability.py`; ver desviaciones arriba.*

**Problema.** Durante la ejecución de olas concurrentes en el `ThreadPoolExecutor`, el
orquestador es una "caja negra" hasta que concluye cada ola. En entornos de producción o
interfaces interactivas, se requiere visibilidad en tiempo real: saber qué nodos inician,
qué llamadas a herramientas se están procesando y recibir tokens de streaming sin romper
el contrato sincrónico `run() -> WorkflowResult`.

**Diseño.** Implementar el patrón Observer desacoplado y *thread-safe*, sin alterar las
firmas fundamentales de `Agent` ni `Provider`:

```python
class WorkflowObserver(ABC):
    def on_workflow_start(self, workflow_name: str, initial_input: Any) -> None: ...
    def on_wave_start(self, wave_index: int, node_names: list[str]) -> None: ...
    def on_node_start(self, node_name: str, input_value: Any) -> None: ...
    def on_token(self, node_name: str, token: str) -> None: ...
    def on_tool_call(self, node_name: str, tool_name: str, arguments: dict) -> None: ...
    def on_node_finish(self, node_name: str, result: NodeResult) -> None: ...
    def on_workflow_finish(self, result: WorkflowResult) -> None: ...


class ConsoleStreamObserver(WorkflowObserver):
    """Renderiza en terminal el avance de olas, inicio de nodos y tokens en vivo."""
    ...


class JSONLinesTelemetryObserver(WorkflowObserver):
    """Registra eventos estructurados en un log JSONL para observabilidad y auditoría."""
    ...
```

**Integración en el Orquestador:**
```python
class Orchestrator:
    def __init__(
        self,
        *,
        max_workers: int = 4,
        on_error: Literal["raise", "skip"] = "raise",
        observers: list[WorkflowObserver] | None = None,
        artifact_handler: ArtifactHandler | None = None,
    ) -> None:
        self.observers = observers or []
        ...
```

**Por qué eventos y no generadores síncronos:** Un generador `yield` bloquea el hilo consumidor
y rompe la ejecución en paralelo del `ThreadPoolExecutor`. Con callbacks thread-safe, cada hilo
de la ola emite eventos a los observers concurrentemente (usando `threading.Lock` si el observer
lo requiere), manteniendo la arquitectura DAG intacta.

**Tests nuevos:** observer registra el ciclo completo de eventos en orden; múltiples nodos en la
misma ola emiten eventos thread-safe; observer que lanza excepción no detiene la ejecución del
grafo (aislamiento de telemetría).

---

## Fuera del alcance de este plan

- **Persistencia distribuida de estado / Checkpointing en BD.** Guardar el DAG a mitad de
  ejecución en PostgreSQL/Redis solo tiene sentido si aparecen workflows de días de duración
  que deban sobrevivir a reinicios del servidor.
- **Migración a `async`/`await`.** El `ThreadPoolExecutor` con observadores es suficiente y
  óptimo para I/O de red; migrar a asyncio duplicaría todos los adaptadores y herramientas
  sin ganancia de rendimiento medible.
- **Protocolo Agent-to-Agent (A2A) distribuido.** Exponer nodos individuales como microservicios
  HTTP remotos es una capa externa de red que consume este harness, no parte del núcleo.
- **Costo en dinero.** La fase 8 contabiliza *tokens*, no dólares: las tablas de precios por
  modelo envejecen mal y meterían una lista de precios de siete vendors en un paquete sin
  dependencias. Con `Usage` en la mano, el cálculo queda del lado de quien lo necesite.
- **Continuación automática de respuestas truncadas.** Anthropic la sugiere como opción; acá
  se reporta el truncamiento y la decisión queda en el workflow, porque reintentar en
  silencio duplica el gasto que recién ahora se puede ver.

---

## Orden de merge sugerido

```
0.1 entorno + commit base
 ├─ 0.2 final ─────────┐
 ├─ 0.3 content nulo ──┤
 │                     ├─ 1.1 retries/timeouts ─ 1.2 Retrying ─ 1.3 aislamiento ───────────────┐
 │                     │                                                                       ├─ 4 LoopAgent ─┐
 └─ 2 Conversation ─ 3.1 tipos ─ 3.2 vendors ─ 3.3 ToolAgent ─────────────────────────────────┤               │
                       │                                                                       │               ├─ 6 Self-Healing Loop
                       ├─ 5 Artifacts & Storage ───────────────────────────────────────────────┘               │
                       │                                                                                       │
                       └─ 7 WorkflowObserver (Telemetría & Streaming) ─────────────────────────────────────────┘
```

- **Fases 0, 1 y 2** forman la base de estabilidad, resiliencia y contexto.
- **Fase 3** introduce el uso de herramientas e interacción con el entorno.
- **Fase 4 y 5** permiten iteración estructurada y manejo formal de archivos generados.
- **Fase 6** capitaliza las herramientas, bucles y artefactos para auto-corrección autónoma de código.
- **Fase 7** añade observabilidad transversal a todo el ciclo de vida del harness.
