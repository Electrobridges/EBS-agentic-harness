"""Generación de código con verificación real: el modelo escribe un módulo, la
suite de pruebas decide si está bien, y el traceback vuelve al modelo hasta que
pasa (o hasta agotar los intentos).

Junta las tres piezas nuevas del harness:
  - Artifact / LocalArtifactHandler: lo que el modelo escribe es un archivo
    catalogado, no un string suelto en el prompt del siguiente nodo.
  - SelfHealingAgent + TestRunnerTool: el veredicto lo da `pytest`, no el modelo.
  - ConsoleStreamObserver / JSONLinesTelemetryObserver: se ve el avance mientras
    corre, y queda un log auditable de cada evento.

Requiere:
    pip install -e ".[anthropic,dev]"     # 'dev' trae pytest, que corre en el sandbox

    Y la API key, como variable de entorno (export ANTHROPIC_API_KEY=...) o en
    un archivo .env (ver .env.example).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from ebs_agentic_harness import (
    AgentOutput,
    Artifact,
    ConsoleStreamObserver,
    JSONLinesTelemetryObserver,
    LocalArtifactHandler,
    ModelAgent,
    Orchestrator,
    SelfHealingAgent,
    SelfHealingError,
    TestRunnerTool,
    Workflow,
    WorkflowError,
)
from ebs_agentic_harness.providers import AnthropicProvider

SANDBOX = Path(__file__).parent / "_sandbox_codegen"
ENTREGABLES = Path(__file__).parent / "_entregables"

ESPECIFICACION = '''\
from calc import media, mediana


def test_media():
    assert media([1, 2, 3]) == 2


def test_mediana_impar():
    assert mediana([3, 1, 2]) == 2


def test_mediana_par():
    assert mediana([4, 1, 3, 2]) == 2.5


def test_lista_vacia():
    assert media([]) is None
    assert mediana([]) is None
'''


class PythonFileAgent(ModelAgent):
    """Un ModelAgent que además publica la respuesta como archivo .py.

    Emite `conversation` para que, si las pruebas fallan, el diagnóstico se
    agregue al mismo hilo: el modelo sigue viendo el pedido original y el
    código que acaba de escribir, así el reintento es una corrección y no un
    intento desde cero.
    """

    def __init__(self, provider, path: str, **kwargs) -> None:
        super().__init__(provider, emit="conversation", **kwargs)
        self.path = path

    def run(self, task):
        convo = super().run(task)
        codigo = _sin_cercas(convo.messages[-1].content)
        return AgentOutput(
            value=convo,
            artifacts=(Artifact(path=self.path, content=codigo, media_type="text/x-python"),),
        )


_BLOQUE_CERCADO = re.compile(r"```[\w+-]*\n(.*?)```", re.DOTALL)


def _sin_cercas(texto: str) -> str:
    """Saca el bloque de código de la respuesta del modelo.

    Mirar solo la primera y la última línea no alcanza: por más que el system
    prompt pida únicamente el archivo, el modelo suele anteponer una línea de
    prosa ("calc.py:") antes de la cerca, y esa línea convierte el módulo
    generado en un SyntaxError — con lo cual el ciclo de sanación gasta todos
    sus intentos corrigiendo un error que introdujo el parseo, no el modelo.
    """
    bloque = _BLOQUE_CERCADO.search(texto)
    if bloque:
        return bloque.group(1).rstrip() + "\n"
    if "```" in texto:
        # Cerca abierta sin cerrar: generación cortada a la mitad.
        _, _, resto = texto.partition("```")
        resto = resto.split("\n", 1)[1] if "\n" in resto else ""
        return resto.replace("```", "").rstrip() + "\n"
    return texto.strip() + "\n"


def main() -> None:
    SANDBOX.mkdir(parents=True, exist_ok=True)
    (SANDBOX / "test_calc.py").write_text(ESPECIFICACION, encoding="utf-8")

    generador = PythonFileAgent(
        AnthropicProvider(model="claude-sonnet-5"),
        path="calc.py",
        system=(
            "Sos un programador Python. Respondé únicamente con el contenido "
            "completo del archivo pedido, sin explicaciones."
        ),
        name="generador",
    )
    sanador = SelfHealingAgent(
        generador,
        TestRunnerTool(SANDBOX, timeout=60.0),
        [sys.executable, "-m", "pytest", "-q"],
        max_attempts=3,
        name="sanador",
    )

    workflow = Workflow(name="codegen").add(sanador)
    orquestador = Orchestrator(
        observers=[
            ConsoleStreamObserver(show_inputs=False),
            JSONLinesTelemetryObserver(Path(__file__).parent / "_telemetria.jsonl"),
        ],
        # El sanador ya escribe en el sandbox para poder correr las pruebas;
        # este handler archiva aparte lo que quedó validado.
        artifact_handler=LocalArtifactHandler(ENTREGABLES),
    )

    pedido = f"Escribí calc.py para que pase esta suite:\n\n{ESPECIFICACION}"
    try:
        resultado = orquestador.run(workflow, initial_input=pedido)
    except WorkflowError as exc:
        # El SelfHealingError del nodo llega envuelto: el Orchestrator aísla la
        # falla de cada nodo y la deja en .partial.failures con el original.
        fallo = exc.partial.failures["sanador"]
        if not isinstance(fallo, SelfHealingError):
            raise
        print(f"\nno convergió en {len(fallo.attempts)} intentos; último stdout:")
        print(fallo.attempts[-1].test_result.stdout[-1500:])
        return

    salida = resultado.outputs["sanador"]
    print(f"\ncódigo validado en {len(salida.attempts)} intento(s), corregido: {salida.healed}")
    for numero, intento in enumerate(salida.attempts, 1):
        veredicto = intento.test_result
        print(f"  intento {numero}: exit {veredicto.exit_code} en {veredicto.duration_seconds:.1f}s")
    print(salida.artifacts[0].content)


if __name__ == "__main__":
    main()
