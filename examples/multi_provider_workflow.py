"""Un Workflow donde un agente respaldado por Claude alimenta a uno respaldado
por MiniMax -- misma empresa (EBS), dos compañías de modelos distintas.

Requiere:
    pip install -e ".[anthropic,minimax]"

    Y las API keys, ya sea como variables de entorno:
        export ANTHROPIC_API_KEY=...
        export MINIMAX_API_KEY=...
    o copiando .env.example a .env y completándolo ahí (requiere el extra
    'dotenv', incluido en 'dev' y 'providers').
"""

from ebs_agentic_harness import ModelAgent, Orchestrator, Workflow
from ebs_agentic_harness.providers import AnthropicProvider, MiniMaxProvider

claude_summarizer = ModelAgent(
    AnthropicProvider(model="claude-sonnet-5"),
    system="Resume lo que recibas en una sola oración, en español.",
    name="claude_summarizer",
)

minimax_translator = ModelAgent(
    MiniMaxProvider(model="MiniMax-M3"),
    system="Traduce al inglés el texto recibido, sin agregar nada más.",
    name="minimax_translator",
)

workflow = Workflow().add(claude_summarizer).add(
    minimax_translator, depends_on="claude_summarizer"
)

if __name__ == "__main__":
    result = Orchestrator().run(workflow, initial_input="Explica qué es la fotosíntesis.")
    print("Claude ->", result.outputs["claude_summarizer"])
    print("MiniMax ->", result.outputs["minimax_translator"])
