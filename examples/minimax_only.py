"""Workflow con un solo nodo respaldado por MiniMax -- util para probar la
key de MiniMax sin necesitar tambien una key de Anthropic/OpenAI.

Requiere:
    pip install -e ".[minimax,dotenv]"
    Y tu MINIMAX_API_KEY en el entorno o en .env (ver .env.example).
"""

from ebs_agentic_harness import ModelAgent, Orchestrator, Workflow
from ebs_agentic_harness.providers import MiniMaxProvider

minimax_agent = ModelAgent(
    MiniMaxProvider(model="MiniMax-M3"),
    system="Responde en una sola oracion, en espanol.",
    name="minimax_agent",
)

workflow = Workflow().add(minimax_agent)

if __name__ == "__main__":
    result = Orchestrator().run(workflow, initial_input="Que es la fotosintesis?")
    print("MiniMax ->", result.outputs["minimax_agent"])
