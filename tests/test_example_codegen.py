"""Pins the code extraction in examples/self_healing_codegen.py.

Not testing the example for completeness' sake: a real MiniMax run answered
"calc.py\\n\\n```python\\n..." and the naive first/last-line stripping wrote that
prose into the .py, so all three healing attempts died on a SyntaxError the
parsing had introduced. Cheap to pin, expensive to rediscover.
"""

import importlib.util
from pathlib import Path

EJEMPLO = Path(__file__).resolve().parents[1] / "examples" / "self_healing_codegen.py"


def _load():
    spec = importlib.util.spec_from_file_location("ejemplo_codegen", EJEMPLO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bare_code_passes_through():
    assert _load()._sin_cercas("def f():\n    return 1") == "def f():\n    return 1\n"


def test_a_fenced_block_is_unwrapped():
    reply = "```python\ndef f():\n    return 1\n```"

    assert _load()._sin_cercas(reply) == "def f():\n    return 1\n"


def test_prose_before_the_fence_is_dropped():
    reply = "calc.py\n\n```python\ndef f():\n    return 1\n```\n\nListo!"

    assert _load()._sin_cercas(reply) == "def f():\n    return 1\n"


def test_an_unclosed_fence_still_yields_the_code():
    reply = "Aquí va:\n```python\ndef f():\n    return 1"

    assert _load()._sin_cercas(reply) == "def f():\n    return 1\n"
