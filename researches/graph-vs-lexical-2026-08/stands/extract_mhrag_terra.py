"""Hypothesis 2, a further step up — the same prompt, a stronger reader again.

`openai/gpt-5.6-terra` in place of `gpt-5.6-luna`: same family, so what
changes between the two runs is model capability rather than a different
house style of instruction following.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import extract_mhrag as base                                # noqa: E402
base.OUT = HERE / "data" / "mhrag_edges_terra.jsonl"
base.MODEL = "openai/gpt-5.6-terra"
if __name__ == "__main__":
    base.main()
