"""Hypothesis 2, stage 1 — the same prompt and corpus, a stronger reader.

Only the model changes: `openai/gpt-5.6-luna` in place of
`openai/gpt-oss-120b`. Same free-vocabulary prompt, same chunking, same
attribution check, same budget policy, and `--limit` takes the corpus in the
same deterministic order, so the two graphs cover the identical articles.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import extract_mhrag as base                                # noqa: E402
base.OUT = HERE / "data" / "mhrag_edges_luna.jsonl"
base.MODEL = "openai/gpt-5.6-luna"
if __name__ == "__main__":
    base.main()
