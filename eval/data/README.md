# Benchmark data

None of this is authored here and none of it is committed — together it is
over half a gigabyte. This says where each file comes from and what it is for.

## LoCoMo — `locomo10.json`

Ten long conversations with question–answer pairs annotated with the dialogue
turns holding each answer. The evidence annotation is what makes retrieval
measurable without a judge: a memory either sent the annotated turns or it did
not.

Questions are labelled 1–5; 5 is adversarial and excluded from scoring here, as
Mem0 excludes it, so that a J-score sits on the same scale as their published
92.5.

    https://github.com/snap-research/locomo

## LongMemEval — `lme_s.json`

Questions against a haystack of sessions, annotated with the sessions holding
the answer. Used here for retrieval recall only; answer correctness on it was
never measured.

    https://github.com/xiaowu0162/LongMemEval

## MultiHop-RAG — `mhrag_corpus.json`, `mhrag_queries.json`

609 news articles and 2 556 questions, most needing two to four articles at
once. Used as an external knowledge base sitting beside a conversation, to test
whether one memory can hold two unrelated sources without confusing them.

The 301 `null_query` entries have no answer anywhere in the corpus. They are
the only direct test of invention available here: connect the source, ask
something it cannot answer, and see whether the model refuses.

    https://huggingface.co/datasets/yixuantt/MultiHopRAG

Download both files into this directory:

```bash
curl -L -o mhrag_corpus.json \
  https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json
curl -L -o mhrag_queries.json \
  https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json
```

## `locomo_segments.json` — committed, unlike the rest

Topic boundaries for the ten LoCoMo conversations, produced by the windowed LLM
segmenter (since removed: it measured no better than a character
counter) at roughly twenty model calls per conversation.

It is small and it was paid for. Every bench in `eval/` reads it and reports
segmentation as free, which is true only because this file exists — worth
remembering when quoting the cost of ingest.
