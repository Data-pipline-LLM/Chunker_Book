[ ] plots and images in the pages

## Chunking goal for question generation

Each chunk should focus on one main topic or idea, convey a clear and reasonably self-contained concept, and contain enough evidence to ask at least one question answerable from that chunk. “One concept” does not mean splitting a dependent question-and-answer pair, argument, or sequence of steps.

### Proposed work (not yet implemented)

- [ ] **P1 — Measure quality on real books:** Select a varied set of books (prose, poetry, Q&A, mixed-topic, and noisy OCR). Manually label sample chunks for main topic, conceptual completeness, and whether a question can be answered with evidence from the chunk. Record acceptance criteria and failure examples before changing the algorithm.
- [ ] **P1 — Sample the whole book representatively:** `profile_book()` uses mainly the first 120, middle 240, and last 120 lines for many rates. Check whether chapters or styles between these points are missed. If so, spread samples across the book and its major sections. Acceptance: topic or format changes in different sections appear in the profile or book plan.
- [ ] **P1 — Evaluate topic-focused boundaries:** Review `llm_plan_chunks()` output against labeled examples. Identify chunks that mix unrelated topics or cut a concept before it is complete. Acceptance: each accepted chunk has a nameable main topic and includes the context needed to understand it, either in its text or accompanying context.
- [ ] **P1 — Check whether final chunks support questions:** In the API's default preset, semantic review and repair are disabled. `downstream_trust_review()` rejects only fatal structural problems, and risk flags do not prevent entry into `chunks.jsonl`. Decide whether this check belongs here or in the downstream service, then use real examples to verify that accepted chunks support questions with answers grounded in the same chunk. Do not treat this mode's `quality` scores as independent LLM judgments; they are derived from structural risk weights.
- [ ] **P2 — Balance length and meaning:** Minimum and target lengths may join unrelated short passages, while the maximum may split a long concept. Measure real examples and adjust boundary rules only if needed so conceptual continuity takes priority over the target length while still respecting the model's hard limit.
- [ ] **P2 — Track excluded text:** Exact unit coverage is checked before final filtering, but structural rejection can remove text from `chunks.jsonl`. Record where each rejected unit went and why, then decide whether it needs OCR/chunk repair or is correctly excluded from question generation.
