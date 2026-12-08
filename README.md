# Chunker Book

Chunker Book converts Persian books into **semantic text chunks** for downstream SFT/DPO generation. Submit a PDF for OCR and chunking, or submit OCR JSON to skip the OCR step. The API returns a job ID immediately so a client can track long-running books and download the result when processing finishes.

## How it works

```mermaid
flowchart LR
    PDF[PDF book] --> OCR[External OCR service]
    JSON[OCR JSON] --> NORMALIZE[Normalize page blocks]
    OCR --> NORMALIZE
    NORMALIZE --> CLEAN[Clean lines and remove repeated noise]
    CLEAN --> PROFILE[Profile book and make LLM book plan]
    PROFILE --> UNITS[Build atomic text units]
    UNITS --> GROUPS[Plan semantic chunk boundaries]
    GROUPS --> CHECK[Check structure and tag risks]
    CHECK --> OUT[chunks.jsonl]
```

The chunker keeps source references with each chunk, including page numbers, section labels, line IDs, and unit IDs. The API runs the script with the `sft_dpo_quality` preset and writes structurally accepted chunks to the final `chunks.jsonl` file. A failed chunker or an empty result makes the job fail.

### How each stage works

The details below describe the **API's default `sft_dpo_quality` mode**. The standalone script has other presets with different review and repair behavior.

1. **Normalize OCR → clean lines.** `normalize_ocr_for_chunker()` converts the OCR service's `pages[].cells` into `pages[].blocks`, keeps the raw OCR separately, and prefers plain text for table cells when available. `load_pages_sorted()` reads pages in order and removes duplicate page exports. `infer_repeated_noise_lines()` finds short lines that recur on many pages (at least four pages or 4% of pages); `build_clean_lines()` skips OCR page headers/footers, those repeated lines, and obvious noise. Each surviving line receives an ID and source page/block reference. Numbered items, Q/A markers, and dates are protected from the repeated-line filter.
2. **Profile the book → make a book plan.** `profile_book()` samples the start, middle, and end of the book. It measures signals such as numbered lines, Q/A markers, headings, tables, short lines, and numbered-sequence continuity. These rules classify the book into shapes such as prose, poetry, Q/A, or independent items and choose initial chunk-size limits. `llm_book_plan()` sends the profile and short representative lines to the LLM for a book-wide chunking strategy. If the request is too large, it retries with smaller samples; if all attempts fail in this mode, the job fails.
3. **Build atomic units.** `llm_atomize()` asks the LLM to group ordered lines into small meaningful units, such as a paragraph, heading, numbered item, Q/A pair, or stanza. `validate_atomizer_plan()` checks the returned line ranges; gap filling and size splitting keep source lines accounted for and oversized units manageable. Each unit retains its line IDs, page span, text, and type.
4. **Plan semantic boundaries.** `llm_plan_chunks()` sends batches of units to the LLM and asks where each chunk should end. `validate_planner_plan()` checks the returned unit IDs. `normalize_group_coverage()` removes overlap and fills gaps, and `assert_exact_group_coverage()` requires every nonempty unit to appear exactly once and in order. The default preset disables later boundary rebalancing so the LLM's semantic cuts are preserved.
5. **Check and route.** `chunk_row()` assembles text and source metadata from each group. In the API preset, LLM chunk review and repair are **disabled**. `downstream_trust_review()` rejects only fatal structural problems such as empty or tiny text, text beyond the hard size limit, or residual HTML tables. It adds risk flags and a weight for issues such as short text, weak endings, or probable OCR noise. Flagged but structurally valid chunks remain available for the downstream SFT/DPO service to assess.
6. **Write output.** `process_folder()` assigns stable final IDs and writes accepted rows as one JSON object per line in `chunks.jsonl`. It also writes `manifest.json` and `quality_report.json`; structurally rejected rows go to `chunks_rejected_structural.jsonl`. The API counts final rows and marks the job complete only when at least one exists.

### Job lifecycle

```mermaid
stateDiagram-v2
    [*] --> queued: upload accepted
    queued --> processing: worker starts
    processing --> completed: chunks written
    processing --> failed: OCR or chunker error
    processing --> cancelled: controlled cancellation
    queued --> cancelled: controlled cancellation
```

Within `processing`, progress events report OCR (or OCR skipped), normalization, book planning, atomizing, planning, validation, and finalization. Clients can poll job status or subscribe to Server-Sent Events (SSE).

## Quick start

1. Copy the example configuration and set the OCR and LLM endpoints:

   ```bash
   cp .env.example .env
   ```

   For PDF input, set `OCR_BASE_URL`, `OCR_API_KEY`, and `CHUNKER_LLM_URL`. For OCR JSON input, only the LLM endpoint is needed. `.env.example` also shows multi-endpoint LLM settings.

2. Start the API:

   ```bash
   docker compose up --build -d
   curl 'http://localhost:8080/ready?input_type=pdf'
   ```

3. Submit a book:

   ```bash
   curl -X POST http://localhost:8080/v1/jobs -F 'pdf_file=@book.pdf'
   ```

   To use existing OCR output, send `-F 'ocr_file=@book.json'` instead. The response includes a `job_id`, `status_url`, and `events_url`.

4. Check and download the result, replacing `JOB_ID` with the returned ID:

   ```bash
   curl http://localhost:8080/v1/jobs/JOB_ID
   curl -fL http://localhost:8080/v1/jobs/JOB_ID/download/chunks.jsonl -o chunks.jsonl
   ```

Interactive API documentation is available at [http://localhost:8080/docs](http://localhost:8080/docs). See [README_API.md](README_API.md) for more request examples.

## API at a glance

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/jobs` | Upload one PDF or OCR JSON file and queue a job. |
| `GET /v1/jobs/{job_id}` | Get status, stage, progress, error, and result links. |
| `GET /v1/jobs/{job_id}/events` | Stream progress events over SSE. |
| `GET /v1/jobs/{job_id}/chunks` | Read completed chunks as one JSON array. |
| `GET /v1/jobs/{job_id}/download/chunks.jsonl` | Download the canonical chunk file. |
| `GET /v1/jobs/{job_id}/download/ocr.json` | Download the raw OCR result. |
| `GET /v1/jobs/{job_id}/download/chunker.log` | Download the chunker log. |
| `GET /health`, `GET /ready` | Check liveness and configuration readiness. |

Each line of `chunks.jsonl` is a JSON object with `text` and metadata such as `id`, `doc`, `src`, `ps`/`pe` (page span), `sec` (section path), and `unit_ids`.

## Repository map

| Path | Responsibility |
| --- | --- |
| `api/main.py` | Upload validation, OCR integration, in-process job queue, status, events, and downloads. |
| `src/persian_ocr_chunker_full_llm_v14.py` | OCR ingestion, book profiling, LLM-assisted chunking, quality checks, and CLI. |
| `api/ops_control.py` | Controlled submission, service-token authorization, and cancellation. |
| `api/ops_telemetry.py` | Optional OpenTelemetry/Langfuse tracing. |
| `docker-compose.yml` | Starts the API on port 8080 and mounts `./data/jobs` for persistent job files. |

## Operational notes

- The OCR and LLM services are external dependencies. `/ready` checks configuration, but does not run a sample book through them.
- The API runs one Uvicorn process with an in-process queue. Jobs and artifacts persist under `DATA_ROOT` (default `/data/jobs`); interrupted ordinary processing jobs are marked failed after restart.
- Set `OPS_REQUIRE_SERVICE_AUTH=true` and `OPS_SERVICE_TOKEN` if all `/v1/` routes should require `X-Service-Token`. Controlled submission and cancellation require the service token regardless.
- The chunker script can also run directly on OCR folders with `--input-folders` and `--output-root`; use `--help` for its modes and options.
