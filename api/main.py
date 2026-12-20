from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from .ops_control import authorize as authorize_ops, check_cancel, JobCancelled, watch_process, SubmissionLease, ServiceTokenMiddleware


APP_VERSION = "0.2.0"
DATA_ROOT = Path(os.getenv("DATA_ROOT", "/data/jobs")).resolve()
CHUNKER_SCRIPT = Path(
    os.getenv("CHUNKER_SCRIPT", "/app/src/persian_ocr_chunker_full_llm_v14.py")
).resolve()
OCR_BASE_URL = os.getenv("OCR_BASE_URL", "http://192.168.130.77:8091").rstrip("/")
OCR_API_KEY = os.getenv("OCR_API_KEY", "")
OCR_TIMEOUT_SECONDS = int(os.getenv("OCR_TIMEOUT_SECONDS", "7200"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
JOB_WORKERS = max(1, int(os.getenv("JOB_WORKERS", "1")))
OCR_WORKERS = max(1, min(256, int(os.getenv("OCR_WORKERS", "16"))))
CHUNKER_WORKERS = max(1, min(256, int(os.getenv("CHUNKER_WORKERS", "16"))))
CORS_ORIGINS = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]

CHUNKER_LLM_URL = os.getenv("CHUNKER_LLM_URL", "")
CHUNKER_LLM_URLS = os.getenv("CHUNKER_LLM_URLS", "")
CHUNKER_LLM_HOST = os.getenv("CHUNKER_LLM_HOST", "")
CHUNKER_LLM_PORTS = os.getenv("CHUNKER_LLM_PORTS", "")
CHUNKER_LLM_MODEL = os.getenv("CHUNKER_LLM_MODEL", "auto")
CHUNKER_LLM_API_KEY = os.getenv("CHUNKER_LLM_API_KEY", "")
CHUNKER_LLM_TIMEOUT = int(os.getenv("CHUNKER_LLM_TIMEOUT", "240"))
CHUNKER_LLM_CONCURRENCY = max(1, min(64, int(os.getenv("CHUNKER_LLM_CONCURRENCY", "16"))))
CHUNKER_LLM_MAX_RETRIES = max(1, min(10, int(os.getenv("CHUNKER_LLM_MAX_RETRIES", "3"))))
CHUNKER_LLM_MAX_OUTPUT_TOKENS = int(os.getenv("CHUNKER_LLM_MAX_OUTPUT_TOKENS", "1024"))
# Transient semantic failures are requeued instead of becoming terminal immediately.
# This preserves configured concurrency: the failed worker is released and the book
# re-enters the executor later, at the tail of the queue.
CHUNKER_TRANSIENT_MAX_REQUEUES = max(0, min(10, int(os.getenv("CHUNKER_TRANSIENT_MAX_REQUEUES", "3"))))
CHUNKER_TRANSIENT_REQUEUE_BASE_SEC = max(1.0, float(os.getenv("CHUNKER_TRANSIENT_REQUEUE_BASE_SEC", "15")))
CHUNKER_TRANSIENT_REQUEUE_MAX_SEC = max(
    CHUNKER_TRANSIENT_REQUEUE_BASE_SEC,
    float(os.getenv("CHUNKER_TRANSIENT_REQUEUE_MAX_SEC", "120")),
)
ATOMIZER_OVERLAP_LINES = int(os.getenv("ATOMIZER_OVERLAP_LINES", "8"))
PLANNER_OVERLAP_UNITS = int(os.getenv("PLANNER_OVERLAP_UNITS", "4"))

TERMINAL = {"completed", "failed", "cancelled"}
EXECUTOR = ThreadPoolExecutor(max_workers=JOB_WORKERS, thread_name_prefix="chunker-job")
OCR_EXECUTOR = ThreadPoolExecutor(max_workers=OCR_WORKERS, thread_name_prefix="chunker-ocr")
CHUNKER_EXECUTOR = ThreadPoolExecutor(max_workers=CHUNKER_WORKERS, thread_name_prefix="chunker-semantic")
STATUS_LOCK = threading.Lock()

DATA_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Persian Book Chunker API",
    version=APP_VERSION,
    description=(
        "PDF or pre-OCR JSON → Full-LLM BookPlan/Atomizer/Planner → chunks.jsonl. "
        "Designed as a job API so a UI can show readable progress and errors."
    ),
)
app.add_middleware(ServiceTokenMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False if CORS_ORIGINS == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class JobAccepted(BaseModel):
    job_id: str
    status: str
    status_url: str
    events_url: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_dir(job_id: str) -> Path:
    # UUID validation avoids arbitrary path traversal.
    try:
        normalized = str(uuid.UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    return DATA_ROOT / normalized


def paths_for(job_id: str) -> Dict[str, Path]:
    root = job_dir(job_id)
    return {
        "root": root,
        "source": root / "source" / "book.pdf",
        "ocr_input": root / "source" / "ocr.json",
        "ocr_raw": root / "ocr" / "ocr_raw.json",
        "ocr_book": root / "ocr" / "book",
        "ocr_normalized": root / "ocr" / "book" / "ocr.json",
        "chunker_root": root / "chunker",
        "status": root / "status.json",
        "events": root / "events.jsonl",
        "chunker_log": root / "chunker.log",
    }


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_status(job_id: str) -> Dict[str, Any]:
    p = paths_for(job_id)["status"]
    if not p.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    return read_json(p)


def write_status(job_id: str, **changes: Any) -> Dict[str, Any]:
    p = paths_for(job_id)["status"]
    with STATUS_LOCK:
        current = read_json(p) if p.exists() else {"job_id": job_id, "created_at": utc_now()}
        current.update(changes)
        current["updated_at"] = utc_now()
        atomic_write_json(p, current)
    return current


def emit_event(
    job_id: str,
    *,
    level: str,
    stage: str,
    message: str,
    progress: Optional[int] = None,
    code: Optional[str] = None,
) -> None:
    p = paths_for(job_id)["events"]
    event: Dict[str, Any] = {
        "ts": utc_now(),
        "level": level,
        "stage": stage,
        "message": message,
    }
    if progress is not None:
        event["progress"] = max(0, min(100, int(progress)))
    if code:
        event["code"] = code
    p.parent.mkdir(parents=True, exist_ok=True)
    with STATUS_LOCK:
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


def set_stage(job_id: str, stage: str, progress: int, message: str) -> None:
    status = read_status(job_id)
    # Avoid noisy duplicate UI events.
    duplicate = (
        status.get("stage") == stage
        and status.get("progress") == progress
        and status.get("message") == message
    )
    write_status(job_id, status="processing", stage=stage, progress=progress, message=message)
    if not duplicate:
        emit_event(job_id, level="info", stage=stage, progress=progress, message=message)


def fail_job(job_id: str, stage: str, code: str, message: str, details: Optional[str] = None) -> None:
    err: Dict[str, Any] = {"code": code, "stage": stage, "message": message}
    if details:
        err["details"] = details[-12000:]
    progress = min(99, int(read_status(job_id).get("progress") or 0))
    write_status(
        job_id,
        status="failed",
        stage=stage,
        progress=progress,
        message=message,
        error=err,
        completed_at=utc_now(),
    )
    emit_event(job_id, level="error", stage=stage, progress=progress, message=message, code=code)


def normalize_ocr_for_chunker(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize this OCR service's pages[].cells schema to pages[].blocks.

    Raw OCR is stored separately. This function does not summarize or rewrite
    prose. For Table cells only, plain_text is preferred when available so
    downstream structural checks do not receive avoidable HTML markup.
    """
    pages = raw.get("pages")
    if not isinstance(pages, list):
        raise ValueError("OCR response does not contain a pages array")

    normalized_pages = []
    for index, page in enumerate(pages):
        if not isinstance(page, dict):
            continue
        cells = page.get("cells")
        if not isinstance(cells, list):
            cells = page.get("blocks")
        if not isinstance(cells, list):
            cells = []

        blocks = []
        for cell in cells:
            if not isinstance(cell, dict):
                continue
            category = str(cell.get("category") or "Text")
            text = str(cell.get("text") or "")
            if category.lower() == "table" and str(cell.get("plain_text") or "").strip():
                text = str(cell.get("plain_text"))
            block = dict(cell)
            block["category"] = category
            block["text"] = text
            blocks.append(block)

        normalized_pages.append(
            {
                "page_no": page.get("page_no", index),
                "blocks": blocks,
            }
        )

    if not normalized_pages:
        raise ValueError("OCR response contains no usable pages")
    if not any(str(block.get("text") or "").strip()
               for page in normalized_pages for block in page["blocks"]):
        raise ValueError("OCR pages contain no text blocks; expected pages[].cells or pages[].blocks")
    return {"pages": normalized_pages}


def call_ocr(job_id: str, pdf_path: Path) -> Dict[str, Any]:
    if not OCR_API_KEY:
        raise RuntimeError("OCR_API_KEY is not configured")

    url = f"{OCR_BASE_URL}/ocr/pdf"
    headers = {"Authorization": f"Bearer {OCR_API_KEY}"}
    data = {
        "prompt_mode": "prompt_layout_all_en",
        "post_correct": "false",
        "quality_retry": "true",
        "quality_max_retries": "1",
    }
    timeout = httpx.Timeout(
        connect=20.0,
        read=float(OCR_TIMEOUT_SECONDS),
        write=float(OCR_TIMEOUT_SECONDS),
        pool=20.0,
    )
    with pdf_path.open("rb") as f, httpx.Client(timeout=timeout) as client:
        response = client.post(
            url,
            headers=headers,
            data=data,
            files={"pdf_file": (pdf_path.name, f, "application/pdf")},
        )
    if response.status_code >= 400:
        detail = response.text[:6000]
        raise RuntimeError(f"OCR HTTP {response.status_code}: {detail}")
    try:
        obj = response.json()
    except Exception as exc:
        raise RuntimeError(f"OCR returned non-JSON response: {response.text[:2000]}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError("OCR returned an unexpected JSON value")
    return obj


def chunker_command(input_folder: Path, output_root: Path) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(CHUNKER_SCRIPT),
        "--input-folders",
        str(input_folder),
        "--output-root",
        str(output_root),
        "--workers",
        "1",
        "--preset",
        "sft_dpo_quality",
        "--output-mode",
        "minimal",
        "--force",
        "--llm-concurrency",
        str(CHUNKER_LLM_CONCURRENCY),
        "--llm-timeout",
        str(CHUNKER_LLM_TIMEOUT),
        "--llm-max-retries",
        str(CHUNKER_LLM_MAX_RETRIES),
        "--llm-max-output-tokens",
        str(CHUNKER_LLM_MAX_OUTPUT_TOKENS),
        "--atomizer-overlap-lines",
        str(ATOMIZER_OVERLAP_LINES),
        "--planner-overlap-units",
        str(PLANNER_OVERLAP_UNITS),
        "--llm-model",
        CHUNKER_LLM_MODEL,
    ]
    if os.getenv("CHUNKER_LLM_RESPONSE_FORMAT_JSON", "false").lower() in {"1", "true", "yes"}:
        cmd.append("--response-format-json")
    if CHUNKER_LLM_URLS:
        cmd += ["--llm-urls", CHUNKER_LLM_URLS]
    elif CHUNKER_LLM_HOST and CHUNKER_LLM_PORTS:
        cmd += ["--llm-host", CHUNKER_LLM_HOST, "--llm-ports", CHUNKER_LLM_PORTS]
    elif CHUNKER_LLM_URL:
        cmd += ["--llm-url", CHUNKER_LLM_URL]
    if CHUNKER_LLM_API_KEY:
        cmd += ["--llm-api-key", CHUNKER_LLM_API_KEY]
    return cmd


PWIN_RE = re.compile(r"pwin=(\d+)/(\d+)")


def user_friendly_chunker_progress(job_id: str, line: str, memory: Dict[str, Any]) -> None:
    """Convert verbose CLI logs to low-noise user-facing progress events."""
    stage = None
    progress = None
    message = None

    if "[BOOK_PLAN_LLM_CALL]" in line:
        stage, progress, message = "book_plan", 40, "Analyzing the book structure"
    elif "[BOOK_PLAN_LLM_DONE]" in line:
        stage, progress, message = "book_plan", 45, "Book strategy is ready"
    elif "[ATOMIZER_PARALLEL]" in line or "[ATOMIZER_LLM_CALL]" in line:
        stage, progress, message = "atomizing", 48, "Finding semantic atomic units"
    elif "[ATOMIZER_LLM_DONE]" in line:
        m = PWIN_RE.search(line)
        if m:
            i, n = int(m.group(1)), max(1, int(m.group(2)))
            progress = 48 + round(18 * i / n)
        else:
            progress = 60
        stage, message = "atomizing", "Semantic atomization in progress"
    elif "[PLANNER_PARALLEL]" in line or "[PLANNER_LLM_CALL]" in line:
        stage, progress, message = "planning", 70, "Building coherent chunks from atomic units"
    elif "[PLANNER_LLM_DONE]" in line:
        m = PWIN_RE.search(line)
        if m:
            i, n = int(m.group(1)), max(1, int(m.group(2)))
            progress = 70 + round(17 * i / n)
        else:
            progress = 82
        stage, message = "planning", "Chunk planning in progress"
    elif "[GROUP_COVERAGE]" in line:
        stage, progress, message = "validating", 91, "Validating exact text coverage"
    elif "[DONE]" in line:
        stage, progress, message = "finalizing", 96, "Chunking completed; preparing output"

    if stage is None:
        return
    # Parallel windows may finish out of order. Keep UI progress monotonic.
    stage_key = f"max_progress:{stage}"
    progress = max(int(progress), int(memory.get(stage_key, 0)))
    memory[stage_key] = progress
    key = (stage, progress, message)
    if memory.get("last") == key:
        return
    memory["last"] = key
    set_stage(job_id, stage, progress, str(message))



_TRANSIENT_FAILURE_MARKERS = (
    "llm_transient_failure",
    "http 408",
    "http 425",
    "http 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "connecterror",
    "connection refused",
    "connection reset",
    "remote disconnected",
    "remotedisconnected",
    "temporarily unavailable",
    "timed out",
    "timeouterror",
    "llm_gateway_queue_full",
    "upstream llm transport error",
    "upstream llm timeout",
)


def is_transient_chunker_error(exc: BaseException | str) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _TRANSIENT_FAILURE_MARKERS)


def _schedule_transient_requeue(job_id: str, delay: float) -> None:
    """Re-enter the semantic executor after a delay without occupying a worker.

    Status remains ``queued`` during the delay, so Book2SFT keeps polling the
    same downstream job instead of turning a recoverable LLM outage into a
    terminal parent failure. ``ThreadPoolExecutor.submit`` places the work after
    jobs already waiting at the time the timer fires.
    """
    def submit_later() -> None:
        try:
            p = paths_for(job_id)
            if (p["root"] / "cancel.requested").exists():
                write_status(
                    job_id,
                    status="cancelled",
                    stage="cancelled",
                    message="Cancellation acknowledged while waiting to retry",
                    completed_at=utc_now(),
                )
                emit_event(
                    job_id, level="info", stage="cancelled",
                    message="Cancellation acknowledged while waiting to retry",
                )
                return
            status = read_status(job_id)
            if status.get("status") != "queued" or status.get("stage") != "retry_wait":
                return
            write_status(
                job_id,
                stage="queued",
                message=(
                    f"Retry {status.get('transient_requeues', 0)}/"
                    f"{CHUNKER_TRANSIENT_MAX_REQUEUES} re-entered the semantic queue"
                ),
            )
            emit_event(
                job_id,
                level="info",
                stage="queued",
                message="Transient failure retry placed at the end of the semantic queue",
            )
            _submit_job(job_id, read_status(job_id))
        except Exception as exc:
            # Never silently strand a job if the delayed enqueue itself fails.
            try:
                fail_job(
                    job_id,
                    "retry_wait",
                    "CHUNKER_REQUEUE_FAILED",
                    "Could not requeue semantic chunking",
                    details=f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                pass

    timer = threading.Timer(delay, submit_later)
    timer.daemon = True
    timer.start()


def requeue_transient_failure(job_id: str, exc: BaseException) -> bool:
    """Return True when a transient Chunker failure was converted to requeue."""
    semantic = "LLM_SEMANTIC_RETRY_EXHAUSTED" in str(exc)
    if CHUNKER_TRANSIENT_MAX_REQUEUES <= 0 or not (semantic or is_transient_chunker_error(exc)):
        return False
    reason = "Invalid LLM output" if semantic else "Transient LLM/network failure"
    status = read_status(job_id)
    used = int(status.get("transient_requeues") or 0)
    if used >= CHUNKER_TRANSIENT_MAX_REQUEUES:
        return False

    retry_number = used + 1
    # Exponential backoff prevents a vLLM outage from becoming a retry storm.
    delay = min(
        CHUNKER_TRANSIENT_REQUEUE_MAX_SEC,
        CHUNKER_TRANSIENT_REQUEUE_BASE_SEC * (2 ** used),
    )
    # Desynchronize many books that observed the same short vLLM outage.
    delay *= random.uniform(0.8, 1.2)
    details = str(exc)[-12000:]
    write_status(
        job_id,
        status="queued",
        stage="retry_wait",
        # Do not publish 100% while the same downstream job is still recoverable.
        progress=min(99, int(status.get("progress") or 0)),
        message=(
            f"{reason}; retry {retry_number}/"
            f"{CHUNKER_TRANSIENT_MAX_REQUEUES} will return to the queue in {delay:.0f}s"
        ),
        error=None,
        completed_at=None,
        transient_requeues=retry_number,
        transient_retry_delay_sec=delay,
        retry_not_before=time.time() + delay,
        last_transient_error=details,
    )
    emit_event(
        job_id,
        level="warning",
        stage="retry_wait",
        progress=min(99, int(status.get("progress") or 0)),
        code="CHUNKER_TRANSIENT_REQUEUED",
        message=(
            f"{reason}; requeueing semantic chunking "
            f"({retry_number}/{CHUNKER_TRANSIENT_MAX_REQUEUES})"
        ),
    )
    _schedule_transient_requeue(job_id, delay)
    return True

def run_chunker(job_id: str, input_folder: Path, output_root: Path) -> Path:
    p = paths_for(job_id)
    output_root.mkdir(parents=True, exist_ok=True)
    cmd = chunker_command(input_folder, output_root)
    # A startup failure must not be reported with the previous run's manifest.
    (output_root / "run_manifest.json").unlink(missing_ok=True)
    progress_memory: Dict[str, Any] = {}

    retry_count = int(read_status(job_id).get("transient_requeues") or 0)
    log_mode = "a" if retry_count else "w"
    with p["chunker_log"].open(log_mode, encoding="utf-8") as logf:
        if retry_count:
            logf.write(f"\n[TRANSIENT_JOB_RETRY] requeue={retry_count}/{CHUNKER_TRANSIENT_MAX_REQUEUES}\n")
            logf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        stop_watch = threading.Event()
        watcher = threading.Thread(target=watch_process, args=(proc, p['root'], stop_watch), daemon=True)
        watcher.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            logf.write(line)
            logf.flush()
            user_friendly_chunker_progress(job_id, line, progress_memory)
        rc = proc.wait()
        stop_watch.set()
        watcher.join(timeout=1)
        check_cancel(p['root'])

    if rc != 0:
        manifest = output_root / "run_manifest.json"
        details = ""
        if manifest.exists():
            try:
                details = json.dumps(read_json(manifest), ensure_ascii=False, indent=2)
            except Exception:
                details = ""
        if not details and p["chunker_log"].exists():
            lines = p["chunker_log"].read_text(encoding="utf-8", errors="replace").splitlines()
            details = "\n".join(lines[-80:])
        raise RuntimeError(f"Chunker exited with code {rc}\n{details}")

    candidates = sorted(output_root.glob("*/chunks.jsonl"))
    candidates = [x for x in candidates if "_llm_cache" not in x.parts]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one chunks.jsonl, found {len(candidates)}")
    return candidates[0]


def count_jsonl(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def run_job(job_id: str) -> None:
    p = paths_for(job_id)
    try:
        check_cancel(p['root'])
        existing = read_status(job_id)
        write_status(
            job_id,
            status="processing",
            started_at=existing.get("started_at") or utc_now(),
            error=None,
            completed_at=None,
        )

        input_type = read_status(job_id).get("input_type", "pdf")
        if input_type == "ocr_json":
            # Never contact the OCR service for a supplied OCR result.
            raw = read_json(p["ocr_input"])
            set_stage(job_id, "ocr_skipped", 30, "OCR skipped: supplied OCR JSON")
            emit_event(job_id, level="info", stage="ocr_skipped", progress=30,
                       message="OCR API was not called; using supplied OCR JSON")
        elif read_status(job_id).get('controlled') and p['ocr_raw'].exists():
            raw = read_json(p['ocr_raw'])
        else:
            set_stage(job_id, "ocr", 5, "Sending PDF to OCR service")
            raw = call_ocr(job_id, p["source"])
            pages = raw.get("pages") if isinstance(raw.get("pages"), list) else []
            set_stage(job_id, "ocr", 30, f"OCR completed ({len(pages)} pages)")
        check_cancel(p['root'])
        p["ocr_raw"].parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p["ocr_raw"], raw)

        set_stage(job_id, "normalizing", 34, "Preparing OCR output for semantic chunking")
        normalized = normalize_ocr_for_chunker(raw)
        p["ocr_book"].mkdir(parents=True, exist_ok=True)
        atomic_write_json(p["ocr_normalized"], normalized)

        # Controlled Book2SFT execution can stop after OCR. The Temporal OCR
        # stage then completes and releases its own capacity before the separate
        # semantic Chunker stage is admitted. Legacy direct PDF submissions keep
        # the original combined behavior.
        if read_status(job_id).get("stage_mode") == "ocr-only":
            check_cancel(p['root'])
            pages = raw.get("pages") if isinstance(raw.get("pages"), list) else []
            write_status(
                job_id,
                status="completed",
                stage="ocr_completed",
                progress=100,
                message=f"OCR completed ({len(pages)} pages); ready for semantic chunking",
                completed_at=utc_now(),
                result={
                    "input_type": "pdf",
                    "ocr_skipped": False,
                    "page_count": len(pages),
                    "ocr_download_url": f"/v1/jobs/{job_id}/download/ocr.json",
                },
            )
            emit_event(
                job_id,
                level="success",
                stage="ocr_completed",
                progress=100,
                message=f"OCR completed ({len(pages)} pages)",
            )
            return

        set_stage(job_id, "chunking", 38, "Starting Full-LLM semantic chunker")
        checkpoint = p['root'] / 'chunker_done.json'
        if read_status(job_id).get('controlled') and checkpoint.exists():
            chunks_path = p['root'] / read_json(checkpoint)['path']
            if p['root'].resolve() not in chunks_path.resolve().parents:
                raise RuntimeError('invalid chunk checkpoint')
        else:
            chunks_path = run_chunker(job_id, p["ocr_book"], p["chunker_root"])
            atomic_write_json(checkpoint, {'path': str(chunks_path.relative_to(p['root']))})
        check_cancel(p['root'])
        chunk_count = count_jsonl(chunks_path)

        if chunk_count <= 0:
            raise RuntimeError("Chunker completed but produced zero chunks")

        relative_chunks = str(chunks_path.relative_to(p["root"]))
        write_status(
            job_id,
            status="completed",
            stage="completed",
            progress=100,
            message=f"Completed successfully ({chunk_count} chunks)",
            completed_at=utc_now(),
            result={
                "input_type": input_type,
                "ocr_skipped": input_type == "ocr_json",
                "chunk_count": chunk_count,
                "chunks_path": relative_chunks,
                "chunks_json_url": f"/v1/jobs/{job_id}/chunks",
                "chunks_jsonl_download_url": f"/v1/jobs/{job_id}/download/chunks.jsonl",
                "ocr_download_url": f"/v1/jobs/{job_id}/download/ocr.json",
                "log_download_url": f"/v1/jobs/{job_id}/download/chunker.log",
            },
        )
        emit_event(
            job_id,
            level="success",
            stage="completed",
            progress=100,
            message=f"Completed successfully ({chunk_count} chunks)",
        )
    except JobCancelled:
        write_status(job_id, status='cancelled', stage='cancelled', message='Cancellation acknowledged', completed_at=utc_now())
        emit_event(job_id, level='info', stage='cancelled', message='Cancellation acknowledged')
    except Exception as exc:
        status = read_status(job_id)
        stage = str(status.get("stage") or "unknown")
        # Transport failures and explicitly exhausted semantic corrections
        # get a bounded requeue; malformed OCR, permanent request errors and
        # structural hard-limit failures remain terminal.
        if stage not in {"ocr", "normalizing"} and requeue_transient_failure(job_id, exc):
            return
        if stage == "ocr":
            code = "OCR_FAILED"
            user_message = "OCR processing failed"
        elif stage == "normalizing":
            code = "OCR_NORMALIZATION_FAILED"
            user_message = "OCR output could not be prepared for chunking"
        else:
            code = "CHUNKER_FAILED"
            user_message = "Semantic chunking failed"
        fail_job(job_id, stage, code, user_message, details=str(exc))


def _submit_job(job_id: str, status: Optional[Dict[str, Any]] = None) -> None:
    """Route controlled OCR and semantic chunking to independent worker pools."""
    current = status or read_status(job_id)
    if current.get('stage_mode') == 'ocr-only':
        OCR_EXECUTOR.submit(run_job, job_id)
    elif current.get('input_type') == 'ocr_json':
        CHUNKER_EXECUTOR.submit(run_job, job_id)
    else:
        # Backward-compatible direct PDF API: retain its combined pipeline pool.
        EXECUTOR.submit(run_job, job_id)


def artifact_path(job_id: str, kind: str) -> Path:
    p = paths_for(job_id)
    status = read_status(job_id)
    if kind == "ocr":
        result = p["ocr_raw"]
    elif kind == "log":
        result = p["chunker_log"]
    elif kind == "chunks":
        rel = ((status.get("result") or {}).get("chunks_path"))
        if not rel:
            raise HTTPException(status_code=409, detail="Chunks are not available yet")
        result = p["root"] / rel
    else:
        raise HTTPException(status_code=404, detail="Artifact not found")
    if not result.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return result


@app.on_event("startup")
def startup_reconcile() -> None:
    """Mark stale in-process jobs as failed after a container/server restart."""
    for status_path in DATA_ROOT.glob("*/status.json"):
        try:
            status = read_json(status_path)
            if status.get("status") in {"queued", "processing", "cancel_requested"}:
                jid = str(status.get("job_id") or status_path.parent.name)
                if status.get('status') == 'queued':
                    if status.get('stage') == 'retry_wait':
                        delay = max(0.0, float(status.get('retry_not_before') or 0) - time.time())
                        _schedule_transient_requeue(jid, delay)
                    else:
                        _submit_job(jid, status)
                    continue
                recoverable = (
                    (status.get('stage_mode') == 'ocr-only' and paths_for(jid)['ocr_raw'].exists())
                    or (status.get('input_type') == 'ocr_json')
                    or (status_path.parent / 'chunker_done.json').exists()
                    or (status_path.parent / 'cancel.requested').exists()
                )
                if status.get('controlled') and recoverable:
                    _submit_job(jid, status)
                    continue
                fail_job(
                    jid,
                    str(status.get("stage") or "server"),
                    "SERVER_RESTARTED",
                    "The API restarted while this job was running. Submit the input again.",
                )
        except Exception:
            continue


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": APP_VERSION,
        "job_workers": JOB_WORKERS,
        "ocr_workers": OCR_WORKERS,
        "chunker_workers": CHUNKER_WORKERS,
    }


@app.get("/ready")
def ready(input_type: str = "pdf") -> Dict[str, Any]:
    if input_type not in {"pdf", "ocr_json"}:
        raise HTTPException(status_code=400, detail="input_type must be pdf or ocr_json")
    llm_configured = bool(CHUNKER_LLM_URLS or CHUNKER_LLM_URL or (CHUNKER_LLM_HOST and CHUNKER_LLM_PORTS))
    checks = {
        "chunker_script": CHUNKER_SCRIPT.exists(),
        "ocr_api_key": bool(OCR_API_KEY),
        "llm_endpoint": llm_configured,
        "data_root": DATA_ROOT.exists(),
    }
    # OCR API credentials are not required to process an already-OCRed book.
    required = {name: ok for name, ok in checks.items()
                if name != "ocr_api_key" or input_type == "pdf"}
    if not all(required.values()):
        raise HTTPException(status_code=503, detail={"status": "not_ready", "input_type": input_type, "checks": checks})
    return {"status": "ready", "input_type": input_type, "checks": checks}


def inherit_semantic_cache(job_id: str, previous_id: str, input_sha256: str) -> bool:
    """Best-effort reuse on a controlled manual retry. Never reuse final outputs."""
    try:
        if str(uuid.UUID(previous_id)) != previous_id or previous_id == job_id:
            return False
        previous = read_status(previous_id)
        if (not previous.get("controlled") or previous.get("status") != "failed"
                or previous.get("input_sha256") != input_sha256 or not input_sha256
                or previous.get("stage_mode") != "full"):
            return False
        src = paths_for(previous_id)["chunker_root"] / "_llm_cache"
        dst = paths_for(job_id)["chunker_root"] / "_llm_cache"
        if not src.is_dir() or src.is_symlink():
            return False
        # The cache contains only data, not executable files. Skip links.
        for directory, dirs, files in os.walk(src, followlinks=False):
            here = Path(directory)
            dirs[:] = [d for d in dirs if not (here / d).is_symlink()]
            for filename in files:
                source = here / filename
                if source.is_symlink() or source.suffix != ".json" or not source.is_file():
                    continue
                target = dst / source.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copy2(source, target)
        return True
    except Exception:
        return False  # cache loss is a performance issue, not a submission failure


async def _create_job(
    request: Request,
    pdf_file: Optional[UploadFile] = File(None),
    ocr_file: Optional[UploadFile] = File(None),
    input_file: Optional[UploadFile] = File(None),
) -> JobAccepted:
    """Keep legacy pdf_file clients working; OCR JSON can use ocr_file or input_file."""
    supplied = [f for f in (pdf_file, ocr_file, input_file) if f is not None]
    if len(supplied) != 1:
        raise HTTPException(status_code=422, detail="Supply exactly one of pdf_file, ocr_file, input_file")
    upload = supplied[0]
    name = upload.filename or ""
    extension = Path(name).suffix.lower()
    if extension not in {".pdf", ".json"}:
        raise HTTPException(status_code=415, detail="Only PDF or OCR JSON (.json) is accepted")
    if ocr_file is not None and extension != ".json":
        raise HTTPException(status_code=415, detail="ocr_file must be .json")
    input_type = "ocr_json" if extension == ".json" else "pdf"
    stage_mode = (request.headers.get("X-Chunker-Mode") or "full").strip().lower()
    if stage_mode not in {"full", "ocr-only"}:
        raise HTTPException(status_code=422, detail="X-Chunker-Mode must be full or ocr-only")
    if stage_mode == "ocr-only":
        if input_type != "pdf":
            raise HTTPException(status_code=422, detail="ocr-only mode requires a PDF input")
        if not request.scope.get("ops_job_id"):
            raise HTTPException(status_code=403, detail="ocr-only mode is reserved for controlled pipeline jobs")

    jid = request.scope.get('ops_job_id') or str(uuid.uuid4())
    p = paths_for(jid)
    dest = p["ocr_input"] if input_type == "ocr_json" else p["source"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    digest = hashlib.sha256()
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit")
                out.write(chunk)
                digest.update(chunk)
        if request.scope.get('ops_job_id') and digest.hexdigest() != request.headers.get('X-Input-SHA256'):
            raise HTTPException(409, 'input checksum mismatch')
        if input_type == "pdf":
            with dest.open("rb") as f:
                if f.read(5) != b"%PDF-":
                    raise HTTPException(status_code=400, detail="Uploaded file does not have a valid PDF signature")
        else:
            try:
                obj = read_json(dest)
                if not isinstance(obj, dict):
                    raise ValueError("OCR JSON must be a JSON object")
                normalize_ocr_for_chunker(obj)
            except (ValueError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid OCR JSON: {exc}") from exc
    except Exception:
        if request.scope.get('ops_job_id'):
            dest.unlink(missing_ok=True)
        else:
            shutil.rmtree(p["root"], ignore_errors=True)
        raise
    finally:
        await upload.close()

    base = str(request.base_url).rstrip("/")
    initial = {
        'controlled': bool(request.scope.get('ops_job_id')),
        'stage_mode': stage_mode,
        'input_sha256': request.headers.get('X-Input-SHA256', ''),
        "job_id": jid,
        "filename": name,
        "size_bytes": size,
        "input_type": input_type,
        "ocr_skipped": input_type == "ocr_json",
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "message": "OCR JSON uploaded; OCR will be skipped" if input_type == "ocr_json" else "PDF uploaded; waiting for processing",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "error": None,
        "result": None,
        "transient_requeues": 0,
    }
    previous_id = request.headers.get("X-Chunker-Resume-From")
    if initial["controlled"] and stage_mode == "full" and previous_id:
        initial["cache_inherited"] = inherit_semantic_cache(jid, previous_id, digest.hexdigest())
    atomic_write_json(p["status"], initial)
    emit_event(jid, level="info", stage="queued", progress=0, message=initial["message"])
    _submit_job(jid, initial)
    return JobAccepted(
        job_id=jid,
        status="queued",
        status_url=f"{base}/v1/jobs/{jid}",
        events_url=f"{base}/v1/jobs/{jid}/events",
    )


@app.post('/v1/jobs', response_model=JobAccepted, status_code=202)
async def create_job(request: Request, pdf_file: Optional[UploadFile] = File(None),
                     ocr_file: Optional[UploadFile] = File(None), input_file: Optional[UploadFile] = File(None)):
    operation = request.headers.get('X-Operation-ID')
    if not operation:
        return await _create_job(request, pdf_file, ocr_file, input_file)
    authorize_ops(request)
    if len(operation) > 128:
        raise HTTPException(422, 'invalid operation id')
    jid = str(uuid.uuid5(uuid.NAMESPACE_URL, operation))
    root = job_dir(jid)
    with SubmissionLease(root):
        if (root / 'cancel.requested').exists():
            raise HTTPException(409, 'submission cancelled')
        if paths_for(jid)['status'].exists():
            status = read_status(jid)
            if status.get('input_sha256') != request.headers.get('X-Input-SHA256', ''):
                raise HTTPException(409, 'operation input differs')
            base = str(request.base_url).rstrip('/')
            return JobAccepted(job_id=jid, status=status['status'], status_url=f'{base}/v1/jobs/{jid}', events_url=f'{base}/v1/jobs/{jid}/events')
        request.scope['ops_job_id'] = jid
        return await _create_job(request, pdf_file, ocr_file, input_file)


@app.post('/v1/jobs/{job_id}/cancel')
def cancel_job(job_id: str, request: Request):
    authorize_ops(request)
    root = job_dir(job_id)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'cancel.requested').touch()
    if not paths_for(job_id)['status'].exists():
        return {'job_id': job_id, 'status': 'cancelled'}
    status = read_status(job_id)
    if status.get('status') == 'queued' and status.get('stage') == 'retry_wait':
        # No worker owns this job while it waits for delayed requeue, so cancel
        # can be acknowledged immediately instead of waiting for the timer.
        status = write_status(
            job_id, status='cancelled', stage='cancelled',
            message='Cancellation acknowledged while waiting to retry',
            completed_at=utc_now(),
        )
        emit_event(job_id, level='info', stage='cancelled', message='Cancellation acknowledged while waiting to retry')
    elif status['status'] not in TERMINAL:
        status = write_status(job_id, status='cancel_requested', message='Waiting for the active stage to exit')
    return status


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    return read_status(job_id)


@app.get("/v1/jobs/{job_id}/chunks")
def get_chunks(job_id: str) -> Dict[str, Any]:
    status = read_status(job_id)
    if status.get("status") == "failed":
        raise HTTPException(status_code=409, detail={"message": "Job failed", "error": status.get("error")})
    if status.get("status") != "completed":
        raise HTTPException(status_code=409, detail={"message": "Job is not completed", "status": status.get("status"), "stage": status.get("stage"), "progress": status.get("progress")})
    path = artifact_path(job_id, "chunks")
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return {"job_id": job_id, "count": len(chunks), "chunks": chunks}


@app.get("/v1/jobs/{job_id}/download/chunks.jsonl")
def download_chunks(job_id: str) -> FileResponse:
    path = artifact_path(job_id, "chunks")
    return FileResponse(path, media_type="application/x-ndjson", filename=f"{job_id}_chunks.jsonl")


@app.get("/v1/jobs/{job_id}/download/ocr.json")
def download_ocr(job_id: str) -> FileResponse:
    path = artifact_path(job_id, "ocr")
    return FileResponse(path, media_type="application/json", filename=f"{job_id}_ocr.json")


@app.get("/v1/jobs/{job_id}/download/chunker.log")
def download_log(job_id: str) -> FileResponse:
    path = artifact_path(job_id, "log")
    return FileResponse(path, media_type="text/plain", filename=f"{job_id}_chunker.log")


@app.get("/v1/jobs/{job_id}/events")
async def stream_events(job_id: str) -> StreamingResponse:
    p = paths_for(job_id)
    # Validate job now, before returning the stream.
    read_status(job_id)

    async def event_stream() -> Iterable[str]:
        offset = 0
        while True:
            if p["events"].exists():
                with p["events"].open("r", encoding="utf-8") as f:
                    f.seek(offset)
                    while True:
                        line = f.readline()
                        if not line:
                            break
                        offset = f.tell()
                        yield f"data: {line.strip()}\n\n"
            status = read_status(job_id)
            if status.get("status") in TERMINAL:
                break
            yield ": keep-alive\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
