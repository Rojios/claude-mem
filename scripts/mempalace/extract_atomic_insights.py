#!/usr/bin/env python3
"""
MemPalace — Atomic Insights extractor (resumable bulk job).

Reads chunks from the Supabase `chunks` table in (created_at, id) order, asks
Claude to distill atomic insights, embeds each claim with all-MiniLM-L6-v2, and
upserts into `insights`. Progress is checkpointed in `extraction_state` so the
job resumes from where it stopped.

Resume model: `extraction_state.last_chunk_id` is the id of the last chunk that
was *successfully processed*. On start we look up that chunk's `created_at` and
continue from the next chunk.

Usage:
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=sk-ant-...           # required
    # SUPABASE_URL / SUPABASE_KEY default to the MemPalace project (anon key, RLS open)
    python extract_atomic_insights.py                    # resume the bulk job
    python extract_atomic_insights.py --limit 20         # smoke test (20 chunks)
    python extract_atomic_insights.py --dry-run --limit 5
    python extract_atomic_insights.py --reset            # restart from the very first chunk

Env vars:
    ANTHROPIC_API_KEY   (required)
    SUPABASE_URL        (default: https://xtygwbwfheymzffxisvo.supabase.co)
    SUPABASE_KEY        (default: project anon key, baked in below)
    EXTRACT_MODEL       (default: claude-sonnet-4-6)
    EMBED_MODEL         (default: sentence-transformers/all-MiniLM-L6-v2)
    JOB_NAME            (default: atomic_extract_antigravity_bulk)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterable

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SUPABASE_URL = os.environ.get(
    "SUPABASE_URL", "https://xtygwbwfheymzffxisvo.supabase.co"
).rstrip("/")
# Legacy anon key for the MemPalace project. RLS policies grant `anon` full
# access to insights / insights_candidates / extraction_state, so this is
# enough for the job. Override with SUPABASE_KEY if you rotate it.
SUPABASE_KEY = os.environ.get(
    "SUPABASE_KEY",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Inh0eWd3YndmaGV5bXpmZnhpc3ZvIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzgyMzcxNjUsImV4cCI6MjA5MzgxMzE2NX0."
    "wJyPBlHjhT_Llt01164Lyrxj7bW_-oslK3UmV3KI8ZQ",
)

EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", "claude-sonnet-4-6")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
JOB_NAME = os.environ.get("JOB_NAME", "atomic_extract_antigravity_bulk")

VALID_TYPES = {"decision", "fact", "rule", "observation", "preference", "framework", "risk"}

# Categories already in use in `insights` — the model is asked to reuse one of
# these when it fits, but may invent a new lowercase_snake category if needed.
KNOWN_CATEGORIES = [
    "medical", "trading", "ai_architecture", "identity", "career", "travel",
    "system", "finance", "dx_consulting", "retirement", "ai_tooling", "mindset",
    "mental_health", "profile", "real_estate", "engineering", "other",
]

REST = f"{SUPABASE_URL}/rest/v1"
HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}

# ---------------------------------------------------------------------------
# Supabase REST helpers
# ---------------------------------------------------------------------------


def _req(method: str, path: str, *, params=None, json_body=None, headers=None, retries=4):
    url = f"{REST}/{path}"
    h = dict(HEADERS)
    if headers:
        h.update(headers)
    last_exc = None
    for attempt in range(retries):
        try:
            resp = requests.request(method, url, params=params, json=json_body, headers=h, timeout=60)
            if resp.status_code >= 500:
                raise requests.HTTPError(f"{resp.status_code}: {resp.text[:300]}")
            if resp.status_code >= 400:
                raise requests.HTTPError(f"{resp.status_code}: {resp.text[:500]}")
            return resp
        except (requests.RequestException, requests.HTTPError) as exc:  # noqa: PERF203
            last_exc = exc
            wait = 2 ** attempt
            print(f"  [supabase] {method} {path} failed ({exc}); retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"Supabase request failed after {retries} attempts: {last_exc}")


def get_checkpoint() -> dict | None:
    resp = _req("GET", "extraction_state", params={"job_name": f"eq.{JOB_NAME}", "select": "*"})
    rows = resp.json()
    return rows[0] if rows else None


def get_chunk_created_at(chunk_id: str) -> str | None:
    resp = _req("GET", "chunks", params={"id": f"eq.{chunk_id}", "select": "created_at"})
    rows = resp.json()
    return rows[0]["created_at"] if rows else None


def iter_chunks(after_created_at: str | None, after_id: str | None, batch: int) -> Iterable[dict]:
    """Yield chunks in (created_at, id) order, strictly after the given cursor.

    PostgREST has no native compound keyset filter, so we keyset on `created_at`
    (>=) and drop already-seen ties on `id` client-side. If a single timestamp
    has more rows than the page size, the page grows until it makes progress.
    """
    cur_created, cur_id = after_created_at, after_id
    page = batch
    while True:
        params = {
            "select": "id,document_id,chunk_text,created_at",
            "order": "created_at.asc,id.asc",
            "limit": str(page),
        }
        if cur_created is not None:
            params["created_at"] = f"gte.{cur_created}"
        rows = _req("GET", "chunks", params=params).json()
        if not rows:
            return
        progressed = False
        for row in rows:
            if cur_created is not None and (row["created_at"], row["id"]) <= (cur_created, cur_id or ""):
                continue
            progressed = True
            yield row
            cur_created, cur_id = row["created_at"], row["id"]
        exhausted = len(rows) < page
        if not progressed:
            if exhausted:
                return  # genuinely at the end
            page *= 2  # whole page was ties on one timestamp; widen and retry
            continue
        if exhausted:
            return
        page = batch  # made progress; reset page size


def upsert_insights(records: list[dict]) -> None:
    if not records:
        return
    _req(
        "POST",
        "insights",
        params={"on_conflict": "id"},
        json_body=records,
        headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
    )


def save_checkpoint(last_chunk_id: str | None, status: str, stats: dict) -> None:
    body = {
        "job_name": JOB_NAME,
        "last_chunk_id": last_chunk_id,
        "last_run_at": datetime.now(timezone.utc).isoformat(),
        "last_run_status": status,
        "last_run_stats": stats,
    }
    _req(
        "POST",
        "extraction_state",
        params={"on_conflict": "job_name"},
        json_body=[body],
        headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
    )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import

        print(f"[embed] loading {model_name} ...", file=sys.stderr)
        self.model = SentenceTransformer(model_name)
        dim = self.model.get_sentence_embedding_dimension()
        if dim != 384:
            raise SystemExit(
                f"Embedding model has dim {dim}, but `insights.embedding` is vector(384). "
                "Use a 384-dim model (e.g. all-MiniLM-L6-v2) or change the column."
            )

    def encode(self, text: str) -> str:
        vec = self.model.encode(text, normalize_embeddings=True)
        return "[" + ",".join(f"{float(x):.7f}" for x in vec) + "]"


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You distill ATOMIC INSIGHTS from chunks of a personal knowledge base. The chunks are
mostly transcripts of conversations between "Boss" (the user) and AI assistants, in
Thai and/or English, covering his health, trading/finance, AI architecture & tooling,
career/consulting, travel, identity/admin, and personal preferences.

An atomic insight is ONE durable, self-contained statement that is worth remembering
across sessions. Rules:
- Self-contained: no dangling pronouns or references to "this chunk"/"the above".
  Write it so it makes sense alone. Prefer naming "Boss" explicitly.
- Durable: facts, decisions, rules/conventions, stable preferences, frameworks,
  risks, or notable observations. NOT: chit-chat, transient task status, restating
  the question, code that will change, or anything ephemeral.
- One claim per insight. Split compound statements.
- Faithful: only what the chunk supports. Do not infer beyond it. If the chunk has
  nothing durable, return an empty list.
- Deduplicate within the chunk.

For each insight provide:
- claim: one clear sentence (English; keep Thai proper nouns/terms as-is).
- insight_type: one of decision | fact | rule | observation | preference | framework | risk
- category: reuse one of these when it fits, else a new lowercase_snake_case label:
  {categories}
- subcategory: short lowercase label, or null
- confidence: 0.0-1.0 — how strongly the chunk supports this claim
- importance: 0.0-1.0 — how useful this is to remember long-term
- entities: list of named entities (people, products, orgs, systems, files), or []
- tags: a few lowercase keyword tags, or []
- observed_at: ISO 8601 date/datetime if the chunk states when this happened, else null

Return via the `emit_insights` tool. If nothing qualifies, call it with insights: [].
"""

EMIT_TOOL = {
    "name": "emit_insights",
    "description": "Return the atomic insights distilled from the chunk.",
    "input_schema": {
        "type": "object",
        "properties": {
            "insights": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "insight_type": {"type": "string", "enum": sorted(VALID_TYPES)},
                        "category": {"type": "string"},
                        "subcategory": {"type": ["string", "null"]},
                        "confidence": {"type": "number"},
                        "importance": {"type": "number"},
                        "entities": {"type": "array", "items": {"type": "string"}},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "observed_at": {"type": ["string", "null"]},
                    },
                    "required": ["claim", "insight_type", "category", "confidence", "importance"],
                },
            }
        },
        "required": ["insights"],
    },
}


class Extractor:
    def __init__(self, model: str):
        from anthropic import Anthropic  # lazy import

        self.client = Anthropic()  # reads ANTHROPIC_API_KEY (+ ANTHROPIC_BASE_URL) from env
        self.model = model
        self.system = SYSTEM_PROMPT.format(categories=", ".join(KNOWN_CATEGORIES))

    def extract(self, chunk_text: str, retries: int = 5) -> list[dict]:
        for attempt in range(retries):
            try:
                msg = self.client.messages.create(
                    model=self.model,
                    max_tokens=4096,
                    system=self.system,
                    tools=[EMIT_TOOL],
                    tool_choice={"type": "tool", "name": "emit_insights"},
                    messages=[{"role": "user", "content": f"<chunk>\n{chunk_text}\n</chunk>"}],
                )
                for block in msg.content:
                    if block.type == "tool_use" and block.name == "emit_insights":
                        return list(block.input.get("insights", []))
                return []
            except Exception as exc:  # noqa: BLE001
                name = type(exc).__name__
                transient = any(s in name for s in ("RateLimit", "Overloaded", "APIConnection", "InternalServer", "APITimeout"))
                if attempt == retries - 1 or not transient:
                    raise
                wait = min(60, 2 ** attempt * 5)
                print(f"  [llm] {name}; retry in {wait}s", file=sys.stderr)
                time.sleep(wait)
        return []


# ---------------------------------------------------------------------------
# Record building
# ---------------------------------------------------------------------------


def _clamp01(x: Any, default: float = 0.5) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    return max(0.0, min(1.0, v))


def _str_list(x: Any) -> list[str]:
    if not isinstance(x, list):
        return []
    return [str(v).strip() for v in x if str(v).strip()]


def _norm_ts(x: Any) -> str | None:
    if not x or not isinstance(x, str):
        return None
    s = x.strip()
    if not s:
        return None
    # Accept bare dates; let Postgres coerce. Reject obvious garbage.
    return s if len(s) >= 4 else None


def make_id(claim: str, chunk_id: str) -> str:
    return hashlib.sha256(f"{chunk_id}|{claim.strip().lower()}".encode("utf-8")).hexdigest()[:32]


def build_record(ins: dict, chunk: dict, embedder: Embedder | None) -> dict | None:
    claim = str(ins.get("claim", "")).strip()
    if not claim:
        return None
    itype = str(ins.get("insight_type", "")).strip().lower()
    if itype not in VALID_TYPES:
        itype = "observation"
    category = (str(ins.get("category", "")).strip().lower() or "other")
    rec = {
        "id": make_id(claim, chunk["id"]),
        "claim": claim,
        "insight_type": itype,
        "category": category,
        "subcategory": (str(ins["subcategory"]).strip().lower() or None) if ins.get("subcategory") else None,
        "source_doc_ids": [chunk["document_id"]] if chunk.get("document_id") else [],
        "source_chunk_ids": [chunk["id"]],
        "confidence": _clamp01(ins.get("confidence")),
        "importance": _clamp01(ins.get("importance")),
        "is_active": True,
        "observed_at": _norm_ts(ins.get("observed_at")),
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "tags": _str_list(ins.get("tags")),
        "entities": _str_list(ins.get("entities")),
        "created_by": "atomic_extract",
    }
    if embedder is not None:
        rec["embedding"] = embedder.encode(claim)
    return rec


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="MemPalace atomic insights bulk extractor")
    ap.add_argument("--limit", type=int, default=None, help="max chunks to process this run")
    ap.add_argument("--batch", type=int, default=200, help="chunk fetch page size")
    ap.add_argument("--checkpoint-every", type=int, default=25, help="write extraction_state every N chunks")
    ap.add_argument("--reset", action="store_true", help="ignore stored cursor; start from the first chunk")
    ap.add_argument("--dry-run", action="store_true", help="do everything except writing insights/checkpoint")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 2

    cp = get_checkpoint()
    if args.reset or cp is None:
        after_created, after_id = None, None
        print(f"[start] job={JOB_NAME} from the beginning" + (" (reset)" if args.reset else ""))
    else:
        after_id = cp.get("last_chunk_id")
        after_created = get_chunk_created_at(after_id) if after_id else None
        if after_id and after_created is None:
            print(f"WARNING: checkpoint chunk {after_id} not found; starting from beginning", file=sys.stderr)
            after_id = None
        print(f"[start] job={JOB_NAME} resuming after chunk={after_id} (created_at={after_created})")

    # `insights.embedding` is NOT NULL, so a real run must embed; --dry-run skips it.
    embedder = None if args.dry_run else Embedder(EMBED_MODEL)
    extractor = Extractor(EXTRACT_MODEL)

    stats = {"processed": 0, "extracted": 0, "errors": 0, "duration_sec": 0, "last_error": None}
    started = time.time()
    last_done_id: str | None = after_id
    status = "partial"

    stop = {"flag": False}

    def _handle_signal(signum, _frame):  # noqa: ANN001
        print(f"\n[signal {signum}] finishing current chunk then stopping ...", file=sys.stderr)
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        for chunk in iter_chunks(after_created, after_id, args.batch):
            if stop["flag"]:
                break
            if args.limit is not None and stats["processed"] >= args.limit:
                break

            cid = chunk["id"]
            try:
                text = (chunk.get("chunk_text") or "").strip()
                if text:
                    insights = extractor.extract(text)
                    records = []
                    for ins in insights:
                        rec = build_record(ins, chunk, embedder)
                        if rec:
                            records.append(rec)
                    # De-dupe identical ids within this chunk's batch.
                    seen, deduped = set(), []
                    for r in records:
                        if r["id"] in seen:
                            continue
                        seen.add(r["id"])
                        deduped.append(r)
                    if deduped and not args.dry_run:
                        upsert_insights(deduped)
                    stats["extracted"] += len(deduped)
                    if deduped or args.dry_run:
                        print(f"  {cid}: +{len(deduped)} insight(s)")
                stats["processed"] += 1
                last_done_id = cid
            except Exception as exc:  # noqa: BLE001
                stats["errors"] += 1
                stats["last_error"] = f"{cid}: {type(exc).__name__}: {exc}"[:500]
                print(f"  ERROR {cid}: {type(exc).__name__}: {exc}", file=sys.stderr)
                # Do NOT advance last_done_id past a failed chunk so it gets retried
                # next run only if it was the very next one; here we still move on but
                # the checkpoint stays at the last *successful* chunk.

            if stats["processed"] and stats["processed"] % args.checkpoint_every == 0:
                stats["duration_sec"] = int(time.time() - started)
                if not args.dry_run:
                    save_checkpoint(last_done_id, "partial", stats)
                print(f"[checkpoint] processed={stats['processed']} extracted={stats['extracted']} errors={stats['errors']} last={last_done_id}")

        else:
            status = "done"  # for-loop exhausted without break
        if stop["flag"]:
            status = "interrupted"
        elif args.limit is not None and stats["processed"] >= args.limit:
            status = "partial"
    except Exception as exc:  # noqa: BLE001
        status = "error"
        stats["last_error"] = f"FATAL: {type(exc).__name__}: {exc}"[:500]
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        stats["duration_sec"] = int(time.time() - started)
        if not args.dry_run:
            save_checkpoint(last_done_id, status, stats)
        print(
            f"[done] status={status} processed={stats['processed']} extracted={stats['extracted']} "
            f"errors={stats['errors']} duration={stats['duration_sec']}s last_chunk={last_done_id}"
        )
        if stats["last_error"]:
            print(f"[last_error] {stats['last_error']}")

    return 0 if status in {"done", "partial", "interrupted"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
