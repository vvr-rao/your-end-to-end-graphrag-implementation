"""POST /qa -- one-shot retrieval against the corpus.

Wraps `services.retrieval.retrieve_and_answer`. Same shape as the
CLI's `query --json` output.

Two modes (2026-06-13 redesign):
  - simple_qa     -- tight 1-3 sentence direct answer.
  - deep_research -- structured 7-section output (SPECIFICS /
                     ANALYSIS / ANSWER / CONTRADICTIONS / CLAIMS /
                     DATA COVERAGE MISMATCH / KEY INSIGHTS). DEFAULT.
"""
from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from backend.app.services.retrieval import qa_request_values, retrieve_and_answer
from backend.app.services.ui_settings import QA_REQUEST_KEYS

router = APIRouter(prefix="/qa", tags=["qa"])


_VALID_MODES = ("simple_qa", "deep_research")


class QARequest(BaseModel):
    question: str = Field(..., description="User question.")
    mode: str = Field(
        "deep_research",
        description=(
            "Retrieval mode. 'deep_research' (default) returns a "
            "structured 7-section answer; 'simple_qa' returns a tight "
            "1-3 sentence direct answer."
        ),
    )
    top_k: int | None = Field(
        None, ge=1, le=100,
        description=(
            "Candidates surfaced as evidence. Defaults to 30 for "
            "deep_research, 20 for simple_qa."
        ),
    )
    hops: int = Field(2, ge=0, le=4)
    max_cost_usd: float = Field(1.0, gt=0.0, le=10.0)
    decompose: bool = Field(True, description="Run step-9a query decomposition.")
    max_probes: int = Field(5, ge=1, le=8)
    use_structured_data: bool | None = Field(
        None,
        description=(
            "Let the answer read the loaded data tables (via guarded, "
            "row-capped SQL picked from each table's stored queries). "
            "simple_qa / deep_research only. Null = qa.use_structured_data "
            "in config (off when unset)."
        ),
    )
    keyword_search: bool | None = Field(None, description="Also find passages by their words (BM25). Null = qa.keyword_search.")
    keyword_bridge: bool | None = Field(
        None, description="Add the original passage behind each summary found. Null = qa.keyword_bridge.")
    structured_max_tables: int | None = Field(
        None, ge=1, le=10, description="The most data tables the answer may read. Null = qa.structured_max_tables.")
    structured_max_rows: int | None = Field(
        None, ge=1, le=500, description="The most rows of one table result. Null = qa.structured_max_rows.")


class QAEvidenceItem(BaseModel):
    """One retrieved evidence item.

    Pydantic v2 defaults to `extra='ignore'`, so any key produced by
    `retrieval.py` but NOT declared here is dropped from the response
    silently -- no error, no warning. `node_id`, `entities` and `times`
    were all being discarded that way, which is how a temporal-retrieval
    investigation concluded the pipeline had no date information at all
    when in fact the synthesis prompt had it and only the API response
    lacked it. Declare every field the pipeline emits.
    """

    kind: str
    iri: str
    rank: int
    score: float
    text: str | None = None
    document_iri: str | None = None
    document_title: str | None = None
    artifact_type: str | None = None
    confidence: float | None = None
    # Primary key of the underlying chunk/artifact row, for joining back
    # without parsing the IRI.
    node_id: uuid.UUID | None = None
    # Entities the passage asserts about -- the attribution signal that
    # stops one entity's figures being reported under another's name.
    entities: list[str] = Field(default_factory=list)
    # Rendered period span, e.g. "2011 ... 2024 (8 periods)". Empty when
    # the chunk carries no `time:hasTime` edge.
    times: str = ""
    # kind='sql_result' only (`--use-structured-data`): the data table, the
    # (kind='table_metadata' sets only `table`: the item describes that table)
    # stored query id (None when the model had to write new SQL), the SQL
    # actually run with its bound parameters, and the capped rows.
    table: str | None = None
    query_id: str | None = None
    sql: str | None = None
    params: dict[str, Any] | None = None
    columns: list[str] | None = None
    rows: list[list[str | None]] | None = None
    row_count: int | None = None
    truncated: bool | None = None
    total_rows: int | None = None
    source_file: str | None = None
    sql_source: str | None = None
    listing: bool | None = None


class QAResponse(BaseModel):
    answer: str | None
    mode: str
    resolved_query: str
    evidence: list[QAEvidenceItem]
    retrieval_run_id: str | None
    # False when the database refused the answer; `save_problem` says why. The
    # answer itself is complete.
    saved: bool
    save_problem: str | None = None
    parsed: dict[str, Any]
    cost_usd: float
    wall_seconds: float
    graph_version: int


@router.post(
    "",
    response_model=QAResponse,
    operation_id="qa_ask",
    summary="Ask a one-off question of the knowledge graph",
    description=(
        "Run ontology-aware hybrid retrieval and return a grounded answer with "
        "citations back to source documents. Stateless -- for multi-turn "
        "follow-ups use conversation_start then conversation_turn. Modes: "
        "'deep_research' (structured 7-section answer) or 'simple_qa' (a tight "
        "1-3 sentence answer). Set use_structured_data=true for questions about "
        "figures held in the loaded data tables (counts, totals, rankings, "
        "values by year or by item): the answer then also runs the tables' "
        "stored queries and cites the rows as SqlResult evidence. Leave it "
        "unset for questions the documents answer."
    ),
)
async def qa_ask(req: QARequest) -> QAResponse:
    if req.mode not in _VALID_MODES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"mode must be one of {_VALID_MODES}. The "
                "summarize/insights/knowledge_gaps/exhaustive_search "
                "modes were removed -- use deep_research for structured "
                "answers or simple_qa for direct factoids."
            ),
        )
    with qa_request_values({k: getattr(req, k) for k in QA_REQUEST_KEYS}):
        result = await _answer(req)
    return _response(result)


async def _answer(req: QARequest):
    return await retrieve_and_answer(
        req.question,
        mode=req.mode,
        top_k=req.top_k,
        hops=req.hops,
        max_cost_usd=req.max_cost_usd,
        decompose=req.decompose,
        max_probes=req.max_probes,
        use_structured_data=req.use_structured_data,
    )


def _response(result) -> QAResponse:
    return QAResponse(
        answer=result.answer,
        mode=result.mode,
        resolved_query=result.resolved_query,
        evidence=[QAEvidenceItem(**ev) for ev in result.evidence],
        retrieval_run_id=str(result.retrieval_run_id) if result.retrieval_run_id else None,
        saved=result.saved,
        save_problem=result.save_problem,
        parsed=result.parsed,
        cost_usd=result.cost_usd,
        wall_seconds=result.wall_seconds,
        graph_version=result.graph_version,
    )
