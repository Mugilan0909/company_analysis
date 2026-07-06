"""
REST API for the company intelligence pipeline (company_analysis.py).

Run locally:
    uvicorn api:app --reload --port 8000

Example:
    POST /analyze
    {"company": "Allica Bank"}
"""

from __future__ import annotations

import logging
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import company_analysis as pipeline

logger = logging.getLogger("company_analysis.api")

API_KEY = os.getenv("API_KEY")


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server misconfigured: API_KEY not set")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")

app = FastAPI(
    title="Company Intelligence API",
    description="Resolves a UK company name or Companies House number to a single legal entity "
                "and produces a citation-backed business/competition/quality report.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    company: str = Field(..., min_length=1, description="UK company name or Companies House registration number")
    max_news_urls: int = pipeline.DEFAULT_MAX_NEWS_URLS
    max_web_urls: int = pipeline.DEFAULT_MAX_WEB_URLS
    max_review_urls: int = pipeline.DEFAULT_MAX_REVIEW_URLS
    max_sources: int = pipeline.DEFAULT_MAX_SOURCES
    max_content_chars: int = pipeline.DEFAULT_MAX_CONTENT_CHARS


class AnalyzeResponse(BaseModel):
    company_name: str
    company_number: str | None
    ambiguous_match: bool
    ambiguity_note: str | None
    report: dict
    report_markdown: str
    evidence_index: list[dict]
    competition_stats: list[dict]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse, dependencies=[Depends(require_api_key)])
async def analyze(request: AnalyzeRequest):
    try:
        result = await run_in_threadpool(
            pipeline.run_company_analysis,
            request.company,
            max_news_urls=request.max_news_urls,
            max_web_urls=request.max_web_urls,
            max_review_urls=request.max_review_urls,
            max_sources=request.max_sources,
            max_content_chars=request.max_content_chars,
        )
    except Exception:
        logger.exception("Pipeline failed for company=%r", request.company)
        raise HTTPException(status_code=502, detail="Upstream data source or LLM call failed. See server logs.")

    if result.get("search_company_name") == "No similar companies found":
        raise HTTPException(
            status_code=404,
            detail=f"Could not confidently resolve '{request.company}' to a Companies House entity.",
        )

    return AnalyzeResponse(
        company_name=result.get("search_company_name", ""),
        company_number=result.get("resolved_company_number") or None,
        ambiguous_match=bool(result.get("ambiguous_match")),
        ambiguity_note=result.get("ambiguity_note"),
        report=result.get("report") or {},
        report_markdown=result.get("report_markdown", ""),
        evidence_index=result.get("evidence_index") or [],
        competition_stats=result.get("competition_stats") or [],
    )
