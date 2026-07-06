"""
Company intelligence pipeline.

Resolves a UK company name or Companies House number to a single legal entity,
pulls registrar-grade profile/financial/competition data (Companies House) plus
web/news/review evidence (Serper + Jina/BeautifulSoup extraction), extracts
structured evidence claims with an LLM (Groq), and synthesizes a citation-backed
markdown report covering business model, competition, and quality.

Usage:
    python company_analysis.py "Allica Bank"
    python company_analysis.py 08825539 --max-sources 6 --output report.md
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from difflib import SequenceMatcher
from typing import Literal, TypedDict

import pandas as pd
import requests
from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

load_dotenv()

GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
CH_API_BASE = "https://api.company-information.service.gov.uk"
CH_PUBLIC_PROFILE_URL = "https://find-and-update.company-information.service.gov.uk/company/{number}"

DEFAULT_MAX_NEWS_URLS = 2
DEFAULT_MAX_WEB_URLS = 2
DEFAULT_MAX_REVIEW_URLS = 2
DEFAULT_MAX_CONTENT_CHARS = 1600
DEFAULT_MAX_SOURCES = 2
DEFAULT_ACCOUNTS_FILINGS = 5

DEFAULT_COMPETITOR_SIC_LIMIT = 3   # how many of the company's registered SIC codes to run competition analysis for
RECENT_ENTRANT_WINDOW_MONTHS = 24  # incorporation-rate window used as a new-entrant proxy

# Thresholds are a deliberately simple, documented heuristic over company *counts* sharing a
# SIC code - not a true market-share model. Treat "competition_level" as a starting signal to
# be read alongside the qualitative competition evidence pulled from news/web sources, not a
# standalone verdict.
COMPETITION_LEVEL_THRESHOLDS = {"high": 5000, "medium": 500}

# Domains treated as customer/trade-press review sources regardless of what the LLM infers -
# this is an objective fact about where the content came from, so we override rather than ask.
KNOWN_REVIEW_DOMAINS = {
    "trustpilot.com", "glassdoor.co.uk", "glassdoor.com", "feefo.com", "reviews.io",
    "g2.com", "capterra.com", "which.co.uk", "trustedreviews.com", "indeed.com",
}

# UK SIC 2007 divisions (2-digit code -> description). Companies House returns 5-digit SIC
# codes with no description attached; we roll up to division level for a stable, readable
# sector label without needing to embed all ~730 five-digit codes.
SIC_DIVISIONS = {
    "01": "Crop and animal production, hunting and related service activities",
    "02": "Forestry and logging",
    "03": "Fishing and aquaculture",
    "05": "Mining of coal and lignite",
    "06": "Extraction of crude petroleum and natural gas",
    "07": "Mining of metal ores",
    "08": "Other mining and quarrying",
    "09": "Mining support service activities",
    "10": "Manufacture of food products",
    "11": "Manufacture of beverages",
    "12": "Manufacture of tobacco products",
    "13": "Manufacture of textiles",
    "14": "Manufacture of wearing apparel",
    "15": "Manufacture of leather and related products",
    "16": "Manufacture of wood and of products of wood and cork",
    "17": "Manufacture of paper and paper products",
    "18": "Printing and reproduction of recorded media",
    "19": "Manufacture of coke and refined petroleum products",
    "20": "Manufacture of chemicals and chemical products",
    "21": "Manufacture of basic pharmaceutical products and preparations",
    "22": "Manufacture of rubber and plastic products",
    "23": "Manufacture of other non-metallic mineral products",
    "24": "Manufacture of basic metals",
    "25": "Manufacture of fabricated metal products, except machinery and equipment",
    "26": "Manufacture of computer, electronic and optical products",
    "27": "Manufacture of electrical equipment",
    "28": "Manufacture of machinery and equipment n.e.c.",
    "29": "Manufacture of motor vehicles, trailers and semi-trailers",
    "30": "Manufacture of other transport equipment",
    "31": "Manufacture of furniture",
    "32": "Other manufacturing",
    "33": "Repair and installation of machinery and equipment",
    "35": "Electricity, gas, steam and air conditioning supply",
    "36": "Water collection, treatment and supply",
    "37": "Sewerage",
    "38": "Waste collection, treatment and disposal activities; materials recovery",
    "39": "Remediation activities and other waste management services",
    "41": "Construction of buildings",
    "42": "Civil engineering",
    "43": "Specialised construction activities",
    "45": "Wholesale and retail trade and repair of motor vehicles and motorcycles",
    "46": "Wholesale trade, except of motor vehicles and motorcycles",
    "47": "Retail trade, except of motor vehicles and motorcycles",
    "49": "Land transport and transport via pipelines",
    "50": "Water transport",
    "51": "Air transport",
    "52": "Warehousing and support activities for transportation",
    "53": "Postal and courier activities",
    "55": "Accommodation",
    "56": "Food and beverage service activities",
    "58": "Publishing activities",
    "59": "Motion picture, video, TV programme production, sound recording and music publishing",
    "60": "Programming and broadcasting activities",
    "61": "Telecommunications",
    "62": "Computer programming, consultancy and related activities",
    "63": "Information service activities",
    "64": "Financial service activities, except insurance and pension funding",
    "65": "Insurance, reinsurance and pension funding, except compulsory social security",
    "66": "Activities auxiliary to financial services and insurance activities",
    "68": "Real estate activities",
    "69": "Legal and accounting activities",
    "70": "Activities of head offices; management consultancy activities",
    "71": "Architectural and engineering activities; technical testing and analysis",
    "72": "Scientific research and development",
    "73": "Advertising and market research",
    "74": "Other professional, scientific and technical activities",
    "75": "Veterinary activities",
    "77": "Rental and leasing activities",
    "78": "Employment activities",
    "79": "Travel agency, tour operator and other reservation service activities",
    "80": "Security and investigation activities",
    "81": "Services to buildings and landscape activities",
    "82": "Office administrative, office support and other business support activities",
    "84": "Public administration and defence; compulsory social security",
    "85": "Education",
    "86": "Human health activities",
    "87": "Residential care activities",
    "88": "Social work activities without accommodation",
    "90": "Creative, arts and entertainment activities",
    "91": "Libraries, archives, museums and other cultural activities",
    "92": "Gambling and betting activities",
    "93": "Sports activities and amusement and recreation activities",
    "94": "Activities of membership organisations",
    "95": "Repair of computers and personal and household goods",
    "96": "Other personal service activities",
    "97": "Activities of households as employers of domestic personnel",
    "98": "Undifferentiated goods- and services-producing activities of private households",
    "99": "Activities of extraterritorial organisations and bodies",
}


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

# Scraped web/news content can contain unicode punctuation (curly quotes, non-breaking
# hyphens, etc.) that crashes debug prints on consoles using a non-UTF-8 codepage
# (e.g. Windows cp1252). Force UTF-8 stdout so logging never crashes the pipeline.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ENABLE_FILE_LOGGING = False  # set True to persist run logs to LOG_FILE

LOG_FILE = os.path.join(os.getcwd(), "company_analysis.log")
if ENABLE_FILE_LOGGING:
    logging.basicConfig(
        filename=LOG_FILE,
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
else:
    logging.basicConfig(level=logging.CRITICAL + 1, force=True)
logger = logging.getLogger("company_analysis")

client = Groq(api_key=os.getenv("GROQ_API"))


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

class EvidenceRecord(BaseModel):
    claim: str                    # atomic, single-fact statement
    category: Literal["business_model", "competition", "quality", "financial", "other"]
    source_url: str
    source_type: Literal["companies_house", "news", "web_search", "company_website", "review"]
    source_title: str | None
    published_date: date | None   # None if unknown - don't guess
    extracted_at: date
    confidence: Literal["high", "medium", "low"]
    supporting_snippet: str


class CompanyAnalysisState(TypedDict, total=False):
    company_name: str
    company_details: dict
    public_data: str
    public_news: str
    public_reviews: str
    urls: list[str]
    extracted_sources: list[dict]
    evidence: list[EvidenceRecord]
    max_news_urls: int
    max_web_urls: int
    max_review_urls: int
    max_sources: int
    max_content_chars: int
    search_company_name: str
    resolved_company_number: str
    similarity_table: pd.DataFrame
    best_similarity_score: float
    similarity_message: str | None
    ambiguous_match: bool
    ambiguity_note: str | None
    # Fields populated by the Companies House SIC/financial/competition + synthesis stages
    company_profile: dict
    sic_codes: list[str]
    sic_divisions: list[dict]
    filing_history: dict
    financial_evidence: list[EvidenceRecord]
    competition_stats: list[dict]
    all_evidence: list[EvidenceRecord]
    report: dict
    evidence_index: list[dict]
    report_markdown: str


# --------------------------------------------------------------------------
# External data sources: Companies House search, Serper, page extraction
# --------------------------------------------------------------------------

def get_company_info(company_number: str):
    """Search Companies House for candidate entities matching a name or number."""
    url = f"https://api.companieshouse.gov.uk/search/companies?q={company_number}"
    company_key = os.getenv("COMPANIES_HOUSE_KEY")
    headers = {"Authorization": f"{company_key}"}
    response = requests.get(url, headers=headers)
    return response.json() if response.status_code == 200 else None


def _serper_request(path: str, query: str) -> str:
    key = os.getenv("SERPER_KEY")
    conn = http.client.HTTPSConnection("google.serper.dev")
    payload = json.dumps({"q": query})
    headers = {"X-API-KEY": key, "Content-Type": "application/json"}
    conn.request("POST", path, payload, headers)
    res = conn.getresponse()
    data = res.read()
    return data.decode("utf-8")


def get_public_data(name: str) -> str:
    return _serper_request("/search", name)


def get_public_news(name: str) -> str:
    return _serper_request("/news", name)


def get_public_reviews(name: str) -> str:
    """Targeted search for customer/trade-press review sources (Trustpilot, Glassdoor, G2,
    trade press, etc.), used as the primary grounding for the "quality" section of the
    final report."""
    query = f'{name} reviews (trustpilot OR glassdoor OR feefo OR g2 OR capterra OR "trade press")'
    return _serper_request("/search", query)


def extract_url(url: str) -> str:
    """Fetch a URL's readable text content, preferring the Jina reader API and falling
    back to a raw request + HTML strip."""
    url = str(url or "").strip()
    if not url:
        return ""

    headers = {"User-Agent": "Mozilla/5.0"}
    jina_key = os.getenv("JINA_KEY")

    if jina_key:
        try:
            response = requests.get(
                f"https://r.jina.ai/{url}",
                headers={"Authorization": f"Bearer {jina_key}", **headers},
                timeout=20,
            )
            if response.ok and response.text and response.text.strip():
                return response.text.strip()
        except Exception:
            pass

    try:
        response = requests.get(url, headers=headers, timeout=20)
        if response.ok:
            html = response.text or ""
            if BeautifulSoup is not None and "<html" in html.lower():
                soup = BeautifulSoup(html, "html.parser")
                text = " ".join(soup.stripped_strings)
            else:
                text = re.sub(r"<[^>]+>", " ", html, flags=re.S)
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                return text[:12000]
    except Exception:
        pass

    return ""


# --------------------------------------------------------------------------
# Companies House: official profile, filing history, SIC-based competitor search
# --------------------------------------------------------------------------

def _companies_house_get(path: str, params: dict | None = None):
    company_key = os.getenv("COMPANIES_HOUSE_KEY")
    try:
        response = requests.get(f"{CH_API_BASE}{path}", params=params, auth=(company_key, ""), timeout=20)
    except requests.RequestException:
        return None
    return response.json() if response.status_code == 200 else None


def get_company_profile(company_number: str):
    """Official company profile: legal status, incorporation date, SIC codes, accounts overview, registered office."""
    if not company_number:
        return None
    return _companies_house_get(f"/company/{company_number}")


def get_filing_history(company_number: str, category: str | None = None, items_per_page: int = 10):
    """Recent filings (e.g. accounts, confirmation statements) - used as financial-performance evidence."""
    if not company_number:
        return None
    params = {"items_per_page": items_per_page}
    if category:
        params["category"] = category
    return _companies_house_get(f"/company/{company_number}/filing-history", params=params)


def search_companies_by_sic(sic_code, company_status="active", size=1, location=None, incorporated_from=None):
    """Companies House Advanced Search filtered by SIC code - used to size up the competitive set.
    size=1 is enough when we only need the `hits` total count rather than the sampled items."""
    params = {"sic_codes": sic_code, "company_status": company_status, "size": size}
    if location:
        params["location"] = location
    if incorporated_from:
        params["incorporated_from"] = incorporated_from
    return _companies_house_get("/advanced-search/companies", params=params)


def describe_sic_codes(sic_codes):
    """Turn raw 5-digit Companies House SIC codes into {code, division, division_description}."""
    described = []
    for code in sic_codes or []:
        code = str(code).strip()
        division_key = code[:2]
        described.append({
            "code": code,
            "division": division_key,
            "division_description": SIC_DIVISIONS.get(division_key, "Unknown division"),
        })
    return described


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

EXTRACTION_PROMPT = """
You are extracting factual claims from a single news/web source about {company_name}.

Source title: {title}
Source URL: {url}
Published: {published_date}
Content excerpt:
{content}

Extract ANY factual claims that are:
- Explicitly stated or clearly implied in the text
- Related to the company's business, services, operations, or market position
- Atomic (one fact per claim)

Look for information about:
- Business services or products offered
- Market positioning or target customers
- Company activities or announcements
- Financial or operational facts
- Company history or background
- Customer or trade-press sentiment (praise, complaints, ratings, awards)

Return ONLY valid JSON, as a JSON array of objects. Each object must include exactly these keys:
- claim
- category
- source_url
- source_type
- source_title
- published_date
- extracted_at
- confidence
- supporting_snippet

Use category values from: business_model, competition, quality, financial, other
Use source_type values from: companies_house, news, web_search, company_website, review
Use confidence values from: high, medium, low

If absolutely no relevant claims can be found, return [].
Do not include markdown, prose, or explanations.
"""

SYNTHESIS_PROMPT = """
You are an underwriting analyst producing an explainable, citation-backed company intelligence briefing.
Rely ONLY on the evidence provided below. Do not invent facts. Every substantive sentence in
business_model_summary, competition.narrative, and quality.narrative must end with one or more
citation markers referencing evidence numbers, e.g. "...serves SME retailers [2][5]."

Company: {company_name}
Companies House number: {company_number}
Company status: {company_status}
Incorporated: {incorporation_date}
Registered SIC codes (rolled up to division): {sic_divisions}

Quantitative competition data from Companies House Advanced Search (per registered SIC code):
{competition_stats_json}

Evidence records (numbered - cite by number):
{evidence_text}

Produce ONLY a JSON object (no markdown, no prose outside the JSON) with this exact shape:
{{
  "business_model_summary": "string, 2-5 sentences, cite evidence like [1][3]",
  "competition": {{
    "narrative": "string, cite evidence and the quantitative CH stats",
    "level": "high|medium|low|unknown",
    "geographic_basis": "national|regional|not applicable|unknown",
    "key_drivers": ["short phrase", "..."],
    "citations": [1, 3]
  }},
  "quality": {{
    "narrative": "string synthesising customer/trade press sentiment, cite evidence",
    "signal": "strong|mixed|weak|insufficient_evidence",
    "themes": [{{"theme": "string", "sentiment": "positive|negative|neutral", "citations": [2]}}],
    "citations": [2, 4]
  }},
  "overall_confidence": "high|medium|low",
  "uncertainty_notes": ["explicit statement of any evidence gaps, contradictions, or stale data"]
}}

Rules:
- Keep business_model_summary, competition.narrative, and quality.narrative concise (2-5 sentences
  each) so the whole JSON response stays well within your output budget - a truncated response
  cannot be parsed at all, which is worse than a short one.
- If there is no evidence for a section (e.g. no customer reviews found), set signal/level to
  "insufficient_evidence"/"unknown", leave the narrative honest about the gap, and add a note to
  uncertainty_notes. Never fabricate a rating or fact not present in the evidence.
- citations arrays must only contain integers that appear in the numbered evidence list above.
"""


# --------------------------------------------------------------------------
# Entity resolution
# --------------------------------------------------------------------------

def _is_review_domain(url: str) -> bool:
    url_lower = str(url or "").lower()
    return any(domain in url_lower for domain in KNOWN_REVIEW_DOMAINS)


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _coerce_candidates(details):
    if isinstance(details, list):
        return details
    if isinstance(details, dict):
        if isinstance(details.get("items"), list):
            return details["items"]
        if isinstance(details.get("results"), list):
            return details["results"]
        return [details]
    return []


def _extract_company_name(item: dict):
    for key in ("title", "company_name", "name", "organisation_name"):
        value = item.get(key)
        if value:
            return str(value)
    return ""


def _extract_company_number(item: dict):
    for key in ("company_number", "companyNumber", "companyNo", "number"):
        value = item.get(key)
        if value is not None:
            return str(value)
    return ""


def _similarity_score(input_text: str, company_name: str, company_number: str) -> float:
    query = str(input_text or "").strip()
    if re.fullmatch(r"\d+", query):
        if company_number and query == company_number:
            return 1.0
        return 0.0

    if not company_name:
        return 0.0

    normalized_query = _normalize_text(query)
    normalized_name = _normalize_text(company_name)
    if not normalized_query or not normalized_name:
        return 0.0

    return SequenceMatcher(None, normalized_query, normalized_name).ratio()


def fetch_company_info(state: CompanyAnalysisState):
    details = get_company_info(state["company_name"])
    return {"company_details": details}


def infer_search_company_name(state: CompanyAnalysisState):
    company_name = state.get("company_name") or ""
    empty_table = pd.DataFrame(columns=["company_name", "company_number", "similarity"])

    if not company_name:
        return {
            "search_company_name": "",
            "resolved_company_number": "",
            "similarity_table": empty_table,
            "best_similarity_score": 0.0,
            "similarity_message": "No similar companies found",
            "ambiguous_match": False,
            "ambiguity_note": None,
        }

    details = state.get("company_details") or {}
    if not details:
        return {
            "search_company_name": company_name,
            "resolved_company_number": "",
            "similarity_table": empty_table,
            "best_similarity_score": 0.0,
            "similarity_message": "No similar companies found",
            "ambiguous_match": False,
            "ambiguity_note": None,
        }

    candidates = _coerce_candidates(details)
    rows = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        company_name_candidate = _extract_company_name(item)
        company_number = _extract_company_number(item)
        similarity = _similarity_score(company_name, company_name_candidate, company_number)
        rows.append({
            "company_name": company_name_candidate or "Unknown",
            "company_number": company_number or "",
            "similarity": round(similarity * 100, 1),
        })

    if not rows:
        return {
            "search_company_name": company_name,
            "resolved_company_number": "",
            "similarity_table": empty_table,
            "best_similarity_score": 0.0,
            "similarity_message": "No similar companies found",
            "ambiguous_match": False,
            "ambiguity_note": None,
        }

    rows_sorted = sorted(rows, key=lambda row: row["similarity"], reverse=True)
    best_row = rows_sorted[0]
    best_score = best_row["similarity"] / 100.0
    similarity_table = pd.DataFrame(rows_sorted)

    if best_score < 0.5:
        return {
            "search_company_name": "No similar companies found",
            "resolved_company_number": "",
            "similarity_table": similarity_table,
            "best_similarity_score": best_score,
            "similarity_message": "No similar companies found",
            "ambiguous_match": False,
            "ambiguity_note": None,
        }

    # Uncertainty handling: if the top two candidates are near-tied, the match to a single
    # legal entity is not clean - flag it so the final report can carry the caveat rather
    # than silently presenting one guess as ground truth.
    ambiguous_match = False
    ambiguity_note = None
    if len(rows_sorted) > 1:
        second_row = rows_sorted[1]
        second_score = second_row["similarity"] / 100.0
        if (best_score - second_score) < 0.05:
            ambiguous_match = True
            ambiguity_note = (
                f"Entity resolution was ambiguous: '{best_row['company_name']}' ({best_row['company_number']}) "
                f"scored {best_row['similarity']}% similarity vs. '{second_row['company_name']}' "
                f"({second_row['company_number']}) at {second_row['similarity']}%. Proceeded with the top match - "
                f"verify the company number independently before relying on this report."
            )

    return {
        "search_company_name": best_row["company_name"],
        "resolved_company_number": best_row["company_number"],
        "similarity_table": similarity_table,
        "best_similarity_score": best_score,
        "similarity_message": None,
        "ambiguous_match": ambiguous_match,
        "ambiguity_note": ambiguity_note,
    }


def _log_similarity_result(state: CompanyAnalysisState, inference_result: dict):
    table = inference_result.get("similarity_table")
    if table is not None:
        logger.info("Similarity ranking table:\n%s", table.to_string(index=False))
    logger.info("Selected company: %s", inference_result.get("search_company_name"))
    logger.info("Resolved company number: %s", inference_result.get("resolved_company_number"))
    logger.info("Best similarity score: %s", inference_result.get("best_similarity_score"))
    if inference_result.get("similarity_message"):
        logger.info("Message: %s", inference_result.get("similarity_message"))
    if inference_result.get("ambiguous_match"):
        logger.warning("Ambiguity warning: %s", inference_result.get("ambiguity_note"))


def should_continue_after_inference(state: CompanyAnalysisState):
    return "fetch_public_sources" if state.get("search_company_name") != "No similar companies found" else END


# --------------------------------------------------------------------------
# Web/news/review evidence extraction
# --------------------------------------------------------------------------

def fetch_public_sources(state: CompanyAnalysisState):
    company_name = state.get("search_company_name") or state.get("company_name") or ""
    if company_name == "No similar companies found":
        company_name = state.get("company_name") or ""
    public_data = get_public_data(company_name)
    public_news = get_public_news(company_name)
    public_reviews = get_public_reviews(company_name)
    return {"public_data": public_data, "public_news": public_news, "public_reviews": public_reviews}


def extract_target_urls(state: CompanyAnalysisState):
    max_news_urls = state.get("max_news_urls", DEFAULT_MAX_NEWS_URLS)
    max_web_urls = state.get("max_web_urls", DEFAULT_MAX_WEB_URLS)
    max_review_urls = state.get("max_review_urls", DEFAULT_MAX_REVIEW_URLS)

    web_urls: list[str] = []
    news_urls: list[str] = []
    review_urls: list[str] = []

    for payload, target_list, limit in [
        (state.get("public_data", "{}"), web_urls, max_web_urls),
        (state.get("public_news", "{}"), news_urls, max_news_urls),
        (state.get("public_reviews", "{}"), review_urls, max_review_urls),
    ]:
        try:
            parsed = json.loads(payload) if isinstance(payload, str) else payload
        except (TypeError, json.JSONDecodeError):
            parsed = {}

        for item in parsed.get("organic", []) or []:
            link = item.get("link")
            if link and len(target_list) < limit:
                target_list.append(link)

        for item in parsed.get("news", []) or []:
            link = item.get("link")
            if link and len(target_list) < limit:
                target_list.append(link)

    # Return candidate URLs without slicing so we can skip empty/Jina-missed links
    return {"urls": list(dict.fromkeys(web_urls + news_urls + review_urls))}


def read_sources_in_parallel(state: CompanyAnalysisState):
    urls = state.get("urls", [])
    if not urls:
        return {"extracted_sources": []}

    def _read(url: str):
        content = extract_url(url)
        return {"url": url, "content": content, "title": url}

    with ThreadPoolExecutor(max_workers=min(4, len(urls))) as executor:
        results = list(executor.map(_read, urls))

    # keep only sources that returned non-empty content (e.g., Jina or fetch succeeded)
    max_sources = state.get("max_sources", DEFAULT_MAX_SOURCES)
    filtered = [r for r in results if r.get("content")]
    return {"extracted_sources": filtered[:max_sources]}


def truncate_text(text: str, max_chars: int) -> str:
    if not text:
        return ""

    # Filter out common boilerplate content (cookies, consent, etc.)
    lines = text.split("\n")
    filtered_lines = []
    skip_keywords = {
        "cookie", "consent", "privacy policy", "your browser supports", "advertisement",
        "preferred language", "maximum storage", "http cookie",
    }

    for line in lines:
        line_lower = line.lower().strip()
        if not any(keyword in line_lower for keyword in skip_keywords):
            if line.strip():
                filtered_lines.append(line.strip())

    filtered_text = " ".join(filtered_lines)

    if len(filtered_text) <= max_chars:
        return filtered_text
    return filtered_text[: max_chars - 80].rsplit(" ", 1)[0] + "..."


def parse_json_array(text: str):
    if not text:
        return []

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, re.S)
        if match:
            json_text = match.group(0)
            try:
                payload = json.loads(json_text)
            except json.JSONDecodeError:
                # Last resort: trim a truncated trailing object and re-close the array.
                json_text = re.sub(r",\s*\{[^}]*$", "]", json_text)
                if not json_text.endswith("]"):
                    json_text += "]"
                try:
                    payload = json.loads(json_text)
                except json.JSONDecodeError:
                    return []
        else:
            return []

    if isinstance(payload, dict):
        for key in ("claims", "evidence", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    if isinstance(payload, list):
        return payload
    return []


def _normalize_evidence_item(item: dict, source: dict):
    if not isinstance(item, dict):
        return None

    normalized = dict(item)
    # Use "or" rather than setdefault: the LLM often returns these keys present but set to
    # null (e.g. {"extracted_at": null}), which setdefault would NOT fill in, silently
    # failing EvidenceRecord validation (extracted_at/source_url are required, non-optional
    # fields) and dropping otherwise-good evidence - including quality/review claims.
    normalized["source_url"] = normalized.get("source_url") or source.get("url", "")
    normalized["source_title"] = normalized.get("source_title") or source.get("title", source.get("url", ""))
    normalized["extracted_at"] = normalized.get("extracted_at") or date.today().isoformat()

    if normalized.get("claim") is None:
        return None

    if isinstance(normalized.get("published_date"), str):
        try:
            normalized["published_date"] = date.fromisoformat(normalized["published_date"])
        except ValueError:
            normalized["published_date"] = None

    if isinstance(normalized.get("extracted_at"), str):
        try:
            normalized["extracted_at"] = date.fromisoformat(normalized["extracted_at"])
        except ValueError:
            normalized["extracted_at"] = date.today()

    if isinstance(normalized.get("confidence"), str):
        normalized["confidence"] = normalized["confidence"].lower()
        if normalized["confidence"] not in {"high", "medium", "low"}:
            normalized["confidence"] = "medium"

    if isinstance(normalized.get("category"), str):
        normalized["category"] = normalized["category"].strip().lower().replace("-", "_").replace(" ", "_")
        category_aliases = {
            "business_model": "business_model",
            "business": "business_model",
            "businessmodel": "business_model",
            "competition": "competition",
            "competitive": "competition",
            "quality": "quality",
            "reputation": "quality",
            "financial": "financial",
            "finance": "financial",
            "other": "other",
        }
        normalized["category"] = category_aliases.get(normalized["category"], "other")

    if isinstance(normalized.get("source_type"), str):
        normalized["source_type"] = normalized["source_type"].strip().lower().replace("-", "_").replace(" ", "_")
        source_type_aliases = {
            "companies_house": "companies_house",
            "company_house": "companies_house",
            "news": "news",
            "news_article": "news",
            "web_search": "web_search",
            "websearch": "web_search",
            "company_website": "company_website",
            "companywebsite": "company_website",
            "website": "company_website",
            "review": "review",
            "reviews": "review",
        }
        normalized["source_type"] = source_type_aliases.get(normalized["source_type"], "web_search")

    # Objective override: known review-site domains are always "review" regardless of what
    # the LLM guessed from content alone.
    if _is_review_domain(normalized.get("source_url", "")):
        normalized["source_type"] = "review"

    return normalized


def extract_evidence(state: CompanyAnalysisState):
    evidence_records: list[EvidenceRecord] = []
    max_sources = state.get("max_sources", DEFAULT_MAX_SOURCES)
    max_content_chars = state.get("max_content_chars", DEFAULT_MAX_CONTENT_CHARS)
    sources = state.get("extracted_sources", [])[:max_sources]

    for source in sources:
        content = truncate_text(source.get("content", ""), max_content_chars)
        prompt = EXTRACTION_PROMPT.format(
            company_name=state.get("search_company_name") or state["company_name"],
            title=source.get("title", source.get("url", "")),
            url=source.get("url", ""),
            published_date=None,
            content=content,
        )

        logger.debug("[extract_evidence][prompt] %s\n%s", source.get("url", ""), prompt)

        response = None
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=8192,
                )
                break
            except Exception as exc:
                if "token" in str(exc).lower() and attempt == 0:
                    content = truncate_text(content, max(400, max_content_chars // 2))
                    prompt = EXTRACTION_PROMPT.format(
                        company_name=state.get("search_company_name") or state["company_name"],
                        title=source.get("title", source.get("url", "")),
                        url=source.get("url", ""),
                        published_date=None,
                        content=content,
                    )
                    continue
                raise

        content_text = response.choices[0].message.content or "[]"
        logger.debug("[extract_evidence][llm_response] %s\n%s", source.get("url", ""), content_text)
        payload = parse_json_array(content_text)
        if not payload:
            logger.warning("Model returned no evidence for: %s | raw content: %s", source.get("url", ""), content_text)

        for item in payload:
            normalized_item = _normalize_evidence_item(item, source)
            if not normalized_item:
                continue
            try:
                evidence_records.append(EvidenceRecord.model_validate(normalized_item))
            except Exception as exc:
                logger.warning("Evidence validation skipped: %s | problem item: %s", exc, normalized_item)
                continue

    return {"evidence": evidence_records}


# --------------------------------------------------------------------------
# Companies House: industry (SIC) and financial-performance evidence
# --------------------------------------------------------------------------

def fetch_company_profile_node(state: CompanyAnalysisState):
    """LangGraph node: pull the official CH profile + SIC codes for the resolved company number."""
    company_number = state.get("resolved_company_number") or ""
    if not company_number:
        return {"company_profile": None, "sic_codes": [], "sic_divisions": []}

    profile = get_company_profile(company_number)
    sic_codes = (profile or {}).get("sic_codes", []) or []
    return {
        "company_profile": profile,
        "sic_codes": sic_codes,
        "sic_divisions": describe_sic_codes(sic_codes),
    }


def build_financial_evidence(company_number, profile, filing_history):
    """Turn CH registrar facts (accounts overview + filing history) into EvidenceRecord-shaped
    dicts. These are registrar data, not LLM inference, so confidence is always "high"."""
    if not profile:
        return []

    today = date.today()
    source_url = CH_PUBLIC_PROFILE_URL.format(number=company_number)
    records = []

    accounts = profile.get("accounts") or {}
    last_accounts = accounts.get("last_accounts") or {}

    if last_accounts.get("made_up_to"):
        records.append({
            "claim": (
                f"Last filed accounts are classified as '{last_accounts.get('type', 'unknown')}' "
                f"for the period made up to {last_accounts.get('made_up_to')}."
            ),
            "category": "financial",
            "source_url": source_url,
            "source_type": "companies_house",
            "source_title": "Companies House company profile",
            "published_date": None,
            "extracted_at": today,
            "confidence": "high",
            "supporting_snippet": json.dumps(last_accounts),
        })

    if accounts.get("overdue"):
        records.append({
            "claim": "The company's accounts filing is currently overdue.",
            "category": "financial",
            "source_url": source_url,
            "source_type": "companies_house",
            "source_title": "Companies House company profile",
            "published_date": None,
            "extracted_at": today,
            "confidence": "high",
            "supporting_snippet": json.dumps(accounts),
        })

    company_status = profile.get("company_status")
    if company_status:
        records.append({
            "claim": f"Company registration status is '{company_status}'.",
            "category": "financial",
            "source_url": source_url,
            "source_type": "companies_house",
            "source_title": "Companies House company profile",
            "published_date": None,
            "extracted_at": today,
            "confidence": "high",
            "supporting_snippet": json.dumps({"company_status": company_status}),
        })

    for item in (filing_history or {}).get("items", []) or []:
        if item.get("category") != "accounts":
            continue
        filed_date = item.get("date")
        description = item.get("description") or item.get("type") or "accounts filing"
        published = None
        if filed_date:
            try:
                published = date.fromisoformat(filed_date)
            except ValueError:
                published = None
        records.append({
            "claim": f"Accounts filing recorded on {filed_date}: {description}.",
            "category": "financial",
            "source_url": source_url,
            "source_type": "companies_house",
            "source_title": "Companies House filing history",
            "published_date": published,
            "extracted_at": today,
            "confidence": "high",
            "supporting_snippet": json.dumps(item),
        })

    return records


def analyze_financials_node(state: CompanyAnalysisState):
    """LangGraph node: fetch accounts filing history and turn CH facts into financial evidence."""
    company_number = state.get("resolved_company_number") or ""
    profile = state.get("company_profile")

    filing_history = None
    if company_number:
        filing_history = get_filing_history(company_number, category="accounts", items_per_page=DEFAULT_ACCOUNTS_FILINGS)

    raw_records = build_financial_evidence(company_number, profile, filing_history)

    validated = []
    for record in raw_records:
        try:
            validated.append(EvidenceRecord.model_validate(record))
        except Exception as exc:
            logger.warning("Financial evidence validation skipped: %s", exc)

    return {"filing_history": filing_history, "financial_evidence": validated}


def _months_ago(months: int) -> date:
    today = date.today()
    year = today.year
    month = today.month - months
    while month <= 0:
        month += 12
        year -= 1
    day = min(today.day, 28)
    return date(year, month, day)


def _competition_level(national_count, regional_count):
    reference_count = regional_count if regional_count is not None else national_count
    if reference_count is None:
        return "unknown"
    if reference_count >= COMPETITION_LEVEL_THRESHOLDS["high"]:
        return "high"
    if reference_count >= COMPETITION_LEVEL_THRESHOLDS["medium"]:
        return "medium"
    return "low"


def analyze_competition_node(state: CompanyAnalysisState):
    """LangGraph node: for each registered SIC code, use CH Advanced Search to size the
    competitive set nationally, regionally (registered office region/locality), and by
    recent incorporation rate. Produces a structured, citable basis for the competition
    section of the final report - separate from (and complementary to) LLM-derived
    competition claims pulled from news/web sources."""
    sic_divisions = state.get("sic_divisions") or []
    profile = state.get("company_profile") or {}
    registered_office = profile.get("registered_office_address") or {}
    region = registered_office.get("region") or registered_office.get("locality")

    cutoff_date = _months_ago(RECENT_ENTRANT_WINDOW_MONTHS)

    competition_stats = []
    for entry in sic_divisions[:DEFAULT_COMPETITOR_SIC_LIMIT]:
        code = entry["code"]

        national = search_companies_by_sic(code, company_status="active", size=1)
        national_count = (national or {}).get("hits")

        regional_count = None
        if region:
            regional = search_companies_by_sic(code, company_status="active", size=1, location=region)
            regional_count = (regional or {}).get("hits")

        recent = search_companies_by_sic(code, company_status="active", size=1, incorporated_from=cutoff_date.isoformat())
        recent_entrants_count = (recent or {}).get("hits")

        rationale = (
            f"{national_count if national_count is not None else 'unknown'} active UK companies are registered under "
            f"SIC {code} ({entry['division_description']})"
            + (f"; {regional_count} of those are registered in {region}" if regional_count is not None else "; no registered-office region available for a geographic cut")
            + (f"; {recent_entrants_count} were incorporated in the last {RECENT_ENTRANT_WINDOW_MONTHS} months" if recent_entrants_count is not None else "")
            + ". Source: Companies House Advanced Search, filtered by SIC code. "
            + "Caveat: shared SIC code is a proxy for the competitive set, not a confirmed list of direct competitors, "
            + "and the registered code may not reflect the company's current primary activity."
        )

        competition_stats.append({
            "sic_code": code,
            "division": entry["division"],
            "division_description": entry["division_description"],
            "region_filter": region,
            "national_active_companies": national_count,
            "regional_active_companies": regional_count,
            "recent_entrants_count": recent_entrants_count,
            "recent_entrants_window_months": RECENT_ENTRANT_WINDOW_MONTHS,
            "competition_level": _competition_level(national_count, regional_count),
            "rationale": rationale,
        })

    return {"competition_stats": competition_stats}


# --------------------------------------------------------------------------
# Synthesis: turning evidence into an explainable, citation-backed report
# --------------------------------------------------------------------------

def _evidence_to_dict(evidence_item):
    if hasattr(evidence_item, "model_dump"):
        return evidence_item.model_dump()
    return dict(evidence_item)


def format_evidence_for_prompt(evidence_records):
    """Number every evidence record so the LLM can cite it by index, and keep that same
    ordered list around so the rendered report can map citations back to real source URLs."""
    lines = []
    index_list = []
    for i, ev in enumerate(evidence_records, start=1):
        ev_dict = _evidence_to_dict(ev)
        index_list.append(ev_dict)
        snippet = (ev_dict.get("supporting_snippet") or "")[:220]
        lines.append(
            f"[{i}] category={ev_dict.get('category')} | source_type={ev_dict.get('source_type')} | "
            f"confidence={ev_dict.get('confidence')} | published={ev_dict.get('published_date')}\n"
            f"    claim: {ev_dict.get('claim')}\n"
            f"    source: {ev_dict.get('source_title') or ev_dict.get('source_url')} ({ev_dict.get('source_url')})\n"
            f"    snippet: {snippet}"
        )
    return "\n".join(lines), index_list


def parse_json_object(text: str):
    """Parse a JSON object from an LLM response, tolerating markdown fences and - like
    parse_json_array - a response that got cut off mid-object because it hit the output
    token budget (long synthesis responses with many citations are the most likely to truncate)."""
    if not text:
        return {}
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        payload = json.loads(cleaned)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, re.S)
    candidate = match.group(0) if match else cleaned
    try:
        payload = json.loads(candidate)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        pass

    # Truncated mid-object: trim back to the last complete "key": value pair and re-close
    # braces/brackets in the order they were opened.
    last_comma = candidate.rfind(",")
    while last_comma != -1:
        repaired = candidate[:last_comma]
        open_braces = repaired.count("{") - repaired.count("}")
        open_brackets = repaired.count("[") - repaired.count("]")
        repaired += "]" * max(open_brackets, 0) + "}" * max(open_braces, 0)
        try:
            payload = json.loads(repaired)
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
        last_comma = candidate.rfind(",", 0, last_comma)

    return {}


def synthesize_report_node(state: CompanyAnalysisState):
    """LangGraph node: the final synthesis step. Takes the merged evidence pool + quantitative
    competition stats + registrar profile and asks the LLM to write the three report sections
    the brief requires, with inline citations back to numbered evidence and explicit
    uncertainty notes where evidence is thin or contradictory."""
    company_name = state.get("search_company_name") or state.get("company_name") or ""
    profile = state.get("company_profile") or {}
    all_evidence = state.get("all_evidence") or state.get("evidence") or []
    competition_stats = state.get("competition_stats") or []

    evidence_text, evidence_index = format_evidence_for_prompt(all_evidence)
    if not evidence_text:
        evidence_text = "(no evidence records were extracted)"

    prompt = SYNTHESIS_PROMPT.format(
        company_name=company_name,
        company_number=state.get("resolved_company_number") or "unknown",
        company_status=profile.get("company_status", "unknown"),
        incorporation_date=profile.get("date_of_creation", "unknown"),
        sic_divisions=json.dumps(state.get("sic_divisions") or []),
        competition_stats_json=json.dumps(competition_stats, default=str),
        evidence_text=evidence_text,
    )

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=8192,
    )
    raw_report_text = response.choices[0].message.content or "{}"
    report = parse_json_object(raw_report_text)

    if not report:
        # The model returned something, but it wasn't parseable JSON even after the repair
        # attempt - surface that as a distinct, visible failure mode rather than letting it
        # look identical to a legitimate "no evidence" report.
        report = {
            "business_model_summary": "",
            "competition": {},
            "quality": {},
            "overall_confidence": "low",
            "uncertainty_notes": [],
        }
        report["uncertainty_notes"].append(
            "Report synthesis failed: the model's response could not be parsed as JSON. "
            "Re-run synthesize_report_node, or inspect the raw LLM output directly."
        )

    if not evidence_index:
        report.setdefault("uncertainty_notes", [])
        report["uncertainty_notes"].append(
            "No evidence records were extracted from any source - treat this report as a placeholder, not a finding."
        )

    if state.get("ambiguous_match"):
        report.setdefault("uncertainty_notes", [])
        report["uncertainty_notes"].append(
            state.get("ambiguity_note") or "Entity match to Companies House record was ambiguous."
        )

    return {"report": report, "evidence_index": evidence_index}


def render_report_markdown(state: CompanyAnalysisState) -> str:
    """Turn the structured report JSON + evidence index into a readable markdown report,
    including a References section that resolves every [n] citation to its source."""
    company_name = state.get("search_company_name") or state.get("company_name") or "Unknown company"
    company_number = state.get("resolved_company_number") or "unknown"
    report = state.get("report") or {}
    evidence_index = state.get("evidence_index") or []
    competition_stats = state.get("competition_stats") or []

    def cite(nums):
        return " ".join(f"[{n}]" for n in nums or [])

    lines = []
    lines.append(f"# Company Intelligence Report: {company_name}")
    lines.append(f"*Companies House number: {company_number} | Overall confidence: **{report.get('overall_confidence', 'unknown')}***\n")

    lines.append("## Business model summary")
    lines.append(report.get("business_model_summary", "_No summary generated._") + "\n")

    lines.append("## Competition")
    competition = report.get("competition") or {}
    lines.append(f"- **Level:** {competition.get('level', 'unknown')}")
    lines.append(f"- **Geographic basis:** {competition.get('geographic_basis', 'unknown')}")
    if competition.get("key_drivers"):
        lines.append(f"- **Key drivers:** {', '.join(competition['key_drivers'])}")
    lines.append("")
    lines.append(competition.get("narrative", "_No competition narrative generated._"))
    lines.append("")
    if competition_stats:
        lines.append("| SIC code | Division | National active cos. | Regional active cos. | Recent entrants (24mo) |")
        lines.append("|---|---|---|---|---|")
        for stat in competition_stats:
            lines.append(
                f"| {stat.get('sic_code')} | {stat.get('division_description')} | "
                f"{stat.get('national_active_companies')} | {stat.get('regional_active_companies')} | "
                f"{stat.get('recent_entrants_count')} |"
            )
        lines.append("")

    lines.append("## Quality (customer / trade press signal)")
    quality = report.get("quality") or {}
    lines.append(f"- **Signal:** {quality.get('signal', 'insufficient_evidence')}\n")
    lines.append(quality.get("narrative", "_No quality narrative generated._"))
    lines.append("")
    for theme in quality.get("themes") or []:
        lines.append(f"- **{theme.get('theme')}** ({theme.get('sentiment')}) {cite(theme.get('citations'))}")
    lines.append("")

    if report.get("uncertainty_notes"):
        lines.append("## Uncertainty & evidence gaps")
        for note in report["uncertainty_notes"]:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("## References")
    # Group by source_url first: the same source often backs multiple numbered claims
    # (e.g. every Companies House registrar fact cites the same profile URL), so listing
    # one line per claim showed the same reference repeated. List each source once, with
    # every citation number that points to it.
    sources_by_url = {}
    for i, ev in enumerate(evidence_index, start=1):
        url = ev.get("source_url")
        entry = sources_by_url.setdefault(url, {
            "title": ev.get("source_title") or url,
            "source_type": ev.get("source_type"),
            "confidence": ev.get("confidence"),
            "citation_numbers": [],
        })
        entry["citation_numbers"].append(i)
    for url, entry in sources_by_url.items():
        cite_str = "".join(f"[{n}]" for n in entry["citation_numbers"])
        lines.append(
            f"{cite_str} {entry['title']} — {url} "
            f"(source_type={entry['source_type']}, confidence={entry['confidence']})"
        )

    return "\n".join(lines)


def merge_evidence_node(state: CompanyAnalysisState):
    """Combine registrar-grade financial evidence with LLM-derived web/news/review evidence into one pool."""
    financial_evidence = state.get("financial_evidence") or []
    web_evidence = state.get("evidence") or []
    return {"all_evidence": list(financial_evidence) + list(web_evidence)}


# --------------------------------------------------------------------------
# Graph assembly
# --------------------------------------------------------------------------

# Single unified graph: entity resolution -> Companies House profile/financials/competition
# -> web/news/review evidence extraction -> merge -> citation-backed synthesis.
def build_graph() -> StateGraph:
    workflow = StateGraph(CompanyAnalysisState)
    workflow.add_node("fetch_company_info", fetch_company_info)
    workflow.add_node("infer_search_company_name", infer_search_company_name)
    workflow.add_node("fetch_company_profile", fetch_company_profile_node)
    workflow.add_node("analyze_financials", analyze_financials_node)
    workflow.add_node("analyze_competition", analyze_competition_node)
    workflow.add_node("fetch_public_sources", fetch_public_sources)
    workflow.add_node("extract_target_urls", extract_target_urls)
    workflow.add_node("read_sources_in_parallel", read_sources_in_parallel)
    workflow.add_node("extract_evidence", extract_evidence)
    workflow.add_node("merge_evidence", merge_evidence_node)
    workflow.add_node("synthesize_report", synthesize_report_node)

    workflow.add_edge(START, "fetch_company_info")
    workflow.add_edge("fetch_company_info", "infer_search_company_name")

    workflow.add_conditional_edges(
        "infer_search_company_name",
        should_continue_after_inference,
        {
            "fetch_public_sources": "fetch_company_profile",
            END: END,
        },
    )

    workflow.add_edge("fetch_company_profile", "analyze_financials")
    workflow.add_edge("analyze_financials", "analyze_competition")
    workflow.add_edge("analyze_competition", "fetch_public_sources")
    workflow.add_edge("fetch_public_sources", "extract_target_urls")
    workflow.add_edge("extract_target_urls", "read_sources_in_parallel")
    workflow.add_edge("read_sources_in_parallel", "extract_evidence")
    workflow.add_edge("extract_evidence", "merge_evidence")
    workflow.add_edge("merge_evidence", "synthesize_report")
    workflow.add_edge("synthesize_report", END)

    return workflow


app = build_graph().compile()


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def run_company_analysis(
    company_name: str,
    max_news_urls: int = DEFAULT_MAX_NEWS_URLS,
    max_web_urls: int = DEFAULT_MAX_WEB_URLS,
    max_review_urls: int = DEFAULT_MAX_REVIEW_URLS,
    max_sources: int = DEFAULT_MAX_SOURCES,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> dict:
    """Single entry point for the full pipeline: accepts a UK company name OR Companies House
    number, resolves it to one legal entity (flagging ambiguous matches), pulls registrar-grade
    profile/financial/competition data plus web/news/review evidence, extracts structured
    EvidenceRecords, and synthesises a citation-backed report covering business model,
    competition, and quality - with explicit uncertainty notes wherever evidence is thin.

    Steps are run manually (rather than via app.invoke) so intermediate state can be inspected/
    logged at each stage. The compiled `app` graph above encodes the identical orchestration
    and can be used interchangeably, e.g. app.invoke({"company_name": ..., ...}).
    """
    state: CompanyAnalysisState = {
        "company_name": company_name,
        "max_news_urls": max_news_urls,
        "max_web_urls": max_web_urls,
        "max_review_urls": max_review_urls,
        "max_sources": max_sources,
        "max_content_chars": max_content_chars,
    }

    state.update(fetch_company_info(state))

    inference_result = infer_search_company_name(state)
    state.update(inference_result)
    _log_similarity_result(state, inference_result)

    if inference_result.get("search_company_name") == "No similar companies found":
        logger.info("Stopping because no similar company was found.")
        return {**state, **inference_result}

    state.update(fetch_company_profile_node(state))
    logger.info("SIC divisions: %s", state.get("sic_divisions"))

    state.update(analyze_financials_node(state))
    logger.info("Financial evidence records: %s", len(state.get("financial_evidence") or []))

    state.update(analyze_competition_node(state))
    logger.info("Competition stats: %s", state.get("competition_stats"))

    state.update(fetch_public_sources(state))
    state.update(extract_target_urls(state))
    state.update(read_sources_in_parallel(state))
    state.update(extract_evidence(state))
    state.update(merge_evidence_node(state))
    logger.info("Total combined evidence records: %s", len(state.get("all_evidence") or []))

    state.update(synthesize_report_node(state))
    state["report_markdown"] = render_report_markdown(state)

    return state


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a citation-backed UK company intelligence report.")
    parser.add_argument("company", help="UK company name or Companies House registration number")
    parser.add_argument("--max-news-urls", type=int, default=DEFAULT_MAX_NEWS_URLS)
    parser.add_argument("--max-web-urls", type=int, default=DEFAULT_MAX_WEB_URLS)
    parser.add_argument("--max-review-urls", type=int, default=DEFAULT_MAX_REVIEW_URLS)
    parser.add_argument("--max-sources", type=int, default=DEFAULT_MAX_SOURCES)
    parser.add_argument("--max-content-chars", type=int, default=DEFAULT_MAX_CONTENT_CHARS)
    parser.add_argument("-o", "--output", help="Write the markdown report to this file instead of stdout")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    result = run_company_analysis(
        args.company,
        max_news_urls=args.max_news_urls,
        max_web_urls=args.max_web_urls,
        max_review_urls=args.max_review_urls,
        max_sources=args.max_sources,
        max_content_chars=args.max_content_chars,
    )

    if result.get("search_company_name") == "No similar companies found":
        logger.warning("Could not confidently resolve '%s' to a Companies House entity.", args.company)
        print(f"Could not confidently resolve '{args.company}' to a Companies House entity. "
              f"See {LOG_FILE} for details.", file=sys.stderr)
        return 1

    report_markdown = result["report_markdown"]

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report_markdown)
        print(f"Report written to {args.output}")
    else:
        print(report_markdown)

    logger.info("--- Raw evidence records (for audit) ---")
    for i, ev in enumerate(result.get("evidence_index") or [], start=1):
        logger.info("[%s] (%s/%s, %s) %s", i, ev.get("category"), ev.get("source_type"), ev.get("confidence"), ev.get("claim"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
