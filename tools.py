"""Arbeitnow Jobs API integration exposed as a LangChain @tool, plus deduplication helpers."""

from datetime import datetime, timezone
import html
import re
from typing import Any
from urllib.parse import urlparse, urlunparse

from langchain_core.tools import tool
import requests

from config import API_TIMEOUT_SECONDS, ARBEITNOW_API_URL


def strip_html(raw_html: str) -> str:
    """Convert an HTML job description into clean, readable plain text."""
    if not raw_html:
        return ""
    text = re.sub(r"<(br|p|div|li|h[1-6])\b[^>]*>", "\n", raw_html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def format_posting_date(created_at: Any) -> str:
    """Normalize Arbeitnow created_at (Unix timestamp or ISO string) to YYYY-MM-DD."""
    if created_at is None or created_at == "":
        return ""
    if isinstance(created_at, (int, float)):
        try:
            dt = datetime.fromtimestamp(float(created_at), tz=timezone.utc)
            return dt.strftime("%Y-%m-%d")
        except (ValueError, OSError, OverflowError):
            return ""
    if isinstance(created_at, str):
        stripped = created_at.strip()
        if stripped.isdigit():
            try:
                dt = datetime.fromtimestamp(float(stripped), tz=timezone.utc)
                return dt.strftime("%Y-%m-%d")
            except (ValueError, OSError, OverflowError):
                return ""
        # Validate ISO date prefixes strictly so invalid strings return ""
        match = re.match(r"^(\d{4}-\d{2}-\d{2})", stripped)
        if match:
            try:
                datetime.strptime(match.group(1), "%Y-%m-%d")
                return match.group(1)
            except ValueError:
                return ""
        return ""
    return ""


def extract_salary_from_text(text: str) -> dict[str, Any] | None:
    """Conservatively extract explicit salary info from job text if genuinely present.

    Returns None when no clear currency + salary figure is stated, so we never invent data.
    """
    if not text:
        return None

    # Look for explicit salary cues near currency markers (e.g. "$80,000 - $100,000", "€60k", "EUR 55,000")
    currency_map = {
        "$": "USD",
        "usd": "USD",
        "€": "EUR",
        "eur": "EUR",
        "£": "GBP",
        "gbp": "GBP",
        "₹": "INR",
        "inr": "INR",
    }

    # Match patterns like: €50,000 - €70,000 / year, $90k-$120k, USD 80000, €4,500/month
    pattern = re.compile(
        r"(?P<curr1>€|\$|£|₹|\b(?:USD|EUR|GBP|INR)\b)\s*"
        r"(?P<min_val>\d{1,3}(?:[.,]\d{3})+|\d+(?:\.\d+)?)\s*(?P<min_k>[kK])?"
        r"(?:\s*(?:-|to|–|—)\s*(?:€|\$|£|₹|\b(?:USD|EUR|GBP|INR)\b)?\s*"
        r"(?P<max_val>\d{1,3}(?:[.,]\d{3})+|\d+(?:\.\d+)?)\s*(?P<max_k>[kK])?)?"
        r"(?:\s*(?:/|per)\s*(?P<period>year|yr|annum|annual|month|mo|hour|hr))?",
        flags=re.IGNORECASE,
    )

    def _parse_amount(num_str: str, has_k: str | None) -> float | None:
        cleaned = num_str.replace(",", "")
        # Handle European thousand separator like 60.000
        if re.match(r"^\d{1,3}\.\d{3}$", cleaned):
            cleaned = cleaned.replace(".", "")
        try:
            val = float(cleaned)
        except ValueError:
            return None
        if has_k:
            val *= 1000.0
        return val

    for match in pattern.finditer(text):
        # Verify surrounding context looks like compensation, not revenue/funding/liability
        start = max(0, match.start() - 40)
        end = min(len(text), match.end() + 40)
        context = text[start:end].lower()
        if any(
            bad in context
            for bad in [
                "funding",
                "revenue",
                "valuation",
                "budget",
                "users",
                "downloads",
                "insurance",
                "liability",
                "fine",
                "penalty",
                "prize",
                "award",
                "grant",
                "equity",
            ]
        ):
            continue

        curr_raw = (match.group("curr1") or "").lower()
        currency = currency_map.get(curr_raw)
        if not currency:
            continue

        min_val = _parse_amount(match.group("min_val"), match.group("min_k"))
        max_raw = match.group("max_val")
        max_val = _parse_amount(max_raw, match.group("max_k")) if max_raw else min_val
        if min_val is None or max_val is None:
            continue

        # Handle shorthand like "$80 - $100k" where only the upper bound carries 'k'
        if not match.group("min_k") and match.group("max_k") and min_val < 1000 and max_val >= 10000:
            min_val *= 1000.0

        period_raw = (match.group("period") or "").lower()
        if period_raw in {"hour", "hr"}:
            period = "hourly"
        elif period_raw in {"month", "mo"}:
            period = "monthly"
        elif period_raw in {"year", "yr", "annum", "annual"}:
            period = "annual"
        else:
            # Infer conservatively from magnitude: < 15000 is likely monthly unless hourly (< 250)
            if max_val < 250:
                period = "hourly"
            elif max_val < 15000:
                period = "monthly"
            else:
                period = "annual"

        # Filter out implausible numbers (e.g., "$5" or "$100,000,000")
        if period == "annual" and not (10000 <= min_val <= 1000000):
            continue
        if period == "monthly" and not (500 <= min_val <= 50000):
            continue
        if period == "hourly" and not (10 <= min_val <= 500):
            continue

        if min_val > max_val:
            min_val, max_val = max_val, min_val

        return {
            "raw": match.group(0).strip(),
            "min": min_val,
            "max": max_val,
            "currency": currency,
            "period": period,
        }

    return None


def normalize_url(url: str) -> str:
    """Normalize a job URL for reliable deduplication."""
    if not url:
        return ""
    parsed = urlparse(url.strip().lower())
    clean_path = parsed.path.rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, clean_path, "", "", ""))


def deduplicate_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate job postings using normalized job_url or title+company+location."""
    seen: set[str] = set()
    unique_jobs: list[dict[str, Any]] = []

    for job in jobs:
        norm_url = normalize_url(str(job.get("job_url") or ""))
        if norm_url:
            key = f"url:{norm_url}"
        else:
            title = str(job.get("job_title") or "").strip().lower()
            company = str(job.get("company") or "").strip().lower()
            location = str(job.get("location") or "").strip().lower()
            key = f"meta:{title}|{company}|{location}"

        if key in seen:
            continue
        seen.add(key)
        unique_jobs.append(job)

    return unique_jobs


def _tokenize(text: str) -> list[str]:
    stopwords = {"and", "or", "the", "of", "in", "for", "with", "a", "an", "m", "w", "d", "f"}
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in stopwords and len(t) > 1]


_IT_TITLE_MARKERS = {
    "software",
    "backend",
    "frontend",
    "front-end",
    "full stack",
    "fullstack",
    "devops",
    "sre",
    "site reliability",
    "cloud",
    "inference",
    "support engineer",
    "kubernetes",
    "machine learning",
    "ml",
    "ai",
    "artificial intelligence",
    "data engineer",
    "data science",
    "data scientist",
    "platform engineer",
    "firmware",
    "embedded",
    "ios",
    "android",
    "react",
    "angular",
    "golang",
    "java",
    "python",
    "rust",
    "c++",
    "qa",
    "test automation",
    "cybersecurity",
    "security engineer",
    "network engineer",
    "sales engineer",
    "solutions engineer",
    "robot learning",
    "optical design",
    "paketierer",
    "sap",
    "datacenter",
}

_IT_DESC_STACK_TERMS = {
    "kubernetes",
    "docker",
    "pytorch",
    "tensorflow",
    "terraform",
    "react",
    "microservices",
    "ci/cd",
    "fastapi",
    "django",
    "golang",
    "typescript",
}

ROLE_DOMAIN_PROFILES: dict[str, dict[str, Any]] = {
    "civil": {
        "triggers": {
            "civil engineer",
            "civil engineering",
            "structural engineer",
            "geotechnical engineer",
            "transportation engineer",
            "water resources engineer",
            "highway engineer",
            "construction engineer",
            "site engineer",
        },
        "title_keywords": {
            "civil",
            "structural",
            "geotechnical",
            "transportation",
            "highway",
            "water resources",
            "bridge",
            "stormwater",
            "drainage",
            "construction engineer",
            "site engineer",
            "land development",
            "site development",
            "bauingenieur",
            "tiefbau",
            "hochbau",
        },
        "domain_keywords": {
            "civil engineering",
            "civil 3d",
            "autocad",
            "revit",
            "microstation",
            "geotechnical",
            "stormwater",
            "drainage",
            "surveying",
            "asphalt",
            "site development",
            "land development",
            "hydrology",
            "pe license",
            "staad",
            "etabs",
            "bentley",
            "hec-ras",
            "structural",
            "bauingenieur",
        },
        "incompatible_title_markers": _IT_TITLE_MARKERS,
    },
    "mechanical": {
        "triggers": {
            "mechanical engineer",
            "hvac engineer",
            "manufacturing engineer",
        },
        "title_keywords": {
            "mechanical",
            "hvac",
            "manufacturing",
            "piping",
            "thermal",
            "maschinenbau",
        },
        "domain_keywords": {
            "mechanical engineering",
            "solidworks",
            "catia",
            "ansys",
            "thermodynamics",
            "hvac",
            "fea",
            "cnc",
            "piping",
        },
        "incompatible_title_markers": _IT_TITLE_MARKERS,
    },
    "electrical": {
        "triggers": {
            "electrical engineer",
            "power systems engineer",
            "controls engineer",
        },
        "title_keywords": {
            "electrical",
            "power systems",
            "substation",
            "switchgear",
            "controls",
            "elektrotechnik",
        },
        "domain_keywords": {
            "electrical engineering",
            "pcb",
            "power systems",
            "switchgear",
            "substation",
            "plc",
            "scada",
            "high voltage",
        },
        "incompatible_title_markers": _IT_TITLE_MARKERS,
    },
    "data_analyst": {
        "kind": "analytics",
        "triggers": {
            "data analyst",
            "bi analyst",
            "business intelligence analyst",
            "reporting analyst",
            "analytics analyst",
        },
        "title_keywords": {
            "data analyst",
            "bi analyst",
            "business intelligence analyst",
            "reporting analyst",
            "analytics analyst",
            "product analyst",
            "marketing analyst",
            "quantitative analyst",
        },
        "domain_keywords": {
            "sql",
            "tableau",
            "power bi",
            "looker",
            "excel",
            "python",
            "data visualization",
            "data analysis",
            "dashboard",
            "a/b testing",
            "bigquery",
            "snowflake",
            "pandas",
            "statistics",
            "kpi",
            "etl",
            "reporting",
            "google analytics",
        },
        "incompatible_title_markers": {
            "business analyst",
            "business consulting",
            "principal consultant",
            "management consultant",
            "project manager",
            "core banking",
            "payments",
            "credit and capital",
            "private equity",
            "software engineer",
            "software developer",
            "software development",
            "backend",
            "frontend",
            "front-end",
            "full stack",
            "fullstack",
            "devops",
            "sre",
            "kubernetes",
            "ai architect",
            "data architect",
            "data engineer",
            "data modelling consultant",
            "sap",
            "erp",
            "java",
            "spring boot",
            "node.js",
            "c#",
            ".net",
            "sales",
            "recruiter",
            "hr",
        },
        "incompatible_desc_frameworks": {
            "spring boot",
            "node.js",
            "nodejs",
            "c#",
            ".net",
            "react",
            "angular",
            "kubernetes",
        },
    },
}


def _contains_phrase(text: str, phrase: str) -> bool:
    escaped = re.escape(phrase.lower())
    return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text))


def _get_role_domain_profile(target_role: str) -> dict[str, Any] | None:
    role_lower = (target_role or "").strip().lower()
    for profile in ROLE_DOMAIN_PROFILES.values():
        if any(trigger in role_lower for trigger in profile["triggers"]):
            return profile
    return None


def is_relevant_to_target_role(job: dict[str, Any], target_role: str) -> bool:
    """Inspect job title, tags, AND description to verify genuine role relevance.

    Prevents non-IT engineering queries (e.g. 'Civil Engineer') or 'Data Analyst'
    from matching unrelated Software/ML/DevOps/Consulting postings.
    """
    title_lower = str(job.get("job_title") or "").lower()
    tags_lower = " ".join(str(t).lower() for t in (job.get("tags") or []))
    desc_lower = str(job.get("description") or "").lower()
    full_text = f"{title_lower}\n{tags_lower}\n{desc_lower}"

    profile = _get_role_domain_profile(target_role)
    if profile is not None:
        title_kws = profile["title_keywords"]
        domain_kws = profile["domain_keywords"]
        bad_markers = profile["incompatible_title_markers"]

        title_has_domain = any(_contains_phrase(title_lower, kw) for kw in title_kws)
        title_has_bad = any(_contains_phrase(title_lower, m) for m in bad_markers)

        # Special handling for analytics roles (e.g. Data Analyst vs Business Consulting / Java Dev)
        if profile.get("kind") == "analytics":
            explicit_data_analyst_title = any(
                _contains_phrase(title_lower, kw)
                for kw in {"data analyst", "bi analyst", "business intelligence analyst", "reporting analyst"}
            )
            if title_has_bad and not explicit_data_analyst_title:
                return False
            if "business consulting" in tags_lower and not explicit_data_analyst_title:
                return False

            analyst_with_data_cue = _contains_phrase(title_lower, "analyst") and any(
                _contains_phrase(title_lower, cue) for cue in {"data", "bi", "analytics", "reporting"}
            )
            if not (title_has_domain or analyst_with_data_cue):
                return False

            desc_domain_hits = sum(1 for kw in domain_kws if _contains_phrase(f"{tags_lower}\n{desc_lower}", kw))
            bad_fw_hits = sum(
                1 for fw in profile.get("incompatible_desc_frameworks", set()) if _contains_phrase(desc_lower, fw)
            )
            if bad_fw_hits >= 2 and desc_domain_hits < 2:
                return False
            if len(desc_lower.strip()) > 40 and desc_domain_hits == 0 and not explicit_data_analyst_title:
                return False
            return True

        # Reject software/AI/DevOps/Cloud/Developer titles immediately for non-IT engineering
        if title_has_bad:
            return False

        desc_domain_hits = sum(1 for kw in domain_kws if _contains_phrase(f"{tags_lower}\n{desc_lower}", kw))
        desc_it_hits = sum(1 for term in _IT_DESC_STACK_TERMS if _contains_phrase(desc_lower, term))

        # Reject postings dominated by IT/cloud/ML tooling without strong civil/domain evidence
        if desc_it_hits >= 2 and desc_domain_hits == 0:
            return False

        if title_has_domain and desc_it_hits < 2:
            return True

        # Allow generic 'Engineer' title only if strong domain evidence appears in description and no IT stack
        if _contains_phrase(title_lower, "engineer") and desc_domain_hits >= 2 and desc_it_hits == 0:
            return True

        return False

    # General role matching across title + tags + description
    query_tokens = _tokenize(target_role)
    if not query_tokens:
        return True

    generic_nouns = {"engineer", "developer", "analyst", "manager", "designer", "consultant", "specialist", "lead"}
    non_generic = [tok for tok in query_tokens if tok not in generic_nouns]

    # At least one query token must appear in title
    if not any(_contains_phrase(title_lower, tok) for tok in query_tokens):
        return False

    # If the role includes qualifiers (e.g. "Data Analyst", "Backend Engineer"),
    # all qualifiers must appear across title/tags/description (never match on noun alone).
    if non_generic:
        return all(_contains_phrase(full_text, tok) for tok in non_generic) and all(
            _contains_phrase(full_text, tok) for tok in query_tokens
        )

    return all(_contains_phrase(full_text, tok) for tok in query_tokens)


def classify_location_scope(job: dict[str, Any], target_location: str) -> str:
    """Classify a posting as 'exact_location', 'remote', or 'global_fallback'."""
    loc_clean = (target_location or "").strip().lower()
    title_lower = str(job.get("job_title") or "").lower()
    job_loc = str(job.get("location") or "").lower()
    is_remote = bool(job.get("remote", False)) or ("remote" in title_lower) or ("remote" in job_loc)

    if not loc_clean or loc_clean in {"any", "global", "worldwide", "all"}:
        return "remote" if is_remote else "global_fallback"

    if loc_clean == "remote":
        return "remote" if is_remote else "global_fallback"

    # For "City, State/Country" (e.g. "Dallas, Texas"), require the primary city token for exact_location
    loc_parts = [part.strip() for part in re.split(r"[,/;|]+", loc_clean) if part.strip()]
    primary_loc = loc_parts[0] if loc_parts else loc_clean
    if primary_loc and _contains_phrase(job_loc, primary_loc):
        return "exact_location"

    if is_remote:
        return "remote"

    return "global_fallback"


def matches_job_query(job: dict[str, Any], job_title: str, location: str) -> bool:
    """Check whether a normalized Arbeitnow posting matches the requested title and location."""
    if not is_relevant_to_target_role(job, job_title):
        return False

    loc_clean = (location or "").strip().lower()
    if not loc_clean or loc_clean in {"any", "global", "worldwide", "all"}:
        return True

    scope = classify_location_scope(job, location)
    if loc_clean == "remote":
        return scope == "remote"
    return scope == "exact_location"


def normalize_arbeitnow_posting(raw: dict[str, Any]) -> dict[str, Any]:
    """Safely extract and normalize fields from a raw Arbeitnow job entry."""
    title = str(raw.get("title") or "Untitled Role").strip()
    company = str(raw.get("company_name") or "Unknown Company").strip()
    raw_loc = str(raw.get("location") or "").strip()
    is_remote = bool(raw.get("remote", False))
    location = raw_loc if raw_loc else ("Remote" if is_remote else "Not specified")

    description = strip_html(str(raw.get("description") or ""))

    raw_tags = raw.get("tags") or []
    if not isinstance(raw_tags, list):
        raw_tags = [str(raw_tags)]
    job_types = raw.get("job_types") or []
    if not isinstance(job_types, list):
        job_types = [str(job_types)]

    tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    url = str(raw.get("url") or "").strip()
    if not url and raw.get("slug"):
        url = f"https://www.arbeitnow.com/jobs/{raw['slug']}"

    posting_date = format_posting_date(raw.get("created_at"))

    # Arbeitnow does not provide a structured salary field; only extract if explicitly stated
    salary = None
    if isinstance(raw.get("salary"), dict):
        salary = raw["salary"]
    else:
        salary = extract_salary_from_text(description)

    return {
        "job_title": title,
        "company": company,
        "location": location,
        "remote": is_remote,
        "job_types": [str(jt).strip() for jt in job_types if str(jt).strip()],
        "description": description,
        "tags": tags,
        "job_url": url,
        "posting_date": posting_date,
        "salary": salary,
    }


@tool
def fetch_arbeitnow_jobs(job_title: str, location: str = "", page: int = 1) -> dict[str, Any]:
    """Fetch real job postings from the Arbeitnow public Jobs API and filter by title and location.

    Args:
        job_title: Target job title or keywords (e.g. "Data Analyst", "Backend Engineer").
        location: Target city, state, country, "Remote", or "" for any location.
        page: 1-based page number for the Arbeitnow API pagination.

    Returns:
        A dictionary containing:
        - jobs: list of matching deduplicated normalized job dicts
        - raw_count: total postings returned on the API page
        - matched_count: number of postings matching job_title and location
        - page: requested page number
        - has_next_page: whether another page is available
        - error: error message if the request failed, else None
    """
    safe_page = max(1, int(page or 1))
    try:
        response = requests.get(
            ARBEITNOW_API_URL,
            params={"page": safe_page},
            timeout=API_TIMEOUT_SECONDS,
            headers={"Accept": "application/json", "User-Agent": "TalentMarketScout/1.0"},
        )
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.Timeout:
        return {
            "jobs": [],
            "raw_count": 0,
            "matched_count": 0,
            "page": safe_page,
            "has_next_page": False,
            "error": f"Arbeitnow API request timed out after {API_TIMEOUT_SECONDS}s on page {safe_page}.",
        }
    except requests.exceptions.RequestException as exc:
        return {
            "jobs": [],
            "raw_count": 0,
            "matched_count": 0,
            "page": safe_page,
            "has_next_page": False,
            "error": f"Arbeitnow API request failed on page {safe_page}: {exc}",
        }
    except ValueError as exc:
        return {
            "jobs": [],
            "raw_count": 0,
            "matched_count": 0,
            "page": safe_page,
            "has_next_page": False,
            "error": f"Invalid JSON returned by Arbeitnow API on page {safe_page}: {exc}",
        }

    if not isinstance(payload, dict):
        return {
            "jobs": [],
            "raw_count": 0,
            "matched_count": 0,
            "page": safe_page,
            "has_next_page": False,
            "error": "Unexpected response format from Arbeitnow API.",
        }

    raw_jobs = payload.get("data") or []
    if not isinstance(raw_jobs, list) or len(raw_jobs) == 0:
        return {
            "jobs": [],
            "raw_count": 0,
            "matched_count": 0,
            "page": safe_page,
            "has_next_page": False,
            "error": None,
        }

    normalized = [normalize_arbeitnow_posting(item) for item in raw_jobs if isinstance(item, dict)]
    matched = [job for job in normalized if matches_job_query(job, job_title=job_title, location=location)]
    deduped = deduplicate_jobs(matched)

    links = payload.get("links") or {}
    has_next = bool(links.get("next")) if isinstance(links, dict) else False

    return {
        "jobs": deduped,
        "raw_count": len(raw_jobs),
        "matched_count": len(deduped),
        "page": safe_page,
        "has_next_page": has_next,
        "error": None,
    }
