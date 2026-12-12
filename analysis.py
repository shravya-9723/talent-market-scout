"""Market analysis utilities for demand, compensation, and skills extraction."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import re
import statistics
from typing import Any

from config import ANALYSIS_BATCH_SIZE, MIN_POSTINGS_THRESHOLD
from tools import classify_location_scope, is_relevant_to_target_role

# Canonical skill aliases so variations like "Postgres" and "PostgreSQL" merge cleanly.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "py": "Python",
    "python": "Python",
    "sql": "SQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "t-sql": "SQL Server",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "google sheets": "Google Sheets",
    "r": "R",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud (GCP)",
    "google cloud": "Google Cloud (GCP)",
    "google cloud platform": "Google Cloud (GCP)",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "terraform": "Terraform",
    "git": "Git",
    "github": "Git",
    "gitlab": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "linux": "Linux",
    "bash": "Bash/Shell",
    "shell": "Bash/Shell",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "java": "Java",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "golang": "Go",
    "go": "Go",
    "rust": "Rust",
    "scala": "Scala",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring": "Spring Boot",
    "spring boot": "Spring Boot",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "llm": "LLMs / GenAI",
    "llms": "LLMs / GenAI",
    "generative ai": "LLMs / GenAI",
    "langchain": "LangChain",
    "etl": "ETL / Data Pipelines",
    "data visualization": "Data Visualization",
    "statistics": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
    "agile": "Agile / Scrum",
    "scrum": "Agile / Scrum",
    "jira": "Jira",
    "sap": "SAP",
    "salesforce": "Salesforce",
    "autocad": "AutoCAD",
    "civil 3d": "Civil 3D",
    "revit": "Revit",
    "microstation": "MicroStation",
    "staad": "STAAD.Pro",
    "staad.pro": "STAAD.Pro",
    "etabs": "ETABS",
    "bim": "BIM",
    "gis": "GIS",
    "arcgis": "ArcGIS",
    "primavera": "Primavera P6",
    "hec-ras": "HEC-RAS",
    "alteryx": "Alteryx",
    "sas": "SAS",
    "spss": "SPSS",
    "qlik": "Qlik",
    "qlikview": "Qlik",
    "databricks": "Databricks",
    "matplotlib": "Matplotlib",
    "seaborn": "Seaborn",
    "power query": "Power Query",
    "vba": "VBA",
    "google analytics": "Google Analytics",
    "metabase": "Metabase",
    "superset": "Apache Superset",
}

# Non-technical tag words from Arbeitnow that are job categories/modes rather than skills
NON_SKILL_TAGS = {
    "remote",
    "full-time",
    "full time",
    "part-time",
    "part time",
    "contract",
    "freelance",
    "internship",
    "entry level",
    "senior",
    "junior",
    "hybrid",
    "onsite",
    "on-site",
    "visa sponsorship",
    "english",
    "german",
    "business consulting",
    "consulting",
    "management consulting",
    "measurement & analytics",
    "tech & engineering",
    "data & analytics",
    "finance",
    "banking",
    "insurance",
    "management",
    "project management",
    "sales",
    "marketing",
    "operations",
    "human resources",
    "software development",
    "it",
    "asset",
    "fund management",
    "students",
}

_NON_ANALYST_FRAMEWORK_NOISE = {
    "Node.js",
    "Spring Boot",
    "C#",
    "React",
    "Angular",
    "FastAPI",
    "Django",
    "Flask",
    "Kubernetes",
    "Terraform",
    "Go",
    "Rust",
    "C++",
    "Java",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Map a skill string to a clean canonical display name."""
    cleaned = raw_skill.strip()
    lower = re.sub(r"\s+", " ", cleaned.lower())
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]
    return cleaned


def extract_skills_for_posting(posting: dict[str, Any], target_role: str = "") -> set[str]:
    """Extract unique canonical skills from a single posting (counted at most once per posting)."""
    found: set[str] = set()

    # 1. Inspect structured tags — only accept recognized skill aliases (never generic category tags)
    for tag in posting.get("tags") or []:
        tag_str = str(tag).strip()
        if not tag_str:
            continue
        tag_lower = re.sub(r"\s+", " ", tag_str.lower())
        if tag_lower in NON_SKILL_TAGS:
            continue
        if tag_lower in SKILL_ALIASES:
            found.add(SKILL_ALIASES[tag_lower])

    # 2. Scan title + description against known skill vocabulary using safe word boundaries
    text = f"{posting.get('job_title', '')}\n{posting.get('description', '')}".lower()
    for alias, canonical in SKILL_ALIASES.items():
        # Avoid false positives for single-letter "r" unless clearly written as R programming
        if alias == "r":
            if re.search(r"\b(?:r\s+programming|r\s*/\s*python|python\s*/\s*r|r\s+studio|rstudio)\b", text):
                found.add("R")
            continue
        if alias in {"go", "ml", "py", "js", "ts"}:
            # Require stronger contextual cue for short abbreviations
            if alias == "go" and re.search(r"\b(?:golang|go\s+language|go\s+developer)\b", text):
                found.add("Go")
            elif alias == "ml" and re.search(r"\b(?:ml|machine learning)\b", text):
                found.add("Machine Learning")
            continue

        escaped = re.escape(alias)
        if re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text):
            found.add(canonical)

    # 3. Role-specific noise suppression (e.g. strip app-dev frameworks from Data Analyst runs)
    role_lower = (target_role or "").strip().lower()
    if any(k in role_lower for k in ("data analyst", "bi analyst", "reporting analyst", "business intelligence analyst")):
        found -= _NON_ANALYST_FRAMEWORK_NOISE

    return found


def normalize_salary_to_annual(salary_info: dict[str, Any]) -> tuple[float, float, str] | None:
    """Normalize a salary dict to (annual_min, annual_max, currency).

    Converts monthly (x12) and hourly (x2080) figures to annual so periods are never mixed.
    """
    if not isinstance(salary_info, dict):
        return None
    min_val = salary_info.get("min")
    max_val = salary_info.get("max", min_val)
    currency = str(salary_info.get("currency") or "").upper().strip()
    period = str(salary_info.get("period") or "annual").lower().strip()

    if min_val is None or not currency:
        return None
    try:
        min_num = float(min_val)
        max_num = float(max_val if max_val is not None else min_num)
    except (TypeError, ValueError):
        return None

    if min_num <= 0 or max_num <= 0:
        return None
    if min_num > max_num:
        min_num, max_num = max_num, min_num

    multiplier = 1.0
    if period == "monthly":
        multiplier = 12.0
    elif period == "hourly":
        multiplier = 2080.0
    elif period not in {"annual", "yearly", "year"}:
        return None

    return (min_num * multiplier, max_num * multiplier, currency)


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a sorted non-empty list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * pct
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    weight = pos - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def analyse_demand_batch(
    postings: list[dict[str, Any]],
    reference_date: datetime | None = None,
    target_location: str = "",
) -> dict[str, Any]:
    """Compute demand metrics and location-scope breakdown for a batch of postings."""
    now = reference_date or datetime.now(timezone.utc)
    today = now.date()
    cutoff_7d = (now - timedelta(days=7)).date()
    cutoff_30d = (now - timedelta(days=30)).date()

    recent_7d = 0
    recent_30d = 0
    valid_date_count = 0
    missing_or_invalid_date_count = 0
    company_counts: Counter[str] = Counter()
    scope_counts: Counter[str] = Counter()

    for job in postings:
        company = str(job.get("company") or "Unknown Company").strip()
        if company:
            company_counts[company] += 1

        scope = job.get("match_scope")
        if scope not in {"exact_location", "remote", "global_fallback"}:
            scope = classify_location_scope(job, target_location) if target_location else "exact_location"
        scope_counts[scope] += 1

        date_str = str(job.get("posting_date") or "").strip()
        if date_str:
            try:
                post_date = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
                if post_date <= today:
                    valid_date_count += 1
                    if post_date >= cutoff_7d:
                        recent_7d += 1
                    if post_date >= cutoff_30d:
                        recent_30d += 1
                else:
                    missing_or_invalid_date_count += 1
            except ValueError:
                missing_or_invalid_date_count += 1
        else:
            missing_or_invalid_date_count += 1

    return {
        "count": len(postings),
        "recent_7d": recent_7d,
        "recent_30d": recent_30d,
        "valid_date_count": valid_date_count,
        "missing_or_invalid_date_count": missing_or_invalid_date_count,
        "company_counts": company_counts,
        "scope_counts": scope_counts,
    }


def analyse_compensation_batch(
    postings: list[dict[str, Any]], preferred_currency: str = "USD"
) -> dict[str, Any]:
    """Extract normalized annual salary samples from a batch of postings."""
    samples_by_currency: dict[str, list[tuple[float, float]]] = {}
    disclosed_count = 0

    for job in postings:
        sal = job.get("salary")
        norm = normalize_salary_to_annual(sal) if sal else None
        if norm is None:
            continue
        disclosed_count += 1
        ann_min, ann_max, curr = norm
        samples_by_currency.setdefault(curr, []).append((ann_min, ann_max))

    return {
        "disclosed_count": disclosed_count,
        "samples_by_currency": samples_by_currency,
        "preferred_currency": preferred_currency.upper(),
    }


def analyse_skills_batch(
    postings: list[dict[str, Any]], target_role: str = ""
) -> Counter[str]:
    """Count unique skills per posting for a batch."""
    counts: Counter[str] = Counter()
    for job in postings:
        for skill in extract_skills_for_posting(job, target_role=target_role):
            counts[skill] += 1
    return counts


def analyse_postings(
    postings: list[dict[str, Any]],
    preferred_currency: str = "USD",
    batch_size: int = ANALYSIS_BATCH_SIZE,
    reference_date: datetime | None = None,
    target_location: str = "",
    target_role: str = "",
) -> dict[str, Any]:
    """Analyse demand, compensation, and skills across genuinely relevant postings.

    When `target_role` is supplied, inspects each posting's title/description and
    excludes irrelevant postings before skill/demand calculation.
    When more than 200 postings are provided, processes postings in batches of `batch_size`
    and merges partial aggregates so large datasets never overwhelm a single pass or LLM call.
    """
    raw_count = len(postings)
    relevant_postings = (
        [job for job in postings if is_relevant_to_target_role(job, target_role)]
        if target_role
        else list(postings)
    )
    filtered_out_irrelevant = raw_count - len(relevant_postings)

    total = len(relevant_postings)
    use_batching = total > 200
    effective_batch_size = max(1, batch_size) if use_batching else max(1, total)

    batches = [
        relevant_postings[i : i + effective_batch_size]
        for i in range(0, total, effective_batch_size)
    ] if total > 0 else []

    total_recent_7d = 0
    total_recent_30d = 0
    total_valid_dates = 0
    total_invalid_dates = 0
    merged_companies: Counter[str] = Counter()
    merged_scopes: Counter[str] = Counter()
    merged_skills: Counter[str] = Counter()
    merged_disclosed = 0
    merged_samples_by_currency: dict[str, list[tuple[float, float]]] = {}

    for batch in batches:
        d_res = analyse_demand_batch(
            batch, reference_date=reference_date, target_location=target_location
        )
        total_recent_7d += d_res["recent_7d"]
        total_recent_30d += d_res["recent_30d"]
        total_valid_dates += d_res["valid_date_count"]
        total_invalid_dates += d_res["missing_or_invalid_date_count"]
        merged_companies.update(d_res["company_counts"])
        merged_scopes.update(d_res["scope_counts"])

        c_res = analyse_compensation_batch(batch, preferred_currency=preferred_currency)
        merged_disclosed += c_res["disclosed_count"]
        for curr, pairs in c_res["samples_by_currency"].items():
            merged_samples_by_currency.setdefault(curr, []).extend(pairs)

        s_res = analyse_skills_batch(batch, target_role=target_role)
        merged_skills.update(s_res)

    top_companies = [
        {"company": name, "count": count}
        for name, count in merged_companies.most_common(10)
    ]

    disclosure_rate = round((merged_disclosed / total) * 100, 1) if total > 0 else 0.0

    # Pick the currency with the most samples (preferring requested currency on ties)
    target_curr = preferred_currency.upper()
    selected_currency = None
    if merged_samples_by_currency:
        if target_curr in merged_samples_by_currency and len(merged_samples_by_currency[target_curr]) >= 2:
            selected_currency = target_curr
        else:
            selected_currency = max(
                merged_samples_by_currency.keys(),
                key=lambda c: (len(merged_samples_by_currency[c]), c == target_curr),
            )

    if selected_currency and len(merged_samples_by_currency[selected_currency]) >= 2:
        pairs = merged_samples_by_currency[selected_currency]
        lows = sorted(p[0] for p in pairs)
        highs = sorted(p[1] for p in pairs)
        midpoints = sorted((p[0] + p[1]) / 2.0 for p in pairs)

        min_s = round(min(lows), 2)
        max_s = round(max(highs), 2)
        med_s = round(statistics.median(midpoints), 2)
        p25_s = round(_percentile(midpoints, 0.25), 2)
        p75_s = round(_percentile(midpoints, 0.75), 2)

        excluded_currencies = {
            curr: len(vals)
            for curr, vals in merged_samples_by_currency.items()
            if curr != selected_currency
        }
        note_parts = [
            f"Normalized {len(pairs)} salary disclosures in {selected_currency} to annual equivalents."
        ]
        iqr_identical = (p25_s == med_s == p75_s) and (min_s < max_s)
        if iqr_identical:
            note_parts.append(
                "P25, median, and P75 are identical because the disclosed salary midpoints cluster "
                "at the same value while minimum and maximum reflect the widest range endpoints."
            )
        if excluded_currencies:
            other_str = ", ".join(f"{c} ({n})" for c, n in excluded_currencies.items())
            note_parts.append(f"Excluded non-comparable currency disclosures: {other_str}.")

        comp_summary = {
            "sufficient_data": True,
            "currency": selected_currency,
            "period": "annual",
            "disclosed_count": merged_disclosed,
            "currency_sample_count": len(pairs),
            "disclosure_rate_pct": disclosure_rate,
            "min_salary": min_s,
            "max_salary": max_s,
            "median_salary": med_s,
            "p25_salary": p25_s,
            "p75_salary": p75_s,
            "iqr_identical_to_median": iqr_identical,
            "excluded_other_currencies": excluded_currencies,
            "notes": " ".join(note_parts),
        }
    else:
        comp_summary = {
            "sufficient_data": False,
            "currency": selected_currency or target_curr,
            "period": "annual",
            "disclosed_count": merged_disclosed,
            "currency_sample_count": len(merged_samples_by_currency.get(selected_currency, [])) if selected_currency else 0,
            "disclosure_rate_pct": disclosure_rate,
            "min_salary": None,
            "max_salary": None,
            "median_salary": None,
            "p25_salary": None,
            "p75_salary": None,
            "iqr_identical_to_median": False,
            "excluded_other_currencies": {},
            "notes": "Insufficient salary data: fewer than 2 postings disclosed comparable salary figures.",
        }

    skills_list = [
        {"skill": skill, "count": count}
        for skill, count in merged_skills.most_common(25)
    ]

    exact_count = merged_scopes.get("exact_location", 0)
    remote_count = merged_scopes.get("remote", 0)
    global_count = merged_scopes.get("global_fallback", 0)
    zero_local_and_remote = bool(target_location) and (exact_count == 0 and remote_count == 0)

    return {
        "batches_processed": len(batches),
        "batched_mode": use_batching,
        "demand": {
            "total_postings": total,
            "filtered_out_irrelevant": filtered_out_irrelevant,
            "insufficient_data": (total < MIN_POSTINGS_THRESHOLD) or zero_local_and_remote,
            "location_breakdown": {
                "exact_location": exact_count,
                "remote": remote_count,
                "global_fallback": global_count,
            },
            "recent_7d": total_recent_7d,
            "recent_30d": total_recent_30d,
            "valid_date_count": total_valid_dates,
            "missing_or_invalid_date_count": total_invalid_dates,
            "top_companies": top_companies,
            "unique_companies": len(merged_companies),
        },
        "compensation": comp_summary,
        "skills": skills_list,
    }
