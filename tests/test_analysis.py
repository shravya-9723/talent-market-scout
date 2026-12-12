"""Unit tests for market analysis, skill merging, salary normalization, batching, and deduplication."""

from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis import analyse_postings, canonicalize_skill, extract_skills_for_posting
from tools import deduplicate_jobs, extract_salary_from_text


def test_skill_merging_and_single_count_per_posting():
    """Verify aliases like Postgres/PostgreSQL merge and each skill counts once per posting."""
    postings = [
        {
            "job_title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Berlin",
            "posting_date": "2026-12-10",
            "tags": ["postgres", "SQL", "Python"],
            "description": "Use PostgreSQL, postgres, SQL, and Python every day. Also PowerBI!",
            "salary": None,
        },
        {
            "job_title": "BI Analyst",
            "company": "Acme Corp",
            "location": "Berlin",
            "posting_date": "2026-12-01",
            "tags": ["PostgreSQL", "Power BI"],
            "description": "SQL and Tableau experience required.",
            "salary": None,
        },
    ]

    assert canonicalize_skill("postgres") == "PostgreSQL"
    assert canonicalize_skill("PostgreSQL") == "PostgreSQL"
    assert canonicalize_skill("PowerBI") == "Power BI"

    skills_p1 = extract_skills_for_posting(postings[0])
    assert "PostgreSQL" in skills_p1
    assert "SQL" in skills_p1
    assert "Power BI" in skills_p1

    result = analyse_postings(postings, reference_date=datetime(2026, 12, 12, tzinfo=timezone.utc))
    skills_map = {item["skill"]: item["count"] for item in result["skills"]}

    assert skills_map["PostgreSQL"] == 2
    assert skills_map["SQL"] == 2
    assert skills_map["Power BI"] == 2
    assert skills_map["Python"] == 1
    assert skills_map["Tableau"] == 1

    demand = result["demand"]
    assert demand["total_postings"] == 2
    assert demand["recent_7d"] == 1
    assert demand["recent_30d"] == 2
    assert demand["top_companies"][0] == {"company": "Acme Corp", "count": 2}


def test_salary_normalization_monthly_and_annual():
    """Verify monthly and annual salaries normalize to annual equivalents without mixing periods."""
    postings = [
        {
            "job_title": "Analyst A",
            "company": "Co A",
            "location": "Berlin",
            "posting_date": "2026-12-10",
            "tags": [],
            "description": "",
            "salary": {"min": 4000, "max": 5000, "currency": "EUR", "period": "monthly"},  # 48k-60k annual (mid 54k)
        },
        {
            "job_title": "Analyst B",
            "company": "Co B",
            "location": "Berlin",
            "posting_date": "2026-12-10",
            "tags": [],
            "description": "",
            "salary": {"min": 60000, "max": 80000, "currency": "EUR", "period": "annual"},  # mid 70k
        },
        {
            "job_title": "Analyst C",
            "company": "Co C",
            "location": "Berlin",
            "posting_date": "2026-12-10",
            "tags": [],
            "description": "",
            "salary": None,
        },
    ]

    result = analyse_postings(postings, preferred_currency="EUR")
    comp = result["compensation"]
    assert comp["sufficient_data"] is True
    assert comp["currency"] == "EUR"
    assert comp["disclosed_count"] == 2
    assert comp["disclosure_rate_pct"] == 66.7
    assert comp["min_salary"] == 48000.0
    assert comp["max_salary"] == 80000.0
    assert comp["median_salary"] == 62000.0


def test_insufficient_salary_data():
    """Ensure insufficient salary data is explicitly flagged rather than fabricated."""
    postings = [
        {
            "job_title": "Data Analyst",
            "company": "Co A",
            "location": "Hyderabad",
            "posting_date": "2026-12-11",
            "tags": ["SQL"],
            "description": "Competitive compensation.",
            "salary": None,
        }
    ]
    result = analyse_postings(postings, preferred_currency="INR")
    comp = result["compensation"]
    assert comp["sufficient_data"] is False
    assert comp["disclosed_count"] == 0
    assert comp["min_salary"] is None
    assert "Insufficient salary data" in comp["notes"]


def test_batched_analysis_over_200_postings():
    """Verify >200 postings are processed in batches and merged accurately."""
    postings = [
        {
            "job_title": f"Data Analyst {i}",
            "company": f"Company {i % 5}",
            "location": "Remote",
            "posting_date": "2026-12-10",
            "tags": ["Python", "SQL"],
            "description": "Looking for SQL and Python skills.",
            "salary": None,
        }
        for i in range(250)
    ]

    result = analyse_postings(postings, batch_size=50, reference_date=datetime(2026, 12, 12, tzinfo=timezone.utc))
    assert result["batched_mode"] is True
    assert result["batches_processed"] == 5
    assert result["demand"]["total_postings"] == 250
    skills_map = {item["skill"]: item["count"] for item in result["skills"]}
    assert skills_map["Python"] == 250
    assert skills_map["SQL"] == 250


def test_deduplicate_jobs_and_salary_text_parser():
    """Verify URL normalization deduplication and conservative salary text extraction."""
    jobs = [
        {"job_title": "Data Analyst", "company": "A", "location": "Remote", "job_url": "https://example.com/job/1/"},
        {"job_title": "Data Analyst", "company": "A", "location": "Remote", "job_url": "https://example.com/job/1?utm=src"},
        {"job_title": "Data Analyst", "company": "B", "location": "Berlin", "job_url": ""},
        {"job_title": "Data Analyst", "company": "B", "location": "Berlin", "job_url": ""},
    ]
    deduped = deduplicate_jobs(jobs)
    assert len(deduped) == 2

    assert extract_salary_from_text("We raised $10M in funding!") is None
    parsed = extract_salary_from_text("Compensation: €60,000 - €75,000 / year plus benefits.")
    assert parsed is not None
    assert parsed["currency"] == "EUR"
    assert parsed["min"] == 60000.0
    assert parsed["max"] == 75000.0
    assert parsed["period"] == "annual"

    shorthand = extract_salary_from_text("Salary: $80 - $100k per year")
    assert shorthand is not None
    assert shorthand["min"] == 80000.0
    assert shorthand["max"] == 100000.0


def test_location_scope_breakdown_separates_exact_remote_and_global():
    """Verify exact-location, remote, and global fallback postings are counted separately."""
    postings = [
        {
            "job_title": "Civil Engineer",
            "company": "Texas Infra",
            "location": "Dallas, TX",
            "remote": False,
            "posting_date": "2026-12-10",
            "tags": ["AutoCAD"],
            "description": "Civil 3D drainage design.",
            "salary": None,
        },
        {
            "job_title": "Structural Engineer",
            "company": "Remote Design",
            "location": "Remote",
            "remote": True,
            "posting_date": "2026-12-10",
            "tags": ["Revit"],
            "description": "Remote structural design.",
            "salary": None,
        },
        {
            "job_title": "Civil Engineer",
            "company": "Berlin Bau GmbH",
            "location": "Berlin, Germany",
            "remote": False,
            "posting_date": "2026-12-10",
            "tags": ["AutoCAD"],
            "description": "Site development.",
            "salary": None,
        },
    ]
    res = analyse_postings(postings, target_location="Dallas, Texas")
    breakdown = res["demand"]["location_breakdown"]
    assert breakdown["exact_location"] == 1
    assert breakdown["remote"] == 1
    assert breakdown["global_fallback"] == 1
    assert res["demand"]["insufficient_data"] is True


def test_salary_quartiles_identical_median_iqr_explanation():
    """Verify why median and IQR can be identical when min and max differ significantly."""
    postings = [
        {
            "job_title": "Role 1",
            "company": "A",
            "location": "Dallas, TX",
            "posting_date": "2026-12-10",
            "tags": [],
            "description": "",
            "salary": {"min": 40000, "max": 100000, "currency": "USD", "period": "annual"},  # midpoint 70k
        },
        {
            "job_title": "Role 2",
            "company": "B",
            "location": "Dallas, TX",
            "posting_date": "2026-12-10",
            "tags": [],
            "description": "",
            "salary": {"min": 50000, "max": 90000, "currency": "USD", "period": "annual"},  # midpoint 70k
        },
        {
            "job_title": "Role 3",
            "company": "C",
            "location": "Berlin",
            "posting_date": "2026-12-10",
            "tags": [],
            "description": "",
            "salary": {"min": 60000, "max": 80000, "currency": "EUR", "period": "annual"},  # excluded diff currency
        },
    ]
    res = analyse_postings(postings, preferred_currency="USD")
    comp = res["compensation"]
    assert comp["sufficient_data"] is True
    assert comp["currency"] == "USD"
    assert comp["min_salary"] == 40000.0
    assert comp["max_salary"] == 100000.0
    assert comp["p25_salary"] == 70000.0
    assert comp["median_salary"] == 70000.0
    assert comp["p75_salary"] == 70000.0
    assert comp["iqr_identical_to_median"] is True
    assert comp["excluded_other_currencies"] == {"EUR": 1}
    assert "midpoints cluster" in comp["notes"]


def test_data_analyst_excludes_business_consulting_and_app_dev_noise():
    """Verify Capco consulting/app-dev postings and generic category tags are excluded for Data Analyst."""
    postings = [
        {
            "job_title": "(Senior) Consultant* - Business Analyst Core Banking",
            "company": "capco",
            "location": "Not specified",
            "remote": False,
            "posting_date": "2026-12-10",
            "tags": ["Business Consulting"],
            "description": "Core banking data migration with Spring Boot, Node.js, and C#.",
            "salary": None,
        },
        {
            "job_title": "Principal Consultant* - Project Manager Credit and Capital Management",
            "company": "capco",
            "location": "Not specified",
            "remote": False,
            "posting_date": "2026-12-10",
            "tags": ["Business Consulting"],
            "description": "Project management across enterprise data programs.",
            "salary": None,
        },
        {
            "job_title": "Data Analyst",
            "company": "AnalyticsCo",
            "location": "Berlin",
            "remote": False,
            "posting_date": "2026-12-10",
            "tags": ["Business Consulting", "SQL", "Python"],
            "description": "Build dashboards in Power BI and Excel using SQL and Python; coordinate with Node.js and Spring Boot teams.",
            "salary": None,
        },
    ]

    res = analyse_postings(postings, target_location="Hyderabad", target_role="Data Analyst")
    assert res["demand"]["total_postings"] == 1
    assert res["demand"]["filtered_out_irrelevant"] == 2
    skill_names = {s["skill"] for s in res["skills"]}
    assert {"SQL", "Python", "Power BI", "Excel"} <= skill_names
    assert "Business Consulting" not in skill_names
    assert not ({"Node.js", "Spring Boot", "C#"} & skill_names)


def test_recent_activity_counts_only_valid_dates():
    """Verify missing, invalid, and future posting dates are never counted as recent activity."""
    postings = [
        {"job_title": "Data Analyst", "company": "A", "location": "Remote", "posting_date": "2026-12-10", "tags": [], "description": "SQL", "salary": None},
        {"job_title": "Data Analyst", "company": "B", "location": "Remote", "posting_date": "2026-11-25", "tags": [], "description": "SQL", "salary": None},
        {"job_title": "Data Analyst", "company": "C", "location": "Remote", "posting_date": "2026-09-01", "tags": [], "description": "SQL", "salary": None},
        {"job_title": "Data Analyst", "company": "D", "location": "Remote", "posting_date": "", "tags": [], "description": "SQL", "salary": None},
        {"job_title": "Data Analyst", "company": "E", "location": "Remote", "posting_date": "not-a-date", "tags": [], "description": "SQL", "salary": None},
        {"job_title": "Data Analyst", "company": "F", "location": "Remote", "posting_date": "2027-01-15", "tags": [], "description": "SQL", "salary": None},
    ]
    res = analyse_postings(postings, reference_date=datetime(2026, 12, 12, tzinfo=timezone.utc))
    demand = res["demand"]
    assert demand["recent_7d"] == 1
    assert demand["recent_30d"] == 2
    assert demand["valid_date_count"] == 3
    assert demand["missing_or_invalid_date_count"] == 3
