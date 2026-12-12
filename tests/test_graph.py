"""Unit and workflow tests for the LangGraph Talent Market Scout Agent."""

import sys
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langgraph.types import Command
from graph import _broaden_titles_for_role, build_graph, resolve_clarification_answers
from schemas import (
    ClarificationResolution,
    ClarityAssessment,
    HiringOutlook,
    Insight,
    LLMBriefSections,
    MarketBrief,
    Recommendations,
    SearchPlan,
    brief_to_markdown,
)
from tools import fetch_arbeitnow_jobs, is_relevant_to_target_role


class _StructuredWrapper:
    """Mock runnable returned by FakeScoutLLM.with_structured_output(schema)."""

    def __init__(self, schema, parent_llm=None):
        self.schema = schema
        self.parent_llm = parent_llm

    def invoke(self, messages):
        prompt = str(messages[0].content)
        if self.schema is ClarityAssessment:
            if "Role: Engineer" in prompt and "Location: Texas" in prompt:
                return ClarityAssessment(
                    is_clear=False,
                    reason="Role 'Engineer' and location 'Texas' are too broad.",
                    questions=[
                        "What type of engineer are you hiring (e.g., Software, Data, Mechanical)?",
                        "Which city in Texas or remote scope is intended?",
                    ],
                )
            return ClarityAssessment(
                is_clear=True,
                reason="Role and location are sufficiently specific.",
                questions=[],
            )
        if self.schema is ClarificationResolution:
            if self.parent_llm and self.parent_llm.clarification_override is not None:
                val = self.parent_llm.clarification_override
                if isinstance(val, Exception):
                    raise val
                return val
            return ClarificationResolution(
                role="Backend Software Engineer",
                location="Austin, Texas",
                seniority="Mid-level",
                work_mode="Hybrid",
            )
        if self.schema is SearchPlan:
            return SearchPlan(search_titles=["Data Analyst", "BI Analyst"])
        if self.schema is LLMBriefSections:
            if self.parent_llm and self.parent_llm.brief_title_override is not None:
                suggested_title = self.parent_llm.brief_title_override
            else:
                suggested_title = "Data Analyst"
            return LLMBriefSections(
                summary="Analysed market demand from retrieved postings. Hiring activity is concentrated in tech hubs.",
                insights=[
                    Insight(
                        finding="Python and SQL appear in most retrieved postings.",
                        confidence="Medium",
                        supporting_postings=2,
                    )
                ],
                recommendations=Recommendations(
                    suggested_job_title=suggested_title,
                    salary_band="$90,000 - $120,000",  # Deliberately test guardrail stripping when insufficient
                    top_skills=["SQL", "Python"],
                ),
                hiring_outlook=HiringOutlook(
                    status="Competitive",
                    explanation="Moderate posting volume with specialized skill expectations.",
                ),
            )
        raise ValueError(f"Unexpected schema: {self.schema}")


class _ToolsWrapper:
    """Mock runnable returned by FakeScoutLLM.bind_tools(tools)."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        # First turn emits a tool call; subsequent turn stops
        if any(getattr(m, "type", "") == "tool" for m in messages):
            return AIMessage(content="Finished fetching postings.")
        self.calls += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "fetch_arbeitnow_jobs",
                    "args": {"job_title": "Data Analyst", "location": "", "page": 1},
                    "id": f"call_mock_{self.calls}",
                    "type": "tool_call",
                }
            ],
        )


class FakeScoutLLM:
    """Deterministic mock LLM supporting structured output, tool binding, and plain invoke."""

    def __init__(self, clarification_override=None, invoke_response=None, brief_title_override=None):
        self.clarification_override = clarification_override
        self.invoke_response = invoke_response
        self.brief_title_override = brief_title_override

    def with_structured_output(self, schema):
        return _StructuredWrapper(schema, parent_llm=self)

    def bind_tools(self, tools):
        return _ToolsWrapper()

    def invoke(self, messages):
        if self.invoke_response is not None:
            return AIMessage(content=self.invoke_response)
        return AIMessage(
            content='{"role": "Backend Software Engineer", "location": "Austin, Texas", "seniority": "Mid-level", "work_mode": "Hybrid"}'
        )


def _make_fake_api_response(count: int, duplicate_first: bool = False):
    jobs = [
        {
            "slug": f"data-analyst-{i}",
            "company_name": f"Company {i % 3}",
            "title": "Data Analyst" if i % 2 == 0 else "Engineer",
            "description": "<p>Requires SQL, Python, and PostgreSQL.</p>",
            "remote": True,
            "url": f"https://www.arbeitnow.com/jobs/data-analyst-{i}",
            "tags": ["SQL", "Python", "Postgres"],
            "job_types": ["Full-time"],
            "location": "Remote",
            "created_at": 1797000000,
        }
        for i in range(count)
    ]
    if duplicate_first and jobs:
        jobs.append(dict(jobs[0]))

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": jobs, "links": {"next": None}}

    return _Resp()


def test_clear_request_skips_clarification_and_validates_brief():
    """Clear request should skip interrupt(), fetch via tool loop, and enforce salary guardrail."""
    graph = build_graph(llm=FakeScoutLLM())
    config = {"configurable": {"thread_id": "test-clear-1"}}

    with patch("tools.requests.get", return_value=_make_fake_api_response(count=24, duplicate_first=True)):
        result = graph.invoke(
            {
                "role": "Data Analyst",
                "location": "Hyderabad",
                "seniority": "Entry level",
                "work_mode": "Any",
            },
            config=config,
        )

    assert result["clarification_questions"] == []
    assert result["search_attempts"] == 1
    assert result["total_postings"] == 12  # 24 items, half match Data Analyst, plus 1 duplicate stripped
    brief = MarketBrief.model_validate(result["final_brief"])
    # Salary band must be stripped when compensation data is insufficient
    assert brief.recommendations.salary_band is None
    md = brief_to_markdown(brief)
    assert "# Talent Market Scout Brief: Data Analyst" in md
    assert "Insufficient salary data" in md


def test_ambiguous_request_interrupt_and_resume_same_thread():
    """Ambiguous request should pause with interrupt() and resume with Command(resume=...)."""
    graph = build_graph(llm=FakeScoutLLM())
    thread_id = "test-ambiguous-1"
    config = {"configurable": {"thread_id": thread_id}}

    with patch("tools.requests.get", return_value=_make_fake_api_response(count=15)):
        graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
        snapshot = graph.get_state(config)
        assert snapshot.tasks and snapshot.tasks[0].interrupts

        questions = snapshot.tasks[0].interrupts[0].value["questions"]
        assert 1 <= len(questions) <= 3

        answers = {
            questions[0]: "Backend Software Engineer",
            questions[1]: "Austin, Texas",
        }
        resumed = graph.invoke(Command(resume=answers), config=config)

    assert resumed["role"] == "Backend Software Engineer"
    assert resumed["location"] == "Austin, Texas"
    assert resumed["clarification_answers"] == answers
    brief = MarketBrief.model_validate(resumed["final_brief"])
    assert brief.run_notes.questions_asked == questions
    assert brief.run_notes.answers_received == answers


def test_retry_limit_stops_after_two_additional_retries():
    """When <10 postings are found repeatedly, agent retries at most twice (3 total attempts)."""
    graph = build_graph(llm=FakeScoutLLM())
    config = {"configurable": {"thread_id": "test-retry-cap"}}

    with patch("tools.requests.get", return_value=_make_fake_api_response(count=4)):
        result = graph.invoke(
            {
                "role": "Data Analyst",
                "location": "Hyderabad",
                "seniority": "Entry level",
                "work_mode": "Any",
            },
            config=config,
        )

    assert result["search_attempts"] == 3  # 1 initial + 2 retries max
    assert result["total_postings"] < 10
    brief = MarketBrief.model_validate(result["final_brief"])
    assert brief.run_notes.search_attempts == 3
    assert any("Low sample size" in note for note in brief.run_notes.assumptions_and_limitations)


def test_arbeitnow_tool_handles_timeout_and_http_errors():
    """Ensure fetch_arbeitnow_jobs handles network timeouts and bad responses cleanly."""
    with patch("tools.requests.get", side_effect=requests.exceptions.Timeout("timed out")):
        res = fetch_arbeitnow_jobs.invoke({"job_title": "Data Analyst", "location": "Berlin", "page": 1})
    assert res["jobs"] == []
    assert "timed out" in res["error"].lower()

    with patch("tools.requests.get", side_effect=requests.exceptions.ConnectionError("network down")):
        res2 = fetch_arbeitnow_jobs.invoke({"job_title": "Data Analyst", "location": "Berlin", "page": 1})
    assert res2["jobs"] == []
    assert "failed" in res2["error"].lower()


def test_ambiguous_engineer_to_civil_engineer_dallas_with_malformed_llm_response():
    """Regression test: malformed Gemini output must still extract & preserve Civil Engineer in Dallas, Texas."""
    malformed_llm = FakeScoutLLM(
        clarification_override=ValueError("Structured output failed"),
        invoke_response="Here is the JSON you requested: {role: Civil Engineer, malformed",
        brief_title_override="Dallas, Texas",  # Simulate LLM mistakenly putting location in suggested_job_title
    )
    graph = build_graph(llm=malformed_llm)
    config = {"configurable": {"thread_id": "test-civil-engineer-malformed"}}

    with patch("tools.requests.get", return_value=_make_fake_api_response(count=15)):
        graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
        snapshot = graph.get_state(config)
        assert snapshot.tasks and snapshot.tasks[0].interrupts

        questions = snapshot.tasks[0].interrupts[0].value["questions"]
        answers = {
            questions[0]: "Civil Engineer",
            questions[1]: "Dallas, Texas",
        }
        resumed = graph.invoke(Command(resume=answers), config=config)

    assert resumed["role"] == "Civil Engineer"
    assert resumed["location"] == "Dallas, Texas"
    assert resumed["clarification_answers"] == answers

    brief = MarketBrief.model_validate(resumed["final_brief"])
    assert brief.role == "Civil Engineer"
    assert brief.location == "Dallas, Texas"
    assert brief.recommendations.suggested_job_title == "Civil Engineer"
    assert brief.run_notes.answers_received == answers

    md = brief_to_markdown(brief)
    assert "# Talent Market Scout Brief: Civil Engineer" in md
    assert "**Location:** Dallas, Texas" in md


def test_role_preservation_rejects_location_or_seniority_from_llm():
    """Regression test: guardrails prevent location/seniority from overwriting clarified role."""
    corrupted_llm = FakeScoutLLM(
        clarification_override=ClarificationResolution(
            role="Dallas, Texas",  # Corrupted role (location instead of job role)
            location="Dallas, Texas",
            seniority="Senior",
            work_mode="On-site",
        )
    )
    answers_map = {
        "What type of engineer are you hiring?": "Civil Engineer",
        "Which city in Texas is intended for this engineer role?": "Dallas, Texas",
        "What seniority level are you targeting?": "Senior",
    }
    resolved, _ = resolve_clarification_answers(
        original_role="Engineer",
        original_location="Texas",
        original_seniority="Any",
        original_work_mode="Any",
        answers_map=answers_map,
        active_llm=corrupted_llm,
    )
    assert resolved.role == "Civil Engineer"
    assert resolved.location == "Dallas, Texas"
    assert resolved.seniority == "Senior"

    # Also verify pure seniority string is rejected as role
    seniority_corrupted_llm = FakeScoutLLM(
        clarification_override=ClarificationResolution(
            role="Senior",
            location="Dallas, Texas",
            seniority="Senior",
            work_mode="Any",
        )
    )
    resolved2, _ = resolve_clarification_answers(
        original_role="Engineer",
        original_location="Texas",
        original_seniority="Any",
        original_work_mode="Any",
        answers_map=answers_map,
        active_llm=seniority_corrupted_llm,
    )
    assert resolved2.role == "Civil Engineer"


def test_clarification_parses_multipart_fenced_json_fallback():
    """Verify robust JSON extraction handles Gemini list content blocks, code fences, and trailing commas."""
    multipart_llm = FakeScoutLLM(
        clarification_override=RuntimeError("Structured output unsupported"),
        invoke_response=[
            {
                "type": "text",
                "text": '```json\n{"role": "Civil Engineer", "location": "Dallas, Texas", "seniority": "Mid-level", "work_mode": "On-site",}\n```',
            }
        ],
    )
    answers_map = {
        "What type of engineer are you hiring?": "Civil Engineer",
        "Which city in Texas or remote scope is intended?": "Dallas, Texas",
    }
    resolved, errors = resolve_clarification_answers(
        original_role="Engineer",
        original_location="Texas",
        original_seniority="Any",
        original_work_mode="Any",
        answers_map=answers_map,
        active_llm=multipart_llm,
    )
    assert errors == []
    assert resolved.role == "Civil Engineer"
    assert resolved.location == "Dallas, Texas"
    assert resolved.seniority == "Mid-level"
    assert resolved.work_mode == "On-site"


def _make_mixed_civil_and_it_api_response(include_civil: bool = True):
    """Return a realistic mixed API response with Software/ML/Kubernetes engineers and optional Civil jobs."""
    jobs = [
        {
            "slug": "sr-software-engineer-k8s",
            "company_name": "CloudCorp",
            "title": "Senior Software Engineer (Kubernetes)",
            "description": "<p>Build distributed systems with Python, Kubernetes, Docker, AWS, and Terraform.</p>",
            "remote": True,
            "url": "https://www.arbeitnow.com/jobs/sr-software-engineer-k8s",
            "tags": ["Python", "Kubernetes", "Docker", "AWS"],
            "job_types": ["Full-time"],
            "location": "Berlin, Germany",
            "created_at": 1797000000,
        },
        {
            "slug": "ai-ml-engineer",
            "company_name": "AILabs",
            "title": "AI / Machine Learning Engineer",
            "description": "<p>Train deep learning models in PyTorch on AWS with Docker and Kubernetes.</p>",
            "remote": True,
            "url": "https://www.arbeitnow.com/jobs/ai-ml-engineer",
            "tags": ["Machine Learning", "Python", "AWS"],
            "job_types": ["Full-time"],
            "location": "Remote",
            "created_at": 1797000000,
        },
        {
            "slug": "devops-platform-engineer",
            "company_name": "InfraOps",
            "title": "DevOps / Platform Engineer",
            "description": "<p>Manage Kubernetes clusters, CI/CD, Docker, and cloud security.</p>",
            "remote": False,
            "url": "https://www.arbeitnow.com/jobs/devops-platform-engineer",
            "tags": ["Kubernetes", "Docker"],
            "job_types": ["Full-time"],
            "location": "Munich, Germany",
            "created_at": 1797000000,
        },
    ]
    if include_civil:
        jobs.extend(
            [
                {
                    "slug": "civil-engineer-dallas",
                    "company_name": "Lone Star Civil Group",
                    "title": "Civil Engineer",
                    "description": "<p>Design municipal stormwater drainage, grading, and site development using AutoCAD and Civil 3D.</p>",
                    "remote": False,
                    "url": "https://www.arbeitnow.com/jobs/civil-engineer-dallas",
                    "tags": ["AutoCAD", "Civil 3D"],
                    "job_types": ["Full-time"],
                    "location": "Dallas, Texas",
                    "created_at": 1797000000,
                },
                {
                    "slug": "structural-engineer-remote",
                    "company_name": "BridgeWorks",
                    "title": "Structural Engineer",
                    "description": "<p>Structural steel and concrete bridge design using AutoCAD and Revit.</p>",
                    "remote": True,
                    "url": "https://www.arbeitnow.com/jobs/structural-engineer-remote",
                    "tags": ["AutoCAD", "Revit"],
                    "job_types": ["Full-time"],
                    "location": "Remote",
                    "created_at": 1797000000,
                },
            ]
        )

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": jobs, "links": {"next": None}}

    return _Resp()


def test_civil_engineer_excludes_software_ai_devops_and_separates_locations():
    """Regression test: Civil Engineer must never match Software/ML/Kubernetes roles or mislabel global jobs as Dallas."""
    # Verify broadening never strips Civil Engineer down to bare "Engineer" or "Developer"
    assert "Engineer" not in _broaden_titles_for_role("Civil Engineer", 1)
    assert "Developer" not in _broaden_titles_for_role("Civil Engineer", 1)
    assert "Engineer" not in _broaden_titles_for_role("Civil Engineer", 2)

    # Verify unit relevance filter directly
    sw_job = {
        "job_title": "Senior Software Engineer",
        "tags": ["Python", "Kubernetes"],
        "description": "Cloud microservices with Docker, Kubernetes, and AWS.",
    }
    civil_job = {
        "job_title": "Civil Engineer",
        "tags": ["AutoCAD"],
        "description": "Site grading, stormwater drainage, and Civil 3D.",
    }
    assert is_relevant_to_target_role(sw_job, "Civil Engineer") is False
    assert is_relevant_to_target_role(civil_job, "Civil Engineer") is True

    class _CivilSearchLLM(FakeScoutLLM):
        def bind_tools(self, tools):
            class _GenericToolCaller:
                def invoke(self, messages):
                    if any(getattr(m, "type", "") == "tool" for m in messages):
                        return AIMessage(content="Done.")
                    # Even if LLM queries generic "Engineer" in global scope, node filter must enforce Civil Engineer
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "fetch_arbeitnow_jobs",
                                "args": {"job_title": "Engineer", "location": "", "page": 1},
                                "id": "call_civil_1",
                                "type": "tool_call",
                            }
                        ],
                    )
            return _GenericToolCaller()

    llm = _CivilSearchLLM(
        clarification_override=ClarificationResolution(
            role="Civil Engineer",
            location="Dallas, Texas",
            seniority="Mid-level",
            work_mode="On-site",
        ),
        brief_title_override="Civil Engineer",
    )
    graph = build_graph(llm=llm)
    config = {"configurable": {"thread_id": "test-civil-vs-it"}}

    with patch("tools.requests.get", return_value=_make_mixed_civil_and_it_api_response(include_civil=True)):
        graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
        snap = graph.get_state(config)
        qs = snap.tasks[0].interrupts[0].value["questions"]
        resumed = graph.invoke(
            Command(resume={qs[0]: "Civil Engineer", qs[1]: "Dallas, Texas"}),
            config=config,
        )

    assert resumed["total_postings"] == 2
    skill_names = {s["skill"] for s in resumed["analysis_results"]["skills"]}
    assert "AutoCAD" in skill_names
    assert not ({"Kubernetes", "Docker", "Machine Learning", "Python", "AWS"} & skill_names)

    loc_breakdown = resumed["analysis_results"]["demand"]["location_breakdown"]
    assert loc_breakdown["exact_location"] == 1
    assert loc_breakdown["remote"] == 1
    assert loc_breakdown["global_fallback"] == 0

    brief = MarketBrief.model_validate(resumed["final_brief"])
    md = brief_to_markdown(brief)
    assert "Exact Location (Dallas, Texas) Matches:** 1" in md
    assert "Remote Matches:** 1" in md


def test_civil_engineer_zero_relevant_postings_reports_insufficient_data():
    """Regression test: when API has only IT engineers and 0 Civil Engineers, report insufficient data (0)."""
    llm = FakeScoutLLM(
        clarification_override=ClarificationResolution(
            role="Civil Engineer",
            location="Dallas, Texas",
            seniority="Any",
            work_mode="Any",
        )
    )
    graph = build_graph(llm=llm)
    config = {"configurable": {"thread_id": "test-civil-zero-results"}}

    with patch("tools.requests.get", return_value=_make_mixed_civil_and_it_api_response(include_civil=False)):
        graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
        snap = graph.get_state(config)
        qs = snap.tasks[0].interrupts[0].value["questions"]
        resumed = graph.invoke(
            Command(resume={qs[0]: "Civil Engineer", qs[1]: "Dallas, Texas"}),
            config=config,
        )

    assert resumed["search_attempts"] == 3  # 1 initial + 2 retries
    assert resumed["total_postings"] == 0
    assert resumed["analysis_results"]["demand"]["insufficient_data"] is True

    brief = MarketBrief.model_validate(resumed["final_brief"])
    assert brief.role == "Civil Engineer"
    assert brief.location == "Dallas, Texas"
    assert brief.recommendations.top_skills == []
    assert brief.recommendations.salary_band is None
    assert "Insufficient data" in brief.summary
    assert brief.run_notes.postings_analysed == 0


def _make_capco_and_global_analyst_response(global_analyst_count: int = 1):
    """Build a realistic Arbeitnow-like payload mixing Capco consulting jobs and non-local Data Analysts."""
    jobs = []
    for i in range(14):
        jobs.append(
            {
                "slug": f"capco-consulting-{i}",
                "company_name": "capco",
                "title": "(Senior) Consultant* - Business Analyst Core Banking" if i % 2 == 0 else "Principal Consultant* - Project Manager Payments",
                "description": "<p>Banking transformation with data migration, Node.js, Spring Boot, and C#.</p>",
                "remote": False,
                "url": f"https://www.arbeitnow.com/jobs/capco-consulting-{i}",
                "tags": ["Business Consulting"],
                "job_types": ["Full-time"],
                "location": "",
                "created_at": 1797000000,
            }
        )
    for j in range(global_analyst_count):
        jobs.append(
            {
                "slug": f"snr-data-analyst-{j}",
                "company_name": "Whalar",
                "title": "Snr. Data Analyst",
                "description": "<p>Analyse campaign performance using SQL, Tableau, and Python.</p>",
                "remote": False,
                "url": f"https://www.arbeitnow.com/jobs/snr-data-analyst-{j}",
                "tags": ["Measurement & Analytics"],
                "job_types": ["Full-time"],
                "location": "London",
                "created_at": 1797000000,
            }
        )

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": jobs, "links": {"next": None}}

    return _Resp()


def test_data_analyst_hyderabad_excludes_capco_and_sets_insufficient_local_data():
    """Regression test: Entry-level Data Analyst in Hyderabad excludes Capco noise and marks Insufficient local data."""
    graph = build_graph(llm=FakeScoutLLM())
    config = {"configurable": {"thread_id": "test-da-hyd-capco"}}

    with patch("tools.requests.get", return_value=_make_capco_and_global_analyst_response(global_analyst_count=1)):
        result = graph.invoke(
            {
                "role": "Data Analyst",
                "location": "Hyderabad",
                "seniority": "Entry level",
                "work_mode": "Any",
            },
            config=config,
        )

    # Capco Business Consulting / Java / Spring Boot / Node.js / C# postings must be excluded
    assert result["total_postings"] == 1
    assert result["search_attempts"] == 3

    demand = result["analysis_results"]["demand"]
    assert demand["location_breakdown"]["exact_location"] == 0
    assert demand["location_breakdown"]["remote"] == 0
    assert demand["location_breakdown"]["global_fallback"] == 1

    skill_names = {s["skill"] for s in result["analysis_results"]["skills"]}
    assert "Business Consulting" not in skill_names
    assert not ({"Node.js", "Spring Boot", "C#"} & skill_names)

    brief = MarketBrief.model_validate(result["final_brief"])
    assert brief.hiring_outlook.status == "Insufficient local data"
    assert brief.recommendations.top_skills == []
    assert "Insufficient local evidence" in brief.summary

    md = brief_to_markdown(brief)
    assert "Exact Location (Hyderabad) Matches:** 0" in md
    assert "Global / Non-Local Fallback Matches:** 1" in md
    assert "**Status:** Insufficient local data" in md


def test_data_analyst_hyderabad_zero_local_and_remote_never_competitive_even_with_global_fallback():
    """Regression test: Even with >=10 global fallback postings, 0 local & 0 remote -> Insufficient local data."""
    graph = build_graph(llm=FakeScoutLLM())
    config = {"configurable": {"thread_id": "test-da-hyd-10-global"}}

    with patch("tools.requests.get", return_value=_make_capco_and_global_analyst_response(global_analyst_count=10)):
        result = graph.invoke(
            {
                "role": "Data Analyst",
                "location": "Hyderabad",
                "seniority": "Entry level",
                "work_mode": "Any",
            },
            config=config,
        )

    demand = result["analysis_results"]["demand"]
    assert demand["total_postings"] == 10
    assert demand["location_breakdown"]["exact_location"] == 0
    assert demand["location_breakdown"]["remote"] == 0
    assert demand["location_breakdown"]["global_fallback"] == 10

    brief = MarketBrief.model_validate(result["final_brief"])
    assert brief.hiring_outlook.status == "Insufficient local data"
    assert "0 exact local (Hyderabad) and 0 remote" in brief.hiring_outlook.explanation
