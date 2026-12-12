"""LangGraph StateGraph workflow for the Joveo Talent Market Scout Agent."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from analysis import analyse_postings
from config import (
    MAX_SEARCH_RETRIES,
    MIN_POSTINGS_THRESHOLD,
    TARGET_POSTINGS,
    get_llm,
)
from schemas import (
    ClarificationResolution,
    ClarityAssessment,
    HiringOutlook,
    Insight,
    LLMBriefSections,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
    brief_to_markdown,
)
from state import ScoutState
from tools import (
    classify_location_scope,
    deduplicate_jobs,
    fetch_arbeitnow_jobs,
    is_relevant_to_target_role,
)

GENERIC_ROLES = {
    "engineer",
    "developer",
    "analyst",
    "manager",
    "designer",
    "consultant",
    "specialist",
    "architect",
    "lead",
    "intern",
    "associate",
}

BROAD_REGIONS = {
    "texas",
    "california",
    "new york",
    "florida",
    "india",
    "usa",
    "us",
    "united states",
    "europe",
    "germany",
    "uk",
    "united kingdom",
    "canada",
}


def _default_currency_for_location(location: str) -> str:
    loc = (location or "").lower()
    if any(k in loc for k in ["india", "hyderabad", "bangalore", "bengaluru", "mumbai", "delhi", "pune"]):
        return "INR"
    if any(k in loc for k in ["uk", "united kingdom", "london", "manchester"]):
        return "GBP"
    if any(k in loc for k in ["germany", "berlin", "munich", "france", "netherlands", "europe", "eu"]):
        return "EUR"
    return "USD"


def _heuristic_clarity_check(state: ScoutState) -> ClarityAssessment:
    """Deterministic fallback check for clearly ambiguous role/location inputs."""
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    role_lower = role.lower()
    loc_lower = location.lower()

    questions: list[str] = []
    reasons: list[str] = []

    if not role or role_lower in GENERIC_ROLES:
        reasons.append(f"role '{role or 'unspecified'}' is too broad")
        questions.append(
            f"What specific type of {role or 'role'} are you hiring for "
            "(e.g., Software Engineer, Data Engineer, Mechanical Engineer, DevOps Engineer)?"
        )

    if not location or loc_lower in BROAD_REGIONS:
        reasons.append(f"location '{location or 'unspecified'}' covers a wide geography")
        questions.append(
            f"Which city/metro area or geographic scope within {location or 'your target region'} "
            "should we focus on (and is Remote or Hybrid acceptable)?"
        )

    if not (state.get("seniority") or "").strip() or state.get("seniority", "").lower() == "unspecified":
        if questions:
            questions.append("What seniority level are you targeting (e.g., Entry level, Mid-level, Senior)?")

    if questions:
        return ClarityAssessment(
            is_clear=False,
            reason="; ".join(reasons),
            questions=questions[:3],
        )

    return ClarityAssessment(
        is_clear=True,
        reason="Role and location are specific enough to run job market search.",
        questions=[],
    )


def _broaden_location_for_retry(location: str, retry_index: int) -> str:
    """Expand location progressively on retries to recover sparse job results."""
    loc = (location or "").strip()
    loc_lower = loc.lower()
    if retry_index == 1:
        if loc_lower in {"hyderabad", "bangalore", "bengaluru", "mumbai", "pune", "delhi"}:
            return "Remote"
        if loc_lower in {"austin", "dallas", "houston", "texas"}:
            return "Remote"
        return "Remote"
    # Retry 2: search across all locations (global/remote)
    return ""


def _broaden_titles_for_role(role: str, retry_index: int) -> list[str]:
    """Generate domain-preserving job title variations for retry attempts.

    Never strips a specialized role (e.g., 'Civil Engineer') down to generic
    'Engineer' or 'Developer', which would pull in unrelated IT postings.
    """
    clean = (role or "").strip()
    lower = clean.lower()

    if "civil" in lower:
        if retry_index == 1:
            return ["Civil Engineer", "Structural Engineer", "Geotechnical Engineer", "Site Engineer"]
        return ["Civil Engineer", "Transportation Engineer", "Construction Engineer", "Civil"]

    if "mechanical" in lower:
        if retry_index == 1:
            return ["Mechanical Engineer", "HVAC Engineer", "Manufacturing Engineer"]
        return ["Mechanical Engineer", "CAD Engineer", "Mechanical"]

    if "electrical" in lower:
        if retry_index == 1:
            return ["Electrical Engineer", "Power Systems Engineer", "Controls Engineer"]
        return ["Electrical Engineer", "Automation Engineer", "Electrical"]

    if "data analyst" in lower:
        if retry_index == 1:
            return ["Data Analyst", "Business Intelligence Analyst", "Reporting Analyst"]
        return ["Data Analyst", "BI Analyst", "Product Analyst"]

    if "software" in lower or "backend" in lower or "developer" in lower:
        if retry_index == 1:
            return [clean, "Software Engineer", "Backend Engineer", "Backend Developer"]
        return [clean, "Software Developer", "Full Stack Engineer"]

    # Keep the full qualified role intact rather than stripping to a generic noun
    return [clean] if clean else ["Target Role"]


def _filter_and_tag_jobs(
    jobs: list[dict[str, Any]],
    target_role: str,
    target_location: str,
) -> list[dict[str, Any]]:
    """Enforce target-role relevance and tag each posting with its location match scope."""
    tagged: list[dict[str, Any]] = []
    for job in jobs:
        if not is_relevant_to_target_role(job, target_role):
            continue
        tagged_job = dict(job)
        tagged_job["match_scope"] = classify_location_scope(tagged_job, target_location)
        tagged.append(tagged_job)
    return tagged


_SENIORITY_LABELS = {
    "any",
    "unspecified",
    "entry",
    "entry level",
    "entry-level",
    "junior",
    "jr",
    "mid",
    "mid level",
    "mid-level",
    "intermediate",
    "senior",
    "sr",
    "staff",
    "principal",
    "lead",
}

_WORK_MODE_LABELS = {"any", "remote", "hybrid", "on-site", "onsite", "in-person", "in person"}

_ROLE_NOUN_HINTS = {
    "engineer",
    "analyst",
    "developer",
    "manager",
    "scientist",
    "designer",
    "architect",
    "specialist",
    "consultant",
    "intern",
    "director",
    "coordinator",
    "technician",
    "administrator",
    "recruiter",
    "officer",
    "nurse",
    "accountant",
}


def _extract_message_text(content: Any) -> str:
    """Extract plain text from string or multi-part LLM message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from raw or markdown-fenced LLM output."""
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None

    candidate = cleaned[start : end + 1]
    # Repair trailing commas before closing braces/brackets
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _looks_like_seniority(value: str) -> bool:
    return value.strip().lower() in _SENIORITY_LABELS


def _looks_like_work_mode(value: str) -> bool:
    return value.strip().lower() in _WORK_MODE_LABELS


def _looks_like_location_only(value: str, known_location: str = "") -> bool:
    """Return True if value appears to be a geographic location rather than a job title."""
    cleaned = value.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    if known_location and lower == known_location.strip().lower():
        return True
    if lower in BROAD_REGIONS or lower in _WORK_MODE_LABELS:
        return True
    # Pattern like "Dallas, Texas" without any job role noun
    has_role_noun = any(re.search(rf"\b{noun}\b", lower) for noun in _ROLE_NOUN_HINTS)
    if "," in cleaned and not has_role_noun:
        return True
    return False


def _classify_question_field(question: str) -> str | None:
    """Classify a clarification question into 'role', 'location', 'seniority', or 'work_mode'."""
    ql = question.lower()
    if any(w in ql for w in ["what type of", "which type of", "kind of", "specialization", "discipline", "specific role", "job title"]):
        return "role"
    if any(w in ql for w in ["location", "city", "metro", "geographic", "where", "state", "country", "region", "scope"]):
        return "location"
    if any(w in ql for w in ["seniority", "experience level", "years of experience", "junior or senior"]):
        return "seniority"
    if any(w in ql for w in ["work mode", "remote or hybrid", "onsite", "on-site"]):
        return "work_mode"
    if any(w in ql for w in ["role", "engineer", "position"]):
        return "role"
    return None


def resolve_clarification_answers(
    original_role: str,
    original_location: str,
    original_seniority: str,
    original_work_mode: str,
    answers_map: dict[str, str],
    active_llm: Any,
) -> tuple[ClarificationResolution, list[str]]:
    """Parse clarification answers using Pydantic structured output + role-preserving guards."""
    errors: list[str] = []

    # Step 1: Extract direct field hints from question-answer pairs
    direct_role = ""
    direct_location = ""
    direct_seniority = ""
    direct_work_mode = ""

    for q, raw_ans in answers_map.items():
        ans = str(raw_ans or "").strip()
        if not ans:
            continue
        field = _classify_question_field(q)
        if field == "role" and not _looks_like_seniority(ans) and not _looks_like_location_only(ans):
            direct_role = ans
        elif field == "location":
            direct_location = ans
        elif field == "seniority":
            direct_seniority = ans
        elif field == "work_mode":
            direct_work_mode = ans

    deterministic_role = direct_role or original_role
    deterministic_location = direct_location or original_location
    deterministic_seniority = direct_seniority or original_seniority or "Any"
    deterministic_work_mode = direct_work_mode or original_work_mode or "Any"

    qa_text = "\n".join(f"Q: {q}\nA: {a}" for q, a in answers_map.items())
    refine_prompt = (
        "Update the hiring parameters based strictly on the user's clarification answers.\n"
        f"Original role: {original_role}\n"
        f"Original location: {original_location}\n"
        f"Original seniority: {original_seniority}\n"
        f"Original work_mode: {original_work_mode}\n\n"
        f"Clarification Q&A:\n{qa_text}\n\n"
        "Rules:\n"
        "- role must be ONLY the job title/specialization (e.g. 'Civil Engineer'). NEVER put a city, state, or seniority in role.\n"
        "- location must be ONLY the geographic location (e.g. 'Dallas, Texas') or 'Remote'.\n"
        "- Return JSON with keys: role, location, seniority, work_mode."
    )

    resolved: ClarificationResolution | None = None

    # Step 2: Primary path — Pydantic structured output
    try:
        structured = active_llm.with_structured_output(ClarificationResolution)
        raw_res = structured.invoke([HumanMessage(content=refine_prompt)])
        resolved = (
            raw_res
            if isinstance(raw_res, ClarificationResolution)
            else ClarificationResolution.model_validate(raw_res)
        )
    except Exception as structured_exc:
        # Step 3: Secondary path — plain invoke + robust JSON extraction + Pydantic validation
        try:
            msg = active_llm.invoke([HumanMessage(content=refine_prompt)])
            parsed_dict = _parse_json_object(_extract_message_text(getattr(msg, "content", msg)))
            if parsed_dict is None:
                raise ValueError("Malformed or missing JSON object in clarification response.")
            resolved = ClarificationResolution.model_validate(parsed_dict)
        except Exception as json_exc:
            errors.append(
                f"Clarification parsing fallback used (structured: {structured_exc}; json: {json_exc})"
            )
            resolved = ClarificationResolution(
                role=deterministic_role or "Target Role",
                location=deterministic_location,
                seniority=deterministic_seniority,
                work_mode=deterministic_work_mode,
            )

    # Step 4: Role & Location Preservation Guardrails
    candidate_role = (resolved.role or "").strip()
    candidate_location = (resolved.location or "").strip() or deterministic_location

    role_invalid = (
        not candidate_role
        or (candidate_location and candidate_role.lower() == candidate_location.lower())
        or _looks_like_seniority(candidate_role)
        or _looks_like_work_mode(candidate_role)
        or _looks_like_location_only(candidate_role, candidate_location or deterministic_location)
    )
    if role_invalid:
        candidate_role = deterministic_role
    elif direct_role and candidate_role.lower() in GENERIC_ROLES and direct_role.lower() not in GENERIC_ROLES:
        # Preserve specific clarified role if LLM accidentally reverted to generic role (e.g. "Engineer")
        candidate_role = direct_role

    if (
        not candidate_location
        or (candidate_role and candidate_location.lower() == candidate_role.lower())
        or _looks_like_seniority(candidate_location)
    ):
        candidate_location = deterministic_location
    elif direct_location and candidate_location.lower() in BROAD_REGIONS and direct_location.lower() not in BROAD_REGIONS:
        candidate_location = direct_location

    candidate_seniority = (resolved.seniority or "").strip() or deterministic_seniority
    candidate_work_mode = (resolved.work_mode or "").strip() or deterministic_work_mode

    final_resolution = ClarificationResolution(
        role=candidate_role or original_role,
        location=candidate_location,
        seniority=candidate_seniority,
        work_mode=candidate_work_mode,
    )
    return final_resolution, errors


def build_graph(llm: Any | None = None, checkpointer: Any | None = None):
    """Build and compile the LangGraph StateGraph for the Talent Market Scout Agent."""
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    def _resolve_llm():
        return llm if llm is not None else get_llm(temperature=0.2)

    # 1. intake_request
    def intake_request(state: ScoutState) -> dict[str, Any]:
        """Normalize incoming hiring request fields and initialize tracking counters."""
        role = (state.get("role") or "").strip()
        location = (state.get("location") or "").strip()
        seniority = (state.get("seniority") or "Any").strip() or "Any"
        work_mode = (state.get("work_mode") or "Any").strip() or "Any"
        currency = (state.get("currency") or "").strip().upper() or _default_currency_for_location(location)

        return {
            "role": role,
            "location": location,
            "seniority": seniority,
            "work_mode": work_mode,
            "currency": currency,
            "clarification_questions": state.get("clarification_questions") or [],
            "clarification_answers": state.get("clarification_answers") or {},
            "search_titles": state.get("search_titles") or [],
            "search_attempts": state.get("search_attempts") or 0,
            "job_postings": state.get("job_postings") or [],
            "total_postings": state.get("total_postings") or 0,
            "analysis_results": state.get("analysis_results") or {},
            "final_brief": state.get("final_brief") or {},
            "search_history": state.get("search_history") or [],
            "errors": state.get("errors") or [],
        }

    # 2. check_clarity
    def check_clarity(state: ScoutState) -> dict[str, Any]:
        """Determine whether the hiring request is clear or needs human clarification."""
        heuristic = _heuristic_clarity_check(state)
        errors = list(state.get("errors") or [])

        # If deterministic guardrails detect a clearly underspecified role/location,
        # still ask Gemini to refine the 1-3 clarification questions naturally.
        active_llm = _resolve_llm()
        prompt = (
            "Evaluate whether this hiring request is specific enough to search a job board.\n"
            f"- Role: {state.get('role') or 'Not specified'}\n"
            f"- Location: {state.get('location') or 'Not specified'}\n"
            f"- Seniority: {state.get('seniority') or 'Any'}\n"
            f"- Work mode: {state.get('work_mode') or 'Any'}\n\n"
            "Rules:\n"
            "1. If the role is specific (e.g., 'Data Analyst', 'Backend Software Engineer') AND the "
            "location is a specific city (e.g., 'Hyderabad') or 'Remote', mark is_clear=True.\n"
            "2. If the role is overly generic (e.g., just 'Engineer', 'Analyst', 'Manager') OR the "
            "location is missing or a large state/country without a city or work mode (e.g., 'Texas'), "
            "mark is_clear=False and write 1 to 3 concise, relevant clarification questions."
        )
        try:
            structured_llm = active_llm.with_structured_output(ClarityAssessment)
            assessment = structured_llm.invoke([HumanMessage(content=prompt)])
            if not isinstance(assessment, ClarityAssessment):
                assessment = ClarityAssessment.model_validate(assessment)
        except Exception as exc:
            errors.append(f"Clarity LLM call fell back to deterministic check: {exc}")
            assessment = heuristic

        # Enforce guardrail: never skip clarification if role/location is obviously underspecified
        if not heuristic.is_clear and assessment.is_clear:
            assessment = heuristic

        questions = assessment.questions[:3] if not assessment.is_clear else []
        if not assessment.is_clear and not questions:
            questions = heuristic.questions[:3]

        return {
            "is_clear": assessment.is_clear,
            "clarity_reason": assessment.reason,
            "clarification_questions": questions,
            "errors": errors,
        }

    def route_after_clarity(state: ScoutState) -> str:
        """Conditional edge: pause for clarification only if the request is ambiguous."""
        return "plan_search" if state.get("is_clear") else "clarify_request"

    # 3. clarify_request
    def clarify_request(state: ScoutState) -> dict[str, Any]:
        """Pause graph execution using LangGraph interrupt() and process resumed answers."""
        questions = state.get("clarification_questions") or [
            "What specific role specialization are you hiring for?",
            "Which city or remote geographic scope should we target?",
        ]

        # LangGraph pauses here and persists state via MemorySaver until Command(resume=...)
        resume_payload = interrupt(
            {
                "questions": questions,
                "reason": state.get("clarity_reason", "Additional hiring details needed."),
                "current_request": {
                    "role": state.get("role", ""),
                    "location": state.get("location", ""),
                    "seniority": state.get("seniority", "Any"),
                    "work_mode": state.get("work_mode", "Any"),
                },
            }
        )

        # Normalize resumed answers into dict[question, answer]
        answers_map: dict[str, str] = {}
        if isinstance(resume_payload, dict):
            for idx, q in enumerate(questions):
                if q in resume_payload:
                    answers_map[q] = str(resume_payload[q]).strip()
                elif str(idx) in resume_payload:
                    answers_map[q] = str(resume_payload[str(idx)]).strip()
                else:
                    # Also accept arbitrary keys if caller passed {"role": ..., "location": ...}
                    pass
            if not answers_map:
                for k, v in resume_payload.items():
                    answers_map[str(k)] = str(v).strip()
        elif isinstance(resume_payload, list):
            for q, ans in zip(questions, resume_payload):
                answers_map[q] = str(ans).strip()
        else:
            answers_map[questions[0]] = str(resume_payload).strip()

        # Apply user answers using Pydantic structured output + role-preserving guards
        original_role = state.get("role", "")
        original_location = state.get("location", "")
        original_seniority = state.get("seniority", "Any")
        original_work_mode = state.get("work_mode", "Any")
        errors = list(state.get("errors") or [])

        active_llm = _resolve_llm()
        resolved, parse_errors = resolve_clarification_answers(
            original_role=original_role,
            original_location=original_location,
            original_seniority=original_seniority,
            original_work_mode=original_work_mode,
            answers_map=answers_map,
            active_llm=active_llm,
        )
        errors.extend(parse_errors)

        return {
            "role": resolved.role,
            "location": resolved.location,
            "seniority": resolved.seniority,
            "work_mode": resolved.work_mode,
            "currency": _default_currency_for_location(resolved.location),
            "clarification_answers": answers_map,
            "is_clear": True,
            "errors": errors,
        }

    # 4. plan_search
    def plan_search(state: ScoutState) -> dict[str, Any]:
        """Plan or broaden job title search queries based on retry count."""
        attempts = state.get("search_attempts", 0)
        role = state.get("role", "")
        seniority = state.get("seniority", "Any")
        errors = list(state.get("errors") or [])

        if attempts > 0:
            # We are retrying after finding fewer than 10 postings -> broaden search
            titles = _broaden_titles_for_role(role, retry_index=attempts)
            return {
                "search_titles": titles,
                "errors": errors,
            }

        active_llm = _resolve_llm()
        prompt = (
            "Generate 2 to 3 realistic job title search queries for the Arbeitnow job board.\n"
            f"Target role: {role}\n"
            f"Seniority: {seniority}\n"
            f"Location: {state.get('location', '')}\n"
            "Keep titles concise (1-3 words) so keyword matching works well."
        )
        try:
            planner = active_llm.with_structured_output(SearchPlan)
            plan = planner.invoke([HumanMessage(content=prompt)])
            if not isinstance(plan, SearchPlan):
                plan = SearchPlan.model_validate(plan)
            loc_str = state.get("location", "")
            role_is_specific = role.lower() not in GENERIC_ROLES
            titles = [
                t.strip()
                for t in plan.search_titles
                if t.strip()
                and not _looks_like_seniority(t)
                and not _looks_like_work_mode(t)
                and not _looks_like_location_only(t, loc_str)
                and not (role_is_specific and t.strip().lower() in GENERIC_ROLES)
                and is_relevant_to_target_role({"job_title": t.strip(), "tags": [], "description": t.strip()}, role)
            ][:4]
        except Exception as exc:
            errors.append(f"Search planning fell back to default title: {exc}")
            titles = [role] if role else ["Software Engineer"]

        if role and role not in titles:
            titles.insert(0, role)
        if not titles:
            titles = [role] if role else ["Software Engineer"]

        return {
            "search_titles": titles[:4],
            "errors": errors,
        }

    # 5. fetch_jobs
    def fetch_jobs(state: ScoutState) -> dict[str, Any]:
        """Bind fetch_arbeitnow_jobs to Gemini and execute the LangChain tool-calling loop."""
        attempt_num = state.get("search_attempts", 0) + 1
        retry_index = attempt_num - 1  # 0 on initial search, 1 on retry 1, 2 on retry 2
        titles = state.get("search_titles") or [state.get("role", "")]
        base_location = state.get("location", "")
        work_mode = (state.get("work_mode") or "Any").lower()

        if retry_index == 0:
            query_location = "Remote" if work_mode == "remote" and not base_location else base_location
            pages_hint = "page 1 and page 2"
        else:
            query_location = _broaden_location_for_retry(base_location, retry_index)
            pages_hint = "pages 1, 2, and 3"

        active_llm = _resolve_llm()
        llm_with_tools = active_llm.bind_tools([fetch_arbeitnow_jobs])

        system_msg = SystemMessage(
            content=(
                "You are a talent market research assistant. Use the fetch_arbeitnow_jobs tool "
                "to gather real job postings. Call the tool for the planned titles and pages until "
                f"you reach roughly {TARGET_POSTINGS} postings or exhaust the search plan. "
                "Do not invent job postings."
            )
        )
        human_msg = HumanMessage(
            content=(
                f"Search attempt #{attempt_num}.\n"
                f"Job titles to search: {titles}\n"
                f"Location filter: {query_location!r} (empty string means global/all locations)\n"
                f"Suggested pages to check: {pages_hint}\n"
                "Please call fetch_arbeitnow_jobs now."
            )
        )

        messages: list[Any] = [system_msg, human_msg]
        collected_jobs: list[dict[str, Any]] = list(state.get("job_postings") or [])
        errors = list(state.get("errors") or [])
        tool_calls_executed = 0
        max_tool_turns = 4

        for _ in range(max_tool_turns):
            try:
                ai_msg = llm_with_tools.invoke(messages)
            except Exception as exc:
                errors.append(f"LLM tool-calling failed on attempt {attempt_num}: {exc}")
                break

            messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                break

            for tc in tool_calls:
                tool_name = tc.get("name")
                tool_args = tc.get("args") or {}
                tool_id = tc.get("id") or f"call_{tool_calls_executed}"

                if tool_name != "fetch_arbeitnow_jobs":
                    messages.append(
                        ToolMessage(
                            content=json.dumps({"error": f"Unknown tool: {tool_name}"}),
                            tool_call_id=tool_id,
                        )
                    )
                    continue

                try:
                    # Ensure location obeys our broadened retry scope if model omitted it
                    call_args = {
                        "job_title": str(tool_args.get("job_title") or titles[0]),
                        "location": str(tool_args.get("location", query_location)),
                        "page": int(tool_args.get("page") or 1),
                    }
                    result = fetch_arbeitnow_jobs.invoke(call_args)
                except Exception as exc:
                    result = {"jobs": [], "matched_count": 0, "raw_count": 0, "error": str(exc)}

                tool_calls_executed += 1
                if result.get("error"):
                    errors.append(str(result["error"]))

                new_jobs = _filter_and_tag_jobs(
                    result.get("jobs") or [],
                    target_role=state.get("role", ""),
                    target_location=base_location,
                )
                collected_jobs.extend(new_jobs)

                compact_summary = {
                    "job_title": call_args["job_title"],
                    "location": call_args["location"],
                    "page": call_args["page"],
                    "matched_count": len(new_jobs),
                    "raw_count": result.get("raw_count", 0),
                    "has_next_page": result.get("has_next_page", False),
                    "error": result.get("error"),
                }
                messages.append(
                    ToolMessage(content=json.dumps(compact_summary), tool_call_id=tool_id)
                )

            deduped_so_far = deduplicate_jobs(collected_jobs)
            if len(deduped_so_far) >= TARGET_POSTINGS:
                break

        # Resilience fallback: if the model produced zero tool calls (or errored before calling),
        # invoke fetch_arbeitnow_jobs directly so the attempt is still genuinely executed.
        if tool_calls_executed == 0:
            for title in titles[:2]:
                for page_num in (1, 2):
                    res = fetch_arbeitnow_jobs.invoke(
                        {"job_title": title, "location": query_location, "page": page_num}
                    )
                    if res.get("error"):
                        errors.append(str(res["error"]))
                    filtered_jobs = _filter_and_tag_jobs(
                        res.get("jobs") or [],
                        target_role=state.get("role", ""),
                        target_location=base_location,
                    )
                    collected_jobs.extend(filtered_jobs)
                    if not res.get("has_next_page"):
                        break

        unique_jobs = deduplicate_jobs(collected_jobs)
        history = list(state.get("search_history") or [])
        history.append(
            {
                "attempt": attempt_num,
                "titles": titles,
                "location_filter": query_location or "Global/All",
                "tool_calls": tool_calls_executed,
                "total_unique_postings": len(unique_jobs),
            }
        )

        return {
            "search_attempts": attempt_num,
            "job_postings": unique_jobs,
            "total_postings": len(unique_jobs),
            "search_history": history,
            "errors": errors,
        }

    # 6. check_postings
    def check_postings(state: ScoutState) -> dict[str, Any]:
        """Evaluate posting count against threshold and retry limits."""
        total = state.get("total_postings", 0)
        attempts = state.get("search_attempts", 0)
        errors = list(state.get("errors") or [])

        max_total_attempts = 1 + MAX_SEARCH_RETRIES  # 1 initial + 2 retries = 3
        if total < MIN_POSTINGS_THRESHOLD and attempts >= max_total_attempts:
            errors.append(
                f"Only {total} relevant postings found after {attempts} search attempts "
                f"(initial + {MAX_SEARCH_RETRIES} retries). Proceeding with available data."
            )

        return {"errors": errors}

    def route_after_check_postings(state: ScoutState) -> str:
        """Conditional edge: retry up to MAX_SEARCH_RETRIES (2 additional attempts), else analyse."""
        total = state.get("total_postings", 0)
        attempts = state.get("search_attempts", 0)
        max_total_attempts = 1 + MAX_SEARCH_RETRIES
        if total < MIN_POSTINGS_THRESHOLD and attempts < max_total_attempts:
            return "broaden_search"
        return "analyse_market"

    # 7. analyse_market
    def analyse_market(state: ScoutState) -> dict[str, Any]:
        """Run deterministic batched market analysis on demand, compensation, and skills."""
        postings = state.get("job_postings") or []
        preferred_currency = state.get("currency") or "USD"
        results = analyse_postings(
            postings,
            preferred_currency=preferred_currency,
            target_location=state.get("location", ""),
            target_role=state.get("role", ""),
        )
        return {"analysis_results": results}

    # 8. generate_brief
    def generate_brief(state: ScoutState) -> dict[str, Any]:
        """Generate and validate the final Pydantic MarketBrief from computed metrics."""
        analysis = state.get("analysis_results") or {}
        demand = analysis.get("demand") or {}
        comp = analysis.get("compensation") or {}
        skills = analysis.get("skills") or []
        total = state.get("total_postings", 0)
        attempts = state.get("search_attempts", 0)
        errors = list(state.get("errors") or [])

        # Pass only aggregated metrics + at most 5 compact sample headers (never all >200 postings)
        sample_headers = [
            {
                "title": j.get("job_title"),
                "company": j.get("company"),
                "location": j.get("location"),
                "posting_date": j.get("posting_date"),
            }
            for j in (state.get("job_postings") or [])[:5]
        ]

        limitations: list[str] = [
            "Job postings were sourced exclusively from the public Arbeitnow API, which primarily indexes European and remote tech roles.",
        ]
        loc_breakdown = demand.get("location_breakdown") or {}
        exact_count = loc_breakdown.get("exact_location", 0)
        remote_count = loc_breakdown.get("remote", 0)
        global_count = loc_breakdown.get("global_fallback", 0)
        target_loc = (state.get("location") or "").strip()

        if target_loc and exact_count == 0:
            limitations.append(
                f"No exact local postings were found for '{target_loc}' "
                f"(exact_location={exact_count}, remote={remote_count}, global_fallback={global_count}). "
                "Remote and global/European fallback postings are separated and not presented as local demand."
            )
        if total < MIN_POSTINGS_THRESHOLD:
            limitations.append(
                f"Low sample size / insufficient relevant postings: only {total} relevant posting(s) found across {attempts} search attempt(s)."
            )
        if not comp.get("sufficient_data"):
            limitations.append(
                "Insufficient salary data: Arbeitnow postings rarely disclose structured compensation figures."
            )
        history = state.get("search_history") or []
        if len(history) > 1:
            locs_used = [h.get("location_filter") for h in history]
            limitations.append(
                f"Search scope was broadened across {len(history)} attempts (location filters: {', '.join(map(str, locs_used))})."
            )
        for err in errors:
            if err not in limitations:
                limitations.append(err)

        active_llm = _resolve_llm()
        prompt = (
            "You are a senior talent market analyst. Write a concise, strictly data-grounded "
            "market brief using ONLY the verified statistics below.\n\n"
            f"Target Role: {state.get('role')}\n"
            f"Target Location: {state.get('location')}\n"
            f"Seniority: {state.get('seniority')}\n"
            f"Work Mode: {state.get('work_mode')}\n\n"
            f"Demand Metrics: {json.dumps(demand)}\n"
            f"Compensation Metrics: {json.dumps(comp)}\n"
            f"Top Skills: {json.dumps(skills[:15])}\n"
            f"Sample Posting Headers: {json.dumps(sample_headers)}\n"
            f"Known Limitations: {json.dumps(limitations)}\n\n"
            "Strict Rules:\n"
            "- summary must be 2 to 3 sentences.\n"
            "- Clearly distinguish exact_location vs remote vs global_fallback postings; never present global/European postings as local matches.\n"
            "- Every insight must cite a realistic supporting_postings count <= total_postings.\n"
            "- If compensation sufficient_data is false, recommendations.salary_band MUST be null.\n"
            "- hiring_outlook.status must be one of: 'Favourable', 'Competitive', 'Hard to fill', 'Insufficient local data' with a one-line explanation.\n"
            "- If exact_location == 0 and remote == 0, hiring_outlook.status MUST be 'Insufficient local data'.\n"
            "- Never fabricate numbers, companies, or salaries."
        )

        llm_sections: LLMBriefSections | None = None
        zero_local_and_remote = bool(target_loc) and (exact_count == 0 and remote_count == 0)

        if total == 0 or (zero_local_and_remote and total < 3):
            llm_sections = LLMBriefSections(
                summary=(
                    f"Insufficient data (Insufficient local evidence): {total} relevant posting(s) were found for {state.get('role')} across {attempts} search attempt(s), "
                    f"with 0 exact {target_loc or 'local'} matches and 0 remote matches (global fallback: {global_count}). "
                    "Because Arbeitnow primarily indexes European and remote roles, global fallback postings do not represent local hiring demand."
                ),
                insights=[
                    Insight(
                        finding=(
                            f"0 exact local ({target_loc or 'target'}) and 0 remote {state.get('role')} postings were found; "
                            f"{global_count} global fallback posting(s) cannot validate local market demand or skills."
                        ),
                        confidence="Low",
                        supporting_postings=total,
                    )
                ],
                recommendations=Recommendations(
                    suggested_job_title=state.get("role") or "Target Role",
                    salary_band=None,
                    top_skills=[],
                ),
                hiring_outlook=HiringOutlook(
                    status="Insufficient local data" if zero_local_and_remote else "Hard to fill",
                    explanation=(
                        f"0 exact local ({target_loc}) and 0 remote postings found on Arbeitnow; insufficient local evidence."
                        if zero_local_and_remote
                        else "Insufficient data on Arbeitnow to confirm active supply for this role and location."
                    ),
                ),
            )
        else:
            try:
                writer = active_llm.with_structured_output(LLMBriefSections)
                result = writer.invoke([HumanMessage(content=prompt)])
                llm_sections = (
                    result
                    if isinstance(result, LLMBriefSections)
                    else LLMBriefSections.model_validate(result)
                )
            except Exception as exc:
                errors.append(f"Brief generation LLM fallback used: {exc}")
                top_skill_names = [s["skill"] for s in skills[:5]]
                if zero_local_and_remote:
                    outlook_status = "Insufficient local data"
                    outlook_expl = (
                        f"0 exact local ({target_loc}) and 0 remote postings found; "
                        f"{global_count} global fallback posting(s) do not establish local demand."
                    )
                elif total >= 15:
                    outlook_status = "Favourable"
                    outlook_expl = f"Based on {total} relevant posting(s) observed on Arbeitnow."
                elif total >= 5:
                    outlook_status = "Competitive"
                    outlook_expl = f"Based on {total} relevant posting(s) observed on Arbeitnow."
                else:
                    outlook_status = "Hard to fill"
                    outlook_expl = f"Based on {total} relevant posting(s) observed on Arbeitnow."

                llm_sections = LLMBriefSections(
                    summary=(
                        f"Analysed {total} unique relevant posting(s) for {state.get('role')} across {attempts} search attempt(s) "
                        f"using the Arbeitnow public jobs API (exact location: {exact_count}, remote: {remote_count}, global fallback: {global_count}). "
                        + (
                            f"Compensation data was available in {comp.get('disclosed_count', 0)} posting(s)."
                            if comp.get("sufficient_data")
                            else "Salary figures were largely undisclosed across the retrieved postings."
                        )
                    ),
                    insights=[
                        Insight(
                            finding=f"Retrieved {total} unique relevant posting(s) across {demand.get('unique_companies', 0)} companies.",
                            confidence="High" if total >= 15 else ("Medium" if total >= 5 else "Low"),
                            supporting_postings=total,
                        )
                    ],
                    recommendations=Recommendations(
                        suggested_job_title=state.get("role") or "Target Role",
                        salary_band=(
                            f"{comp['currency']} {comp['p25_salary']:,.0f} - {comp['p75_salary']:,.0f} / year"
                            if comp.get("sufficient_data")
                            else None
                        ),
                        top_skills=top_skill_names,
                    ),
                    hiring_outlook=HiringOutlook(
                        status=outlook_status,
                        explanation=outlook_expl,
                    ),
                )

        # Enforce "Insufficient local data" whenever both exact local and remote counts are 0
        if zero_local_and_remote:
            llm_sections.hiring_outlook = HiringOutlook(
                status="Insufficient local data",
                explanation=(
                    f"0 exact local ({target_loc}) and 0 remote postings found; "
                    f"{global_count} global fallback posting(s) do not establish local market demand."
                ),
            )

        # Hard safety guard: never allow an ungrounded salary band when data is insufficient
        if not comp.get("sufficient_data"):
            llm_sections.recommendations.salary_band = None

        # Role preservation guard: suggested_job_title must remain a valid job role, never location/seniority
        actual_role = (state.get("role") or "").strip()
        actual_location = (state.get("location") or "").strip()
        suggested_title = (llm_sections.recommendations.suggested_job_title or "").strip()
        if (
            not suggested_title
            or (actual_location and suggested_title.lower() == actual_location.lower())
            or _looks_like_seniority(suggested_title)
            or _looks_like_work_mode(suggested_title)
            or _looks_like_location_only(suggested_title, actual_location)
            or (
                actual_role
                and suggested_title.lower() in GENERIC_ROLES
                and actual_role.lower() not in GENERIC_ROLES
            )
        ):
            llm_sections.recommendations.suggested_job_title = actual_role or "Target Role"

        # Clamp supporting_postings so insights never exceed analysed count
        for ins in llm_sections.insights:
            if ins.supporting_postings > total:
                ins.supporting_postings = total

        brief = MarketBrief(
            role=state.get("role", ""),
            location=state.get("location", ""),
            seniority=state.get("seniority", "Any"),
            work_mode=state.get("work_mode", "Any"),
            currency=comp.get("currency", state.get("currency", "USD")),
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            summary=llm_sections.summary,
            insights=llm_sections.insights,
            recommendations=llm_sections.recommendations,
            hiring_outlook=llm_sections.hiring_outlook,
            demand_metrics=demand,
            compensation_metrics=comp,
            skills_metrics=skills,
            run_notes=RunNotes(
                questions_asked=state.get("clarification_questions") or [],
                answers_received=state.get("clarification_answers") or {},
                postings_analysed=total,
                search_attempts=attempts,
                assumptions_and_limitations=limitations,
            ),
        )

        return {"final_brief": brief.model_dump(), "errors": errors}

    # Assemble StateGraph
    workflow = StateGraph(ScoutState)
    workflow.add_node("intake_request", intake_request)
    workflow.add_node("check_clarity", check_clarity)
    workflow.add_node("clarify_request", clarify_request)
    workflow.add_node("plan_search", plan_search)
    workflow.add_node("fetch_jobs", fetch_jobs)
    workflow.add_node("check_postings", check_postings)
    workflow.add_node("analyse_market", analyse_market)
    workflow.add_node("generate_brief", generate_brief)

    workflow.add_edge(START, "intake_request")
    workflow.add_edge("intake_request", "check_clarity")
    workflow.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {
            "clarify_request": "clarify_request",
            "plan_search": "plan_search",
        },
    )
    workflow.add_edge("clarify_request", "plan_search")
    workflow.add_edge("plan_search", "fetch_jobs")
    workflow.add_edge("fetch_jobs", "check_postings")
    workflow.add_conditional_edges(
        "check_postings",
        route_after_check_postings,
        {
            "broaden_search": "plan_search",
            "analyse_market": "analyse_market",
        },
    )
    workflow.add_edge("analyse_market", "generate_brief")
    workflow.add_edge("generate_brief", END)

    return workflow.compile(checkpointer=active_checkpointer)


def save_run_outputs(final_state: dict[str, Any], output_dir: Path) -> tuple[Path, Path, Path]:
    """Write brief.json, brief.md, and questions.md from a completed graph state."""
    output_dir.mkdir(parents=True, exist_ok=True)
    brief_dict = final_state.get("final_brief") or {}
    brief_model = MarketBrief.model_validate(brief_dict)

    json_path = output_dir / "brief.json"
    md_path = output_dir / "brief.md"
    q_path = output_dir / "questions.md"

    json_path.write_text(json.dumps(brief_model.model_dump(), indent=2), encoding="utf-8")
    md_path.write_text(brief_to_markdown(brief_model), encoding="utf-8")

    questions = brief_model.run_notes.questions_asked
    answers = brief_model.run_notes.answers_received
    q_lines = ["# Clarification Questions & Answers", ""]
    if questions:
        for idx, q in enumerate(questions, start=1):
            q_lines.append(f"## Question {idx}")
            q_lines.append(f"**Q:** {q}")
            q_lines.append(f"**A:** {answers.get(q, 'N/A')}")
            q_lines.append("")
    else:
        q_lines.append("No clarification questions were asked because the initial request was clear.")
        q_lines.append("")
    q_path.write_text("\n".join(q_lines), encoding="utf-8")

    return json_path, md_path, q_path


def run_sample_clear(output_dir: Path | None = None) -> dict[str, Any]:
    """Execute Sample 1 (Clear Request) end-to-end."""
    graph = build_graph()
    config = {"configurable": {"thread_id": "sample-clear-request"}}
    initial_state: ScoutState = {
        "role": "Data Analyst",
        "location": "Hyderabad",
        "seniority": "Entry level",
        "work_mode": "Any",
    }
    result = graph.invoke(initial_state, config=config)
    if output_dir is not None:
        save_run_outputs(result, output_dir)
    return result


def run_sample_ambiguous(output_dir: Path | None = None) -> dict[str, Any]:
    """Execute Sample 2 (Ambiguous Request) with interrupt() and Command(resume=...)."""
    graph = build_graph()
    thread_id = "sample-ambiguous-request"
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: ScoutState = {
        "role": "Engineer",
        "location": "Texas",
    }

    # Step 1: Run until LangGraph hits interrupt() in clarify_request
    graph.invoke(initial_state, config=config)
    snapshot = graph.get_state(config)
    if not snapshot.tasks or not snapshot.tasks[0].interrupts:
        raise RuntimeError("Expected ambiguous request to trigger LangGraph interrupt(), but it did not pause.")

    interrupt_payload = snapshot.tasks[0].interrupts[0].value
    questions: list[str] = interrupt_payload.get("questions", [])

    # Step 2: Provide realistic answers mapped to the generated questions
    answers: dict[str, str] = {}
    for q in questions:
        ql = q.lower()
        if any(w in ql for w in ["type", "specific", "role", "discipline", "engineer"]):
            answers[q] = "Backend Software Engineer"
        elif any(w in ql for w in ["location", "city", "geographic", "scope", "where"]):
            answers[q] = "Austin, Texas (Remote also acceptable)"
        elif any(w in ql for w in ["seniority", "level", "experience"]):
            answers[q] = "Mid-level"
        else:
            answers[q] = "Full-time, Hybrid or Remote"

    # Step 3: Resume using the exact same thread_id
    resumed_result = graph.invoke(Command(resume=answers), config=config)
    if output_dir is not None:
        save_run_outputs(resumed_result, output_dir)
    return resumed_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Joveo Talent Market Scout Agent from CLI.")
    parser.add_argument(
        "--sample",
        choices=["clear", "ambiguous", "both"],
        help="Run built-in sample workflow(s) and save outputs under samples/.",
    )
    parser.add_argument("--role", type=str, help="Target job role")
    parser.add_argument("--location", type=str, default="", help="Target location")
    parser.add_argument("--seniority", type=str, default="Any", help="Target seniority")
    parser.add_argument("--work-mode", type=str, default="Any", help="Preferred work mode")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    if args.sample in ("clear", "both"):
        res = run_sample_clear(base_dir / "samples" / "clear_request")
        print(f"[Clear Request] Postings analysed: {res.get('total_postings')}, Attempts: {res.get('search_attempts')}")
    if args.sample in ("ambiguous", "both"):
        res = run_sample_ambiguous(base_dir / "samples" / "ambiguous_request")
        print(f"[Ambiguous Request] Postings analysed: {res.get('total_postings')}, Attempts: {res.get('search_attempts')}")
    if not args.sample:
        if not args.role:
            parser.error("Provide either --sample or --role.")
        g = build_graph()
        cfg = {"configurable": {"thread_id": "cli-interactive"}}
        g.invoke(
            {
                "role": args.role,
                "location": args.location,
                "seniority": args.seniority,
                "work_mode": args.work_mode,
            },
            config=cfg,
        )
        snap = g.get_state(cfg)
        if snap.tasks and snap.tasks[0].interrupts:
            payload = snap.tasks[0].interrupts[0].value
            qs = payload.get("questions", [])
            print("\nClarification needed:")
            ans_dict = {}
            for q in qs:
                ans_dict[q] = input(f"  {q}\n  > ").strip()
            final_state = g.invoke(Command(resume=ans_dict), config=cfg)
        else:
            final_state = snap.values
        brief = MarketBrief.model_validate(final_state["final_brief"])
        print("\n" + brief_to_markdown(brief))
