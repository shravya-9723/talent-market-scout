"""LangGraph state schema for the Talent Market Scout Agent."""

from typing import Any, TypedDict


class ScoutState(TypedDict, total=False):
    """TypedDict state passed between all nodes in the LangGraph StateGraph.

    Required fields (Section 4):
    - role: Target job role (e.g., "Data Analyst")
    - location: Target geographic location (e.g., "Hyderabad")
    - seniority: Target experience level (e.g., "Entry level", "Any")
    - work_mode: Preferred work mode (e.g., "Remote", "On-site", "Hybrid", "Any")
    - currency: Preferred salary currency (e.g., "USD", "EUR", "INR")
    - clarification_questions: Questions generated when the request is ambiguous
    - clarification_answers: User answers keyed by question
    - search_titles: Planned job title search queries
    - search_attempts: Number of search attempts completed so far
    - job_postings: Deduplicated list of normalized job posting dicts
    - total_postings: Count of unique relevant job postings collected
    - analysis_results: Computed metrics for demand, compensation, and skills
    - final_brief: Validated MarketBrief serialized as a dict

    Additional internal tracking fields:
    - is_clear: Whether the initial request has enough detail to search
    - clarity_reason: Short explanation of the clarity decision
    - search_history: Log of each search attempt (titles, location, pages, results)
    - errors: Non-fatal warnings or API issues encountered during execution
    """

    role: str
    location: str
    seniority: str
    work_mode: str
    currency: str
    clarification_questions: list[str]
    clarification_answers: dict[str, str]
    search_titles: list[str]
    search_attempts: int
    job_postings: list[dict[str, Any]]
    total_postings: int
    analysis_results: dict[str, Any]
    final_brief: dict[str, Any]
    is_clear: bool
    clarity_reason: str
    search_history: list[dict[str, Any]]
    errors: list[str]
