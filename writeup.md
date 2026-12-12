# Technical Write-Up: Joveo Talent Market Scout Agent

## 1. Architecture: Graph Nodes, State, and Routing

The Talent Market Scout Agent is orchestrated as an 8-node LangGraph `StateGraph` backed by a strongly typed `ScoutState(TypedDict)` schema. State flows sequentially and conditionally through:

1. **`intake_request`**: Normalizes user inputs (`role`, `location`, `seniority`, `work_mode`, `currency`) and initializes counters (`search_attempts`, `job_postings`, `errors`).
2. **`check_clarity`**: Evaluates request specificity using Gemini structured output (`ClarityAssessment`) paired with deterministic guardrails for overly generic roles (e.g., `"Engineer"`) or broad regions (e.g., `"Texas"`).
3. **`clarify_request`**: Reached only via conditional routing when `is_clear=False`. Pauses execution for 1–3 targeted questions and updates state parameters upon resumption.
4. **`plan_search`**: Uses Gemini (`SearchPlan`) to propose concise title queries on the initial attempt, or expands titles and location scope on subsequent retry loops.
5. **`fetch_jobs`**: Binds the `@tool` `fetch_arbeitnow_jobs` to `ChatGoogleGenerativeAI` and executes a bounded tool-calling loop (`max_tool_turns=4`), deduplicating results by normalized `job_url`.
6. **`check_postings`**: Evaluates `total_postings` against the minimum threshold (`10`) and retry cap (`2` additional retries, `3` attempts total). Conditional routing either loops back to `plan_search` (`broaden_search`) or advances to `analyse_market`.
7. **`analyse_market`**: Computes demand volume, recency (7d/30d), top companies, normalized annual salary percentiles, and deduplicated/canonicalized skill frequencies (merging variants like `Postgres`/`PostgreSQL`). Datasets exceeding `200` postings are processed in batches of `50` and merged deterministically before LLM synthesis.
8. **`generate_brief`**: Invokes Gemini with aggregated metrics (never raw bulk postings) to produce `LLMBriefSections`, enforces programmatic anti-hallucination guards, validates the complete `MarketBrief` Pydantic model, and exports JSON and Markdown.

---

## 2. Human-in-the-Loop: `interrupt()`, Checkpointer, and `Command(resume)`

Ambiguous requests require real user clarification without restarting the workflow from scratch. Inside `clarify_request`, the graph calls LangGraph's `interrupt(payload)`, passing the 1–3 generated questions and context.

When compiled with `MemorySaver()`, LangGraph checkpoints the entire `ScoutState` at the pause boundary under the caller's `thread_id`. Both the CLI runner (`graph.py`) and Streamlit UI (`app.py`) inspect `graph.get_state(config)` to detect pending interrupts and render the questions. Once the user submits answers, the caller invokes `graph.invoke(Command(resume=answers), config=config)` using the **exact same `thread_id`**. LangGraph restores the checkpoint, feeds `answers` as the return value of `interrupt()`, refines the search parameters, and continues directly to `plan_search`.

---

## 3. Failure Modes & Mitigations

- **API Errors & Timeouts:** `fetch_arbeitnow_jobs` enforces a 15-second timeout (`requests.exceptions.Timeout`), catches HTTP/JSON errors, and returns structured error messages rather than crashing the graph.
- **Missing or Unstructured Salary Data:** Arbeitnow lacks a native salary JSON field. A conservative regex parser extracts only explicit currency-tagged compensation, normalizes monthly/hourly rates to annual equivalents without mixing periods, and explicitly reports *Insufficient salary data* when fewer than two comparable disclosures exist. A post-LLM guard strips any `salary_band` if `sufficient_data` is false.
- **Insufficient Postings & Infinite Loops:** If fewer than `10` postings are found, `check_postings` triggers broadening up to a strict cap of `2` additional retries (`search_attempts == 3`). Beyond that cap, the workflow proceeds with available data and logs the sample limitation in `RunNotes`.
- **LLM Output & Hallucinations:** All LLM outputs use Pydantic schemas (`with_structured_output`), supporting-posting counts are clamped to `total_postings`, and deterministic fallbacks handle malformed responses or transient LLM errors.

---

## 4. What's Next

- **Multi-Source Job Aggregation:** Integrate additional regional job APIs (e.g., Adzuna, Greenhouse/Lever company boards, or India/US-focused feeds) to overcome Arbeitnow's European/remote bias.
- **Persistent Checkpointing:** Replace `MemorySaver` with `SqliteSaver` or `PostgresSaver` so interrupted Streamlit sessions survive server restarts and horizontal scaling.
- **Parallel Fetching & Async Execution:** Use LangGraph async nodes (`ainvoke`) and parallel page/source fetching to cut latency during broadened searches.
- **Rich UI & Longitudinal Tracking:** Add interactive skill/salary charts in Streamlit and historical brief storage to track hiring demand shifts week over week.
