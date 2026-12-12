# Joveo Talent Market Scout Agent

**🚀 Live Demo:** [Open Talent Market Scout](https://talent-market-scout-tf6tbyrfvmvyjwphbbxnm6.streamlit.app/)

**📂 GitHub Repository:** [Talent Market Scout](https://github.com/shravya-9723/talent-market-scout)

LangGraph + Gemini + Arbeitnow Jobs API — Interactive hiring market intelligence with human-in-the-loop clarification.

A beginner-friendly, production-structured AI agent built with **LangGraph**, **LangChain**, **Google Gemini**, **Pydantic**, and the **Arbeitnow Public Jobs API**. Given a hiring request (role, location, seniority, work mode), the agent decides whether the request is clear or ambiguous, pauses for human clarification when needed, searches live job postings with bounded retries, analyses demand/compensation/skills, and produces validated **JSON** and **Markdown** market briefs.

---

## Architecture

The workflow is implemented as an 8-node `StateGraph` in [`graph.py`](graph.py) using a `TypedDict` state schema (`ScoutState` in [`state.py`](state.py)) and `MemorySaver` checkpointing:

```
START
  └─> intake_request
        └─> check_clarity
              ├─ (ambiguous) ──> clarify_request [interrupt() pause -> Command(resume)] ──┐
              └─ (clear) ───────────────────────────────────────────────────────────────┼─> plan_search
                                                                                        ^       │
                                                                                        │       v
                                                                                        │   fetch_jobs (Gemini bind_tools loop)
                                                                                        │       │
                                                                                        │       v
                                                            (postings < 10 & retries < 2)   check_postings
                                                                                        └───────┘
                                                                                                │ (>= 10 postings OR 2 retries used)
                                                                                                v
                                                                                          analyse_market
                                                                                                │
                                                                                                v
                                                                                          generate_brief (Pydantic MarketBrief)
                                                                                                │
                                                                                                v
                                                                                               END
```

---

## Technologies Used

- **Python 3.11+**
- **LangGraph** (`StateGraph`, `MemorySaver`, `interrupt`, `Command`)
- **LangChain & `langchain-google-genai`** (`ChatGoogleGenerativeAI`, `@tool`, `bind_tools`, `with_structured_output`)
- **Arbeitnow Public Jobs API** (`https://www.arbeitnow.com/api/job-board-api`)
- **Pydantic v2** for structured LLM outputs and final `MarketBrief` validation
- **Requests** & **python-dotenv**
- **Streamlit** (`app.py`) for interactive web execution & Streamlit Community Cloud deployment
- **Pytest** for automated unit and workflow tests

---

## Project Structure

```text
talent-market-scout/
  app.py                # Streamlit web UI (supports interrupt & resume)
  graph.py              # LangGraph StateGraph, nodes, edges, and CLI runner
  state.py              # ScoutState TypedDict definition
  tools.py              # Arbeitnow API @tool, HTML stripping, salary parser, deduplication
  schemas.py            # Pydantic models & Markdown renderer
  analysis.py           # Demand, normalized salary, skill merging, >200 batching
  config.py             # Env/Streamlit Secrets loading & Gemini client factory
  requirements.txt      # Python dependencies
  .env.example          # Environment variable template
  .gitignore            # Excludes .env, venv, __pycache__, *.pdf
  README.md             # Project guide and deployment instructions
  writeup.md            # One-page technical architecture write-up
  samples/
    clear_request/      # Sample 1 outputs (brief.json, brief.md, questions.md)
    ambiguous_request/  # Sample 2 outputs (brief.json, brief.md, questions.md)
  tests/
    test_analysis.py    # Analysis, normalization, skill merging, batching tests
    test_graph.py       # Graph routing, interrupt/resume, retry cap, tool error tests
```

---

## Installation

1. **Clone or open the project directory:**
   ```bash
   cd talent-market-scout
   ```

2. **Create and activate a virtual environment:**

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Environment Setup

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   *(On Windows PowerShell: `Copy-Item .env.example .env`)*

2. Open `.env` and add your Google Gemini API key (get one from [Google AI Studio](https://aistudio.google.com/apikey)):
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

> **Security:** Never commit `.env` or `.streamlit/secrets.toml` to Git. Both are excluded in `.gitignore`.

---

## How to Run

### 1. Run the Automated Tests
```bash
pytest -v
```

### 2. Run the Required Sample Workflows (CLI)

**Run Sample 1 (Clear Request: Data Analyst, Hyderabad, Entry level, Any):**
```bash
python graph.py --sample clear
```

**Run Sample 2 (Ambiguous Request: Engineer, Texas — tests `interrupt()` and `Command(resume=...)`):**
```bash
python graph.py --sample ambiguous
```

**Run Both Samples:**
```bash
python graph.py --sample both
```

**Run a Custom Query Interactively:**
```bash
python graph.py --role "Engineer" --location "Texas"
```

### 3. Run the Streamlit Web App Locally
```bash
streamlit run app.py
```

---

## How Key Mechanics Work

### Clarification Pause (`interrupt()` & `Command(resume=...)`)
When `check_clarity` determines the hiring request is underspecified (e.g., `"Engineer"` in `"Texas"`), the conditional edge routes to `clarify_request`. That node calls LangGraph's `interrupt({"questions": ...})`, which immediately pauses execution and saves the full state snapshot in `MemorySaver` under the active `thread_id`.
- In **CLI** (`graph.py`) or **Streamlit** (`app.py`), the UI displays the 1–3 questions to the user.
- Once answered, the app calls `graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": same_thread_id}})`. LangGraph reloads the checkpoint and resumes seamlessly from `clarify_request` into `plan_search`.

### Job Fetching & Retry Logic
1. `fetch_arbeitnow_jobs` is registered as a LangChain `@tool` and bound to `ChatGoogleGenerativeAI` via `llm.bind_tools([fetch_arbeitnow_jobs])`.
2. `fetch_jobs` runs a bounded tool-calling loop, collecting postings and deduplicating by normalized `job_url` (or `title|company|location` fallback).
3. `check_postings` verifies whether at least `10` relevant postings were found (targeting `~20`). If `< 10`, it routes back to `plan_search` to broaden titles and location scope for at most **2 additional retries** (`search_attempts <= 3`), preventing infinite loops.

### Analysis & Report Generation
- **Demand:** Counts total postings, 7-day/30-day activity, and top hiring companies.
- **Compensation:** Normalizes monthly (`x12`) and hourly (`x2080`) disclosures to annual figures in the same currency before computing min, max, median, and middle 50% (IQR). Explicitly reports *Insufficient salary data* if fewer than 2 comparable disclosures exist.
- **Skills:** Normalizes aliases (e.g., `Postgres` -> `PostgreSQL`, `PowerBI` -> `Power BI`) and counts each skill at most once per posting.
- **Large Datasets (>200 postings):** `analyse_postings()` automatically splits postings into batches of 50 and merges aggregates before sending compact metrics to Gemini.
- **Structured Output:** Gemini populates `LLMBriefSections`, which is merged with deterministic `RunNotes` and validated through `MarketBrief` before rendering `brief.json` and `brief.md`.

---

## Deploying to Streamlit Community Cloud (No Docker)

1. Push the `talent-market-scout/` directory to a GitHub repository (making sure `.env` is NOT committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings -> Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
5. Click **Deploy**. `config.py` automatically reads `st.secrets["GEMINI_API_KEY"]` in production and `.env` locally.

---

## Known Limitations

- **Regional Job Coverage:** The public Arbeitnow API predominantly indexes European and remote tech roles. Searches for specific non-European cities (such as Hyderabad or Austin, Texas) often yield zero exact local matches, causing the agent to broaden to Remote/Global postings and note the limitation.
- **Sparse Salary Disclosure:** Arbeitnow does not provide a structured salary field; compensation can only be parsed when explicitly written in the description text.
- **In-Memory Checkpointing:** `MemorySaver` stores paused thread states in RAM; restarting the Python/Streamlit process clears interrupted sessions.
