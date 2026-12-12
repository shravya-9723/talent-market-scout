"""Streamlit web UI for the Joveo Talent Market Scout Agent."""

import json
import uuid

from langgraph.types import Command
import streamlit as st

from config import get_gemini_api_key, get_gemini_model_name
from graph import build_graph
from schemas import MarketBrief, brief_to_markdown


def _init_session_state() -> None:
    """Initialize Streamlit session state variables for the current thread and UI phase."""
    if "scout_graph" not in st.session_state:
        st.session_state.scout_graph = build_graph()
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "phase" not in st.session_state:
        st.session_state.phase = "idle"
    if "clarification_questions" not in st.session_state:
        st.session_state.clarification_questions = []
    if "clarity_reason" not in st.session_state:
        st.session_state.clarity_reason = ""
    if "final_state" not in st.session_state:
        st.session_state.final_state = None
    if "error_message" not in st.session_state:
        st.session_state.error_message = ""
    if "preset_role" not in st.session_state:
        st.session_state.preset_role = "Data Analyst"
    if "preset_location" not in st.session_state:
        st.session_state.preset_location = "Hyderabad"
    if "preset_seniority" not in st.session_state:
        st.session_state.preset_seniority = "Entry level"
    if "preset_work_mode" not in st.session_state:
        st.session_state.preset_work_mode = "Any"


def _reset_run() -> None:
    """Reset the active workflow thread ID and UI phase for a new search."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.phase = "idle"
    st.session_state.clarification_questions = []
    st.session_state.clarity_reason = ""
    st.session_state.final_state = None
    st.session_state.error_message = ""


def main() -> None:
    """Render the Streamlit Talent Market Scout application."""
    st.set_page_config(
        page_title="Joveo Talent Market Scout",
        page_icon="🔍",
        layout="wide",
    )
    _init_session_state()

    st.title("🔍 Joveo Talent Market Scout Agent")
    st.caption(
        "LangGraph + Gemini + Arbeitnow Jobs API — Interactive hiring market intelligence with human-in-the-loop clarification."
    )

    # Sidebar configuration & sample presets
    with st.sidebar:
        st.header("Configuration")
        api_key_present = bool(get_gemini_api_key())
        if api_key_present:
            st.success(f"Gemini API key detected (`{get_gemini_model_name()}`)")
        else:
            st.error(
                "Gemini API key missing.\n\n"
                "- **Local:** Add `GEMINI_API_KEY=...` to `.env`\n"
                "- **Streamlit Cloud:** Add `GEMINI_API_KEY` in App Settings -> Secrets"
            )

        st.divider()
        st.subheader("Sample Presets")
        if st.button("Sample 1: Clear Request", use_container_width=True):
            _reset_run()
            st.session_state.preset_role = "Data Analyst"
            st.session_state.preset_location = "Hyderabad"
            st.session_state.preset_seniority = "Entry level"
            st.session_state.preset_work_mode = "Any"
            st.rerun()

        if st.button("Sample 2: Ambiguous Request", use_container_width=True):
            _reset_run()
            st.session_state.preset_role = "Engineer"
            st.session_state.preset_location = "Texas"
            st.session_state.preset_seniority = "Any"
            st.session_state.preset_work_mode = "Any"
            st.rerun()

        if st.button("Reset Current Run", type="secondary", use_container_width=True):
            _reset_run()
            st.rerun()

    # Main request form
    with st.form("hiring_request_form"):
        col1, col2 = st.columns(2)
        with col1:
            role = st.text_input("Job Role *", value=st.session_state.preset_role, placeholder="e.g., Data Analyst")
            seniority_opts = ["Any", "Entry level", "Mid-level", "Senior", "Lead"]
            seniority_idx = (
                seniority_opts.index(st.session_state.preset_seniority)
                if st.session_state.preset_seniority in seniority_opts
                else 0
            )
            seniority = st.selectbox("Seniority", options=seniority_opts, index=seniority_idx)
        with col2:
            location = st.text_input("Location", value=st.session_state.preset_location, placeholder="e.g., Hyderabad or Remote")
            mode_opts = ["Any", "Remote", "Hybrid", "On-site"]
            mode_idx = (
                mode_opts.index(st.session_state.preset_work_mode)
                if st.session_state.preset_work_mode in mode_opts
                else 0
            )
            work_mode = st.selectbox("Work Mode", options=mode_opts, index=mode_idx)

        submitted = st.form_submit_button("Run Market Scout", type="primary", disabled=not api_key_present)

    if submitted:
        _reset_run()
        if not role.strip():
            st.session_state.error_message = "Please enter a target job role."
        else:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            initial_state = {
                "role": role.strip(),
                "location": location.strip(),
                "seniority": seniority,
                "work_mode": work_mode,
            }
            with st.spinner("Evaluating request clarity and scouting live job market..."):
                try:
                    st.session_state.scout_graph.invoke(initial_state, config=config)
                    snapshot = st.session_state.scout_graph.get_state(config)
                    if snapshot.tasks and snapshot.tasks[0].interrupts:
                        payload = snapshot.tasks[0].interrupts[0].value
                        st.session_state.clarification_questions = payload.get("questions", [])
                        st.session_state.clarity_reason = payload.get("reason", "")
                        st.session_state.phase = "awaiting_clarification"
                    else:
                        st.session_state.final_state = snapshot.values
                        st.session_state.phase = "complete"
                except Exception as exc:
                    st.session_state.error_message = f"Agent execution failed: {exc}"

    if st.session_state.error_message:
        st.error(st.session_state.error_message)

    # Clarification pause UI (LangGraph interrupt -> Command(resume=...))
    if st.session_state.phase == "awaiting_clarification":
        st.info(
            f"**Clarification Required (Paused via LangGraph `interrupt()`):** "
            f"{st.session_state.clarity_reason or 'Please refine your hiring request.'}"
        )
        with st.form("clarification_form"):
            answers: dict[str, str] = {}
            for idx, question in enumerate(st.session_state.clarification_questions):
                answers[question] = st.text_input(f"Q{idx + 1}: {question}", key=f"clarify_q_{idx}")

            resume_clicked = st.form_submit_button("Resume Market Scout", type="primary")

        if resume_clicked:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            with st.spinner("Resuming workflow with your answers and fetching live jobs..."):
                try:
                    resumed_state = st.session_state.scout_graph.invoke(
                        Command(resume=answers),
                        config=config,
                    )
                    st.session_state.final_state = resumed_state
                    st.session_state.phase = "complete"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to resume workflow: {exc}")

    # Completed report UI
    if st.session_state.phase == "complete" and st.session_state.final_state:
        final_state = st.session_state.final_state
        brief_dict = final_state.get("final_brief") or {}
        if brief_dict:
            brief = MarketBrief.model_validate(brief_dict)
            md_report = brief_to_markdown(brief)
            json_report = json.dumps(brief.model_dump(), indent=2)

            st.success("Market Brief Generated!")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Postings Analysed", brief.run_notes.postings_analysed)
            m2.metric("Search Attempts", brief.run_notes.search_attempts)
            m3.metric("Hiring Outlook", brief.hiring_outlook.status)
            m4.metric(
                "Salary Disclosure",
                f"{brief.compensation_metrics.get('disclosure_rate_pct', 0.0)}%",
            )

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "Download Markdown Brief (.md)",
                    data=md_report,
                    file_name="brief.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    "Download JSON Brief (.json)",
                    data=json_report,
                    file_name="brief.json",
                    mime="application/json",
                    use_container_width=True,
                )

            tab_md, tab_json = st.tabs(["Markdown Report", "Structured JSON"])
            with tab_md:
                st.markdown(md_report)
            with tab_json:
                st.json(brief.model_dump())


if __name__ == "__main__":
    main()
