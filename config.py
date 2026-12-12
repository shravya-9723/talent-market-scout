"""Configuration and LLM/API settings for the Talent Market Scout Agent."""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env if present (local development)
load_dotenv()

ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
API_TIMEOUT_SECONDS = 15

# Search thresholds and retry limits (Section 6)
TARGET_POSTINGS = 20
MIN_POSTINGS_THRESHOLD = 10
MAX_SEARCH_RETRIES = 2  # Initial search + up to 2 additional retries = 3 total attempts

# Batch size for analysing large posting sets (> 200 postings)
ANALYSIS_BATCH_SIZE = 50

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def get_gemini_api_key() -> str | None:
    """Return the Gemini API key from environment variables or Streamlit secrets.

    Checks local environment variables first (.env / OS env), then falls back
    to Streamlit secrets for Streamlit Community Cloud deployments.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key and api_key != "your_gemini_api_key_here":
        return api_key.strip()

    # Check Streamlit secrets safely without requiring a running Streamlit server
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            secret_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
            if secret_key and secret_key != "your_gemini_api_key_here":
                return str(secret_key).strip()
    except Exception:
        pass

    return None


def get_gemini_model_name() -> str:
    """Return the configured Gemini model name."""
    model = os.getenv("GEMINI_MODEL")
    if model:
        return model.strip()

    try:
        import streamlit as st

        if hasattr(st, "secrets") and st.secrets.get("GEMINI_MODEL"):
            return str(st.secrets.get("GEMINI_MODEL")).strip()
    except Exception:
        pass

    return DEFAULT_GEMINI_MODEL


def get_llm(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """Create a ChatGoogleGenerativeAI client using the configured API key.

    Raises:
        ValueError: If no Gemini API key is configured in .env, environment, or Streamlit secrets.
    """
    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError(
            "Missing Gemini API key. Add GEMINI_API_KEY to your .env file locally "
            "or set GEMINI_API_KEY in Streamlit Secrets for cloud deployment."
        )

    return ChatGoogleGenerativeAI(
        model=get_gemini_model_name(),
        google_api_key=api_key,
        temperature=temperature,
    )
