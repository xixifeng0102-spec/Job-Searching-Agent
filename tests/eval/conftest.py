"""Eval test configuration — loads .env for real LLM API keys."""

from dotenv import load_dotenv

# Load .env at import time so all eval tests have access to API keys
load_dotenv()
