"""
Configuration management for the Aster & Row Support Agent.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if available
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge-base"
DATA_DIR = BASE_DIR / "data"
ORDERS_FILE = DATA_DIR / "orders.json"
EVALUATION_DIR = BASE_DIR / "evaluation"
LOGS_DIR = BASE_DIR / "logs"

# Ensure logs directory exists
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Simulated current time (from orders.json snapshot_at)
SIMULATED_NOW = os.getenv("SIMULATED_NOW", "2026-08-15T12:00:00Z")

# Model providers
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

DEBUG_MODE = os.getenv("DEBUG", "false").lower() in ("1", "true", "yes")

# Retrieval & Threshold Configs
MAX_RETRIEVAL_PASSAGES = int(os.getenv("MAX_RETRIEVAL_PASSAGES", "4"))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.25"))
