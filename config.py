"""Configuration centrale de l'application."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _normalize_url(url: str) -> str:
    """Ajoute le schéma http:// si besoin et retire le '/' final."""
    url = url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


# --- Ollama -----------------------------------------------------------------
OLLAMA_BASE_URL = _normalize_url(os.getenv("OLLAMA_HOST", "http://localhost:11434"))
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# Délais (secondes) : connexion courte, lecture longue (chargement du modèle).
CONNECT_TIMEOUT = 5
READ_TIMEOUT = 300

# --- Comportement de l'assistant -------------------------------------------
DEFAULT_SYSTEM_PROMPT = (
    "Tu es un assistant conversationnel intelligent, clair et bienveillant. "
    "Tu réponds en français, de manière structurée et concise, sauf si "
    "l'utilisateur utilise une autre langue. Si tu ne connais pas la réponse, "
    "dis-le honnêtement au lieu d'inventer."
)
DEFAULT_TEMPERATURE = 0.7
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0

# --- Application -----------------------------------------------------------
APP_TITLE = "Assistant conversationnel LLM"
DB_PATH = BASE_DIR / "conversations.db"
