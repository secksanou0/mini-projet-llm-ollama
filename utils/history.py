"""Gestion de l'historique d'une conversation."""
from __future__ import annotations

from datetime import datetime


class ConversationHistory:
    """Liste ordonnée de messages {role, content[, stats]}."""

    def __init__(self, messages: list[dict] | None = None) -> None:
        self._messages: list[dict] = [dict(m) for m in (messages or [])]

    # -- accès -------------------------------------------------------------
    @property
    def messages(self) -> list[dict]:
        return list(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    @property
    def is_empty(self) -> bool:
        return not self._messages

    # -- modification ------------------------------------------------------
    def add_user(self, content: str) -> None:
        self._messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str, stats: dict | None = None) -> None:
        message = {"role": "assistant", "content": content}
        if stats:
            message["stats"] = dict(stats)
        self._messages.append(message)

    def pop_last(self) -> dict | None:
        return self._messages.pop() if self._messages else None

    def reset(self) -> None:
        """Réinitialise la conversation."""
        self._messages.clear()

    # -- sorties -----------------------------------------------------------
    def to_api_messages(self) -> list[dict]:
        """Messages au format attendu par Ollama (sans les statistiques)."""
        return [{"role": m["role"], "content": m["content"]} for m in self._messages]

    def title(self, max_len: int = 50) -> str:
        """Titre = début du premier message utilisateur."""
        for m in self._messages:
            if m["role"] == "user":
                text = " ".join(m["content"].split())
                return text if len(text) <= max_len else text[: max_len - 1] + "…"
        return "Nouvelle conversation"

    def total_tokens(self) -> int:
        return sum(m.get("stats", {}).get("tokens", 0) for m in self._messages)

    def export_txt(self, model: str = "", system_prompt: str = "") -> str:
        """Exporte la conversation en texte brut."""
        lines = [
            "CONVERSATION",
            f"Date : {datetime.now():%d/%m/%Y %H:%M}",
            f"Modèle : {model or 'non précisé'}",
        ]
        if system_prompt:
            lines.append(f"Prompt système : {system_prompt}")
        lines.append("=" * 60)
        for m in self._messages:
            who = "Vous" if m["role"] == "user" else "Assistant"
            lines += ["", f"[{who}]", m["content"]]
        return "\n".join(lines) + "\n"
