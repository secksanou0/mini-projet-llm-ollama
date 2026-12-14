"""Client HTTP pour l'API d'Ollama (https://github.com/ollama/ollama/blob/main/docs/api.md)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterator

import requests

import config


# --- Exceptions -------------------------------------------------------------
class OllamaError(Exception):
    """Erreur générique de communication avec Ollama."""


class OllamaConnectionError(OllamaError):
    """Le serveur Ollama est injoignable."""


class OllamaModelNotFoundError(OllamaError):
    """Le modèle demandé n'est pas installé."""


# --- Structures de données ---------------------------------------------------
@dataclass
class ChatChunk:
    """Morceau de réponse reçu en streaming."""

    content: str = ""
    done: bool = False
    stats: dict = field(default_factory=dict)


@dataclass
class ChatResult:
    """Réponse complète (mode sans streaming)."""

    content: str
    stats: dict


def build_stats(data: dict) -> dict:
    """Extrait des statistiques lisibles du dernier message renvoyé par Ollama."""
    eval_count = int(data.get("eval_count") or 0)
    eval_duration = int(data.get("eval_duration") or 0)  # nanosecondes
    total_duration = int(data.get("total_duration") or 0)  # nanosecondes
    return {
        "tokens": eval_count,
        "prompt_tokens": int(data.get("prompt_eval_count") or 0),
        "duration_ms": round(total_duration / 1e6),
        "tokens_per_s": round(eval_count / (eval_duration / 1e9), 1) if eval_duration else 0.0,
    }


# --- Client ------------------------------------------------------------------
class OllamaClient:
    """Petit client autour de l'API HTTP d'Ollama."""

    def __init__(
        self,
        base_url: str | None = None,
        connect_timeout: float = config.CONNECT_TIMEOUT,
        read_timeout: float = config.READ_TIMEOUT,
    ) -> None:
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.timeout = (connect_timeout, read_timeout)

    # -- bas niveau --------------------------------------------------------
    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(method, url, timeout=self.timeout, **kwargs)
        except requests.exceptions.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Impossible de joindre Ollama sur {self.base_url}. "
                "Vérifiez qu'Ollama est lancé (commande : `ollama serve`)."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaError("Délai d'attente dépassé lors de la communication avec Ollama.") from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaError(f"Erreur de communication avec Ollama : {exc}") from exc

        if not response.ok:
            self._raise_http_error(response)
        return response

    @staticmethod
    def _raise_http_error(response: requests.Response) -> None:
        try:
            message = response.json().get("error", "")
        except ValueError:
            message = response.text.strip()
        response.close()
        if response.status_code == 404:
            raise OllamaModelNotFoundError(
                message or "Modèle introuvable. Téléchargez-le avec `ollama pull <modèle>`."
            )
        raise OllamaError(f"Erreur HTTP {response.status_code} : {message or 'réponse inattendue'}")

    @staticmethod
    def _build_payload(model, messages, temperature, system_prompt, stream) -> dict:
        full_messages = list(messages)
        if system_prompt and system_prompt.strip():
            full_messages = [{"role": "system", "content": system_prompt.strip()}] + full_messages
        return {
            "model": model,
            "messages": full_messages,
            "stream": stream,
            "options": {"temperature": float(temperature)},
        }

    # -- API publique ------------------------------------------------------
    def is_available(self) -> bool:
        """Retourne True si le serveur Ollama répond."""
        try:
            self._request("GET", "/api/tags")
            return True
        except OllamaError:
            return False

    def list_models(self) -> list[str]:
        """Liste les modèles installés localement."""
        response = self._request("GET", "/api/tags")
        try:
            models = response.json().get("models", [])
        except ValueError as exc:
            raise OllamaError("Réponse invalide d'Ollama (liste des modèles).") from exc
        names = [m.get("name") or m.get("model") for m in models]
        return sorted(n for n in names if n)

    def model_summary(self, model: str) -> dict:
        """Caractéristiques principales d'un modèle (famille, taille, quantification...)."""
        response = self._request("POST", "/api/show", json={"model": model, "name": model})
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaError("Réponse invalide d'Ollama (informations du modèle).") from exc
        details = data.get("details") or {}
        info = data.get("model_info") or {}
        context = next((v for k, v in info.items() if k.endswith(".context_length")), None)
        return {
            "Famille": details.get("family", "inconnue"),
            "Paramètres": details.get("parameter_size", "inconnu"),
            "Quantification": details.get("quantization_level", "inconnue"),
            "Format": details.get("format", "inconnu"),
            "Contexte (tokens)": context if context is not None else "inconnu",
        }

    def chat(self, model, messages, temperature=config.DEFAULT_TEMPERATURE, system_prompt=None) -> ChatResult:
        """Envoie la conversation et attend la réponse complète."""
        payload = self._build_payload(model, messages, temperature, system_prompt, stream=False)
        response = self._request("POST", "/api/chat", json=payload)
        try:
            data = response.json()
            if "error" in data:
                raise OllamaError(str(data["error"]))
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaError("Réponse invalide d'Ollama (génération).") from exc
        return ChatResult(content=content, stats=build_stats(data))

    def chat_stream(
        self, model, messages, temperature=config.DEFAULT_TEMPERATURE, system_prompt=None
    ) -> Iterator[ChatChunk]:
        """Envoie la conversation et renvoie la réponse morceau par morceau."""
        payload = self._build_payload(model, messages, temperature, system_prompt, stream=True)
        response = self._request("POST", "/api/chat", json=payload, stream=True)
        try:
            for raw in response.iter_lines():
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except ValueError as exc:
                    raise OllamaError("Flux invalide reçu d'Ollama.") from exc
                if "error" in data:
                    raise OllamaError(str(data["error"]))
                done = bool(data.get("done"))
                yield ChatChunk(
                    content=(data.get("message") or {}).get("content", ""),
                    done=done,
                    stats=build_stats(data) if done else {},
                )
        except requests.exceptions.RequestException as exc:
            raise OllamaError("Connexion avec Ollama interrompue pendant la génération.") from exc
        finally:
            response.close()
