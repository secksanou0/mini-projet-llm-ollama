"""Version console de l'assistant (Partie 2 du sujet).

Usage : python cli.py [--model llama3.2:3b]
Commandes : /reset  /history  /model <nom>  /models  /system <texte>  /quit
"""
import argparse
import sys

import config
from llm import OllamaClient, OllamaError
from utils.history import ConversationHistory


def main() -> int:
    parser = argparse.ArgumentParser(description="Assistant LLM en console (Ollama)")
    parser.add_argument("--model", default=config.DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=config.DEFAULT_TEMPERATURE)
    args = parser.parse_args()

    client = OllamaClient()
    history = ConversationHistory()
    model, system_prompt = args.model, config.DEFAULT_SYSTEM_PROMPT

    print(f"Assistant LLM — modèle : {model}. Tapez /quit pour sortir.")
    while True:
        try:
            line = input("\nVous > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd == "/quit":
                return 0
            elif cmd == "/reset":
                history.reset()
                print("Conversation réinitialisée.")
            elif cmd == "/history":
                for m in history.messages:
                    print(f"[{m['role']}] {m['content']}")
            elif cmd == "/models":
                try:
                    print("\n".join(client.list_models()) or "Aucun modèle installé.")
                except OllamaError as exc:
                    print(f"Erreur : {exc}")
            elif cmd == "/model" and arg:
                model = arg.strip()
                print(f"Modèle : {model}")
            elif cmd == "/system" and arg:
                system_prompt = arg.strip()
                print("Prompt système mis à jour.")
            else:
                print("Commande inconnue.")
            continue

        history.add_user(line)
        print("Assistant > ", end="", flush=True)
        answer = []
        try:
            for chunk in client.chat_stream(
                model, history.to_api_messages(), args.temperature, system_prompt
            ):
                print(chunk.content, end="", flush=True)
                answer.append(chunk.content)
            print()
            history.add_assistant("".join(answer))
        except OllamaError as exc:
            history.pop_last()
            print(f"\nErreur : {exc}")


if __name__ == "__main__":
    sys.exit(main())
