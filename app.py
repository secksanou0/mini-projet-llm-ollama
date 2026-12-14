"""Interface Streamlit de l'assistant conversationnel (LLM local via Ollama).

Lancement : streamlit run app.py
"""
import sqlite3

import streamlit as st

import config
from llm import OllamaClient, OllamaError
from utils import database as db
from utils.history import ConversationHistory

st.set_page_config(page_title=config.APP_TITLE, page_icon="🤖", layout="wide")


# --------------------------------------------------------------------------
# Initialisation
# --------------------------------------------------------------------------
@st.cache_resource
def get_client() -> OllamaClient:
    return OllamaClient()


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("history", ConversationHistory())
    ss.setdefault("conv_id", None)
    ss.setdefault("models", None)
    ss.setdefault("models_error", None)
    ss.setdefault("model_infos", {})
    ss.setdefault("system_prompt", config.DEFAULT_SYSTEM_PROMPT)
    ss.setdefault("temperature", config.DEFAULT_TEMPERATURE)
    ss.setdefault("streaming", True)
    ss.setdefault("flash", None)


def refresh_models() -> None:
    """Interroge Ollama pour récupérer la liste des modèles installés."""
    ss = st.session_state
    try:
        ss.models = get_client().list_models()
        ss.models_error = None
    except OllamaError as exc:
        ss.models = []
        ss.models_error = str(exc)


def pick_default_model(models: list[str]) -> str:
    if config.DEFAULT_MODEL in models:
        return config.DEFAULT_MODEL
    base = config.DEFAULT_MODEL.split(":")[0]
    for name in models:
        if name.split(":")[0] == base:
            return name
    return models[0]


# --------------------------------------------------------------------------
# Callbacks (exécutés avant le rechargement du script)
# --------------------------------------------------------------------------
def new_conversation() -> None:
    st.session_state.history.reset()
    st.session_state.conv_id = None


def load_saved_conversation() -> None:
    ss = st.session_state
    conv_id = ss.get("selected_conv")
    if conv_id is None:
        return
    try:
        data = db.load_conversation(conv_id)
    except sqlite3.Error as exc:
        ss.flash = ("error", f"Chargement impossible : {exc}")
        return
    if data is None:
        ss.flash = ("error", "Conversation introuvable.")
        return
    ss.history = ConversationHistory(data["messages"])
    ss.conv_id = data["id"]
    ss.system_prompt = data["system_prompt"] or config.DEFAULT_SYSTEM_PROMPT
    if data["model"] and data["model"] in (ss.models or []):
        ss.model_choice = data["model"]


def delete_saved_conversation() -> None:
    ss = st.session_state
    conv_id = ss.get("selected_conv")
    if conv_id is None:
        return
    try:
        db.delete_conversation(conv_id)
    except sqlite3.Error as exc:
        ss.flash = ("error", f"Suppression impossible : {exc}")
        return
    if ss.conv_id == conv_id:
        ss.history.reset()
        ss.conv_id = None


# --------------------------------------------------------------------------
# Barre latérale
# --------------------------------------------------------------------------
def render_sidebar() -> str | None:
    """Affiche les paramètres et retourne le modèle choisi (ou None)."""
    ss = st.session_state
    client = get_client()

    with st.sidebar:
        st.header("⚙️ Paramètres")

        if ss.models is None:
            refresh_models()

        # --- Modèle ---
        st.subheader("Modèle")
        model = None
        if ss.models_error:
            st.error(ss.models_error)
        elif not ss.models:
            st.warning("Aucun modèle installé. Exécutez par exemple : `ollama pull llama3.2:3b`")
        else:
            if ss.get("model_choice") not in ss.models:
                ss.model_choice = pick_default_model(ss.models)
            model = st.selectbox("Modèle LLM", ss.models, key="model_choice")
        st.button("🔄 Actualiser les modèles", on_click=refresh_models, use_container_width=True)

        if model:
            with st.expander("Caractéristiques du modèle"):
                if model not in ss.model_infos:
                    try:
                        ss.model_infos[model] = client.model_summary(model)
                    except OllamaError as exc:
                        ss.model_infos[model] = {"Erreur": str(exc)}
                for key, value in ss.model_infos[model].items():
                    st.markdown(f"**{key}** : {value}")

        # --- Comportement ---
        st.subheader("Comportement")
        st.text_area("Prompt système", key="system_prompt", height=150,
                     help="Définit le rôle et le style de l'assistant.")
        st.slider("Température", config.MIN_TEMPERATURE, config.MAX_TEMPERATURE,
                  key="temperature", step=0.05,
                  help="0 = réponses déterministes, valeurs élevées = plus créatif.")
        st.checkbox("Affichage progressif (streaming)", key="streaming")

        # --- Conversation ---
        st.subheader("Conversation")
        st.button("➕ Nouvelle conversation", on_click=new_conversation, use_container_width=True)
        history: ConversationHistory = ss.history
        st.download_button(
            "💾 Exporter en TXT",
            data=history.export_txt(model or "", ss.system_prompt),
            file_name="conversation.txt",
            mime="text/plain",
            disabled=history.is_empty,
            use_container_width=True,
        )

        # --- Conversations sauvegardées ---
        st.subheader("Conversations sauvegardées")
        try:
            saved = db.list_conversations()
        except sqlite3.Error as exc:
            saved = []
            st.error(f"Base de données indisponible : {exc}")
        if saved:
            st.selectbox(
                "Historique",
                options=[c["id"] for c in saved],
                format_func=lambda cid: next(
                    f"{c['title']} ({c['updated_at'][:16].replace('T', ' ')})"
                    for c in saved if c["id"] == cid
                ),
                key="selected_conv",
            )
            col1, col2 = st.columns(2)
            col1.button("📂 Charger", on_click=load_saved_conversation, use_container_width=True)
            col2.button("🗑️ Supprimer", on_click=delete_saved_conversation, use_container_width=True)
        else:
            st.caption("Aucune conversation sauvegardée.")

        # --- Statistiques ---
        with st.expander("📊 Statistiques d'utilisation"):
            st.markdown("**Session en cours**")
            st.markdown(
                f"- Messages : {len(history)}\n- Tokens générés : {history.total_tokens()}"
            )
            try:
                stats = db.get_stats()
                st.markdown("**Global (base SQLite)**")
                st.markdown(
                    f"- Conversations : {stats['conversations']}\n"
                    f"- Questions posées : {stats['questions']}\n"
                    f"- Réponses générées : {stats['answers']}\n"
                    f"- Tokens générés : {stats['tokens']}\n"
                    f"- Vitesse moyenne : {stats['avg_tokens_per_s']} tokens/s\n"
                    f"- Modèle le plus utilisé : {stats['top_model'] or '—'}"
                )
            except sqlite3.Error as exc:
                st.error(f"Statistiques indisponibles : {exc}")

    return model


# --------------------------------------------------------------------------
# Conversation
# --------------------------------------------------------------------------
def stats_caption(stats: dict) -> str:
    parts = []
    if stats.get("duration_ms"):
        parts.append(f"⏱ {stats['duration_ms'] / 1000:.1f} s")
    if stats.get("tokens"):
        parts.append(f"{stats['tokens']} tokens")
    if stats.get("tokens_per_s"):
        parts.append(f"{stats['tokens_per_s']} tokens/s")
    return " · ".join(parts)


def render_history(history: ConversationHistory) -> None:
    for message in history.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            caption = stats_caption(message.get("stats", {}))
            if caption:
                st.caption(caption)


def handle_prompt(prompt: str, model: str) -> None:
    """Envoie la question au modèle, affiche et enregistre la réponse."""
    ss = st.session_state
    history: ConversationHistory = ss.history
    client = get_client()

    history.add_user(prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    kwargs = dict(
        model=model,
        messages=history.to_api_messages(),
        temperature=ss.temperature,
        system_prompt=ss.system_prompt,
    )
    stats: dict = {}
    with st.chat_message("assistant"):
        try:
            if ss.streaming:
                def generate():
                    for chunk in client.chat_stream(**kwargs):
                        if chunk.content:
                            yield chunk.content
                        if chunk.done:
                            stats.update(chunk.stats)

                answer = st.write_stream(generate())
            else:
                with st.spinner("Réflexion en cours..."):
                    result = client.chat(**kwargs)
                answer, stats = result.content, result.stats
                st.markdown(answer)
        except OllamaError as exc:
            history.pop_last()  # la question n'est pas conservée : on peut réessayer
            st.error(f"❌ {exc}")
            st.info("Votre message n'a pas été enregistré. Corrigez le problème puis renvoyez-le.")
            return

        if not isinstance(answer, str):
            answer = "".join(str(part) for part in answer)
        if not answer.strip():
            history.pop_last()
            st.warning("Le modèle a renvoyé une réponse vide. Reformulez votre question.")
            return
        caption = stats_caption(stats)
        if caption:
            st.caption(caption)

    history.add_assistant(answer, stats)
    try:
        ss.conv_id = db.save_conversation(
            ss.conv_id, history.title(), model, ss.system_prompt, history.messages
        )
    except sqlite3.Error as exc:
        st.warning(f"Conversation non sauvegardée : {exc}")


# --------------------------------------------------------------------------
# Page principale
# --------------------------------------------------------------------------
def main() -> None:
    init_state()
    model = render_sidebar()

    st.title(f"🤖 {config.APP_TITLE}")
    st.caption(
        f"Modèle actif : **{model}**" if model else "Aucun modèle disponible — voir la barre latérale."
    )

    flash = st.session_state.flash
    if flash:
        getattr(st, flash[0])(flash[1])
        st.session_state.flash = None

    history: ConversationHistory = st.session_state.history
    if history.is_empty:
        st.info("👋 Posez votre première question pour démarrer la conversation.")
    render_history(history)

    prompt = st.chat_input("Posez votre question...", disabled=model is None)
    if prompt and model:
        handle_prompt(prompt.strip(), model)


main()
