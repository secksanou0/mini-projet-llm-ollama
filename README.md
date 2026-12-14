# 🤖 mini-projet-llm-ollama

Assistant conversationnel intelligent basé sur un **LLM local** exécuté avec **Ollama**, avec une interface **Streamlit**.
Aucune API externe payante : tout tourne sur votre machine.

## ✨ Fonctionnalités

| Sujet | Fonctionnalité |
|---|---|
| Partie 2 | Envoi de questions, affichage des réponses, échanges successifs, historique, gestion des erreurs (Ollama éteint, modèle absent, timeout, flux interrompu) |
| Partie 3 | Réinitialisation, choix du modèle, affichage de l'historique, prompt système configurable |
| Partie 4 | Interface Streamlit : zone de saisie, conversation en bulles, nouvelle conversation, sélecteur de modèle |
| Bonus | Streaming, sauvegarde SQLite, export TXT, réglage de la température, statistiques d'utilisation |

> Le bonus RAG (PDF) n'est pas implémenté.

## 📁 Structure

```
mini-projet-llm-ollama/
├── app.py              # Interface Streamlit
├── cli.py              # Version console (Partie 2)
├── llm.py              # Client HTTP Ollama (chat, streaming, erreurs)
├── config.py           # Paramètres (URL, modèle par défaut, prompt système...)
├── requirements.txt
├── README.md
├── .gitignore
├── utils/
│   ├── __init__.py
│   ├── history.py      # Historique de conversation + export TXT
│   └── database.py     # Sauvegarde SQLite + statistiques
└── screenshots/
    └── interface.png
```

## 🛠️ Installation

### 1. Installer Ollama
- Windows / macOS : télécharger l'installeur sur <https://ollama.com/download>
- Linux : `curl -fsSL https://ollama.com/install.sh | sh`

Vérifier : `ollama --version`

### 2. Télécharger un modèle
```bash
ollama pull llama3.2:3b
```
Test direct dans le terminal :
```bash
ollama run llama3.2:3b
>>> Explique-moi ce qu'est un LLM en deux phrases.
```
(`/bye` pour quitter.) Liste des modèles installés : `ollama list`.

### 3. Installer le projet
```bash
git clone https://github.com/<votre-compte>/mini-projet-llm-ollama.git
cd mini-projet-llm-ollama
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ Exécution

Le serveur Ollama doit tourner (il démarre automatiquement après installation, sinon : `ollama serve`).

```bash
streamlit run app.py      # interface graphique -> http://localhost:8501
python cli.py             # version console (commandes : /reset /history /models /model <nom> /system <texte> /quit)
```

### Configuration (optionnelle)
| Variable d'environnement | Défaut | Rôle |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Adresse du serveur Ollama |
| `OLLAMA_MODEL` | `llama3.2:3b` | Modèle sélectionné par défaut |

## 🔌 Communication avec Ollama (API HTTP)

| Usage | Requête |
|---|---|
| Lister les modèles | `GET /api/tags` |
| Infos d'un modèle | `POST /api/show` |
| Générer une réponse | `POST /api/chat` (`stream: true/false`, `options.temperature`) |

L'historique complet (`user` / `assistant`) est renvoyé à chaque requête : c'est ainsi que le modèle « se souvient » de la conversation. Le prompt système est ajouté en premier message (`role: system`).

## 🧠 Présentation du modèle utilisé : Llama 3.2 (3B)

| Caractéristique | Valeur |
|---|---|
| Éditeur | Meta |
| Famille / architecture | Llama (transformer, décodeur uniquement) |
| Paramètres | ≈ 3,2 milliards |
| Quantification (Ollama) | Q4_K_M (4 bits) |
| Taille du téléchargement | ≈ 2 Go |
| Fenêtre de contexte | 128 000 tokens |
| Langues officielles | Anglais, français, allemand, espagnol, italien, portugais, hindi, thaï |
| Mémoire conseillée | ≈ 4 Go de RAM |

Ces valeurs sont aussi affichées dans l'application (barre latérale → *Caractéristiques du modèle*) pour le modèle sélectionné.

**Pourquoi ce choix ?** Il est assez léger pour tourner sur un PC portable sans GPU, tout en gérant correctement le français. Alternatives : `mistral`, `gemma2:2b`, `qwen2.5:3b`.

**Rappel : fonctionnement d'un LLM.** Un LLM est un réseau de neurones (transformer) entraîné sur de grandes quantités de texte pour prédire le *token* suivant. Le texte est découpé en tokens, le modèle calcule une probabilité pour chaque token possible, en choisit un, puis recommence jusqu'à terminer la réponse. La **température** règle le hasard de ce choix (0 = très déterministe, élevée = plus créatif).

## 🧪 Essais de génération (Partie 1)

À compléter avec vos propres résultats après exécution de `ollama run llama3.2:3b` :

| # | Prompt | Observation |
|---|---|---|
| 1 | « Explique ce qu'est Python en 3 phrases. » | |
| 2 | « Écris un court poème sur la mer. » | |
| 3 | « Traduis "Good morning" en français, espagnol et allemand. » | |
| 4 | « Donne-moi 3 idées de projets Python pour débutant. » | |

## 📸 Captures d'écran

![Interface](screenshots/interface.png)

## 💾 Données

Les conversations sont sauvegardées automatiquement dans `conversations.db` (SQLite, ignoré par Git). Elles sont rechargeables et supprimables depuis la barre latérale.

## 🩺 Dépannage

| Message | Solution |
|---|---|
| « Impossible de joindre Ollama » | Lancer Ollama (`ollama serve`) ou vérifier `OLLAMA_HOST` |
| « Aucun modèle installé » | `ollama pull llama3.2:3b` puis *Actualiser les modèles* |
| « model ... not found » | Le modèle n'est pas téléchargé : `ollama pull <nom>` |
| Première réponse très lente | Normal : chargement du modèle en mémoire |

## 👤 Auteur

Projet réalisé dans le cadre du mini-projet Python / LLM / Ollama. Travail individuel.
