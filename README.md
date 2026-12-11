# AIOps — auto-résolution d'incidents IT

Plateforme multi-agents en Python qui traite un incident d'infrastructure
selon la boucle **OODA** (Observer, Orienter, Décider, Agir), puis vérifie
le résultat et recommence au plus trois fois.

| Phase OODA | Nœud LangGraph | Rôle |
| --- | --- | --- |
| Observer | `investigate` | Logs Linux/Apache, métriques CloudWatch, sécurité SSH |
| Orienter + Décider | `diagnose` | LLM `qwen2.5:7b` (Ollama) + incidents ServiceNow dans Chroma |
| Agir | `execute_action` | Fichiers écrits dans `runtime/` sur ce PC, pause humaine si le risque est élevé |
| Contrôler | `verify` | Chaque famille de preuves doit avoir une action associée |

Après accord, l'agent écrit de vrais fichiers dans `runtime/` : statut Apache,
liste de blocage, série CPU corrigée. La vérification relit ces fichiers.
`systemctl` et `iptables` ne sont pas lancés : ce PC est sous Windows, et
ces commandes modifieraient la machine en dehors du projet. Les archives
Loghub, NAB et ServiceNow restent intactes.

## Arborescence

```
it_incident_agent/
├── data/
│   ├── Linux/                  # extrait Loghub
│   ├── Apache/
│   ├── realAWSCloudwatch/      # séries NAB
│   ├── incident_event_log.csv  # journal ServiceNow UCI
│   └── samples/                # signatures canoniques (HTTP 500, OOM, panic…)
├── src/
│   ├── state.py
│   ├── rag/vector_store.py
│   ├── utils/log_parser.py
│   ├── utils/metrics_parser.py
│   ├── agents/
│   └── graph.py
├── main.py
└── requirements.txt
```

Les fichiers de données sont dans `data/` (le projet est autonome pour
Docker, CI ou Streamlit Cloud). Les échantillons de `data/samples/` couvrent
les libellés demandés, absents tels quels des extraits Loghub 2k
(le Linux réel contient surtout `authentication failure`, l'Apache réel
des lignes `[error] mod_jk`).

Le CSV UCI est anonymisé : `u_symptom` vaut par exemple `Symptom 72` et
`closed_code` vaut `code 5`. Le RAG rapproche ces fiches ; il ne reconstruit
pas un texte d'incident qui n'est pas dans le fichier.

## Répartition

Hamza porte la partie à expliquer devant le jury : comment le système décide,
pourquoi il s'arrête pour un humain, et pourquoi il recommence. Ghita montre
d'où viennent les preuves. Salma montre ce que l'opérateur voit.

| Personne | Fichiers | Ce qu'elle explique |
| --- | --- | --- |
| Hamza Essamoudi | `src/agents/reasoning_agent.py`, `src/agents/action_agent.py`, `src/agents/verification_agent.py`, `src/graph.py`, `src/training/train_sla.py` | Diagnostic, pause si le risque est `HIGH`, boucle plafonnée à 3, modèle SLA entraîné |
| Ghita El Hajjouji | `src/utils/paths.py`, `src/utils/log_parser.py`, `src/utils/metrics_parser.py`, `src/rag/vector_store.py`, `data/` | Lecture des logs, seuil CPU 85 %, collection Chroma `incident_history` |
| Salma Ouahman | `src/state.py`, `src/agents/log_agent.py`, `system_agent.py`, `security_agent.py`, `main.py`, `app.py` | État partagé, cartes d'agents, terminal et dashboard |

`iteration_count` est incrémenté dans `investigate`. `verify` renvoie vers
`investigate` tant que `is_resolved` est faux et que le compteur est
strictement inférieur à 3. Hamza est le seul à modifier `src/graph.py`.

## Architecture

```mermaid
flowchart LR
    ecran[Ecran Streamlit] --> graphe[LangGraph]
    graphe --> observer[Observer]
    observer --> decider[Decider]
    decider --> agir[Agir]
    agir --> controler[Controler]
    controler -->|non resolu et moins de 3 tours| observer
    observer --> fichiers[Logs NAB ServiceNow]
    decider --> ollama[Ollama ou repli local]
    agir --> runtime[Dossier runtime]
    controler --> runtime
```

L'écran lance le graphe. Observer lit les preuves. Décider écrit la cause en français. Agir écrit des fichiers seulement après un accord si le risque est `HIGH`. Contrôler relit ces fichiers.

## Installation en une commande

Depuis `it_incident_agent`, avec Docker :

```bash
docker compose up --build
```

L'écran est alors sur `http://localhost:8501`. Si Ollama tourne sur la machine, le conteneur l'atteint via `host.docker.internal:11434`. Sinon le diagnostic passe en repli local : c'est le scénario dégradé, sans modèle.

Sans Docker :

```bash
cd it_incident_agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Les versions de `requirements.txt` sont figées. Les tests : `python -m unittest discover -s tests -v`. Le dépôt lance les mêmes tests dans `.github/workflows/tests.yml`.

Ollama, pour le diagnostic par modèle (sinon le repli déterministe prend le relais) :

```bash
ollama pull qwen2.5:7b
ollama serve
```

Embeddings de la base vectorielle (`--embeddings`) :

- `hash` (défaut) : vecteurs locaux, aucun téléchargement. Utile pour la démo.
- `minilm` : `DefaultEmbeddingFunction` de Chroma, modèle **all-MiniLM-L6-v2**.
- `ollama` : `OllamaEmbeddings`, modèle `nomic-embed-text` (ou `AIOPS_EMBED_MODEL`).

```bash
ollama pull nomic-embed-text
```

## Modèle entraîné

La cible est `made_sla` sur les 24 918 incidents clos : le ticket a-t-il respecté son SLA ?
Les entrées sont la catégorie, le symptôme, l'impact, l'urgence, la priorité et le contact.
Découpage stratifié 70 % / 15 % / 15 %. Sur le test (3 738 incidents), la régression
logistique atteint un F1 macro de 0,668, contre 0,388 pour la classe majoritaire.

```bash
python -m src.training.train_sla
```

Le fichier `models/sla_logreg.joblib` est le modèle sauvegardé. `models/metrics.json` est relu par `main.py` et, sur l'écran, dans le bloc « Modèle entraîné ». Ce bloc ne rédige pas la panne en cours.

## Soutenance

Le déroulé de 15 minutes, les phrases de chaque personne et les questions
probables sont dans `SOUTENANCE.md`.

## Lancer

```bash
python main.py --no-llm --auto-approve
```

Depuis un terminal interactif, sans `--auto-approve`, un risque `HIGH`
(échecs SSH répétés) suspend le graphe. La question s'affiche, puis
`O` valide et `n` refuse.

```bash
python main.py --embeddings minilm
python main.py --demo-loop --no-llm --auto-approve
python main.py --deny --no-llm
```

Dashboard :

```bash
streamlit run app.py
```

Le panneau latéral propose quatre scénarios (serveur web lent, brute force SSH,
saturation CPU/mémoire, incident combiné). Les cartes des six agents passent
d'Investigation à Diagnostic, Action, puis Vérifié. Un risque `HIGH` affiche
une alerte rouge avec **Approuver l'action** et **Rejeter** : ces boutons
reprennent le graphe via `Command(resume=...)`. Le graphique CPU/RAM montre
la série observée, puis le CSV écrit dans `runtime/metrics/` quand `is_resolved`
est vrai.

`--demo-loop` retire volontairement l'action métrique au premier passage
pour montrer le retour vers `investigate`. `--deny` simule un refus et
arrête la boucle (escalade). `--ingest-limit` borne le nombre de fiches
UCI indexées (défaut 400). `--rebuild-index` recrée la collection.

Variables utiles : `AIOPS_DATA_DIR`, `AIOPS_CHROMA_DIR`, `AIOPS_DISABLE_LLM`,
`AIOPS_LLM_MODEL` (défaut `qwen2.5:7b`).

## Ce que fait la vérification

`verify` relit `runtime/`. L'incident est traité quand chaque famille encore
ouverte a son fichier : `logs/apache_status.txt` contient `status=active`,
`security/blocklist.txt` contient l'adresse vue dans les logs, et le maximum
de `metrics/cpu_after.csv` est inférieur ou égal à 85 %. Un refus humain
positionne le compteur d'itérations à 3 et sort du graphe.

## Limites

- `systemctl` et `iptables` ne sont pas lancés. L'effet réel est le dossier `runtime/`.
- Le jeu ServiceNow ne contient pas de texte libre : seulement des codes anonymisés.
- Le plafond de trois itérations évite une boucle infinie.
- Sans Ollama, la cause vient du repli local. Les fichiers et la vérification restent les mêmes.
- Le score F1 mesure d'anciens délais. Il n'est pas la cause affichée dans le bloc Diagnostic.
