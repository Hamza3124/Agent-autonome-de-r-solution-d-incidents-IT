# Soutenance — 15 minutes

Groupe : Hamza Essamoudi, Ghita El Hajjouji, Salma Ouahman.
Titre : Agent autonome de résolution d'incidents IT.

Toute la soutenance se fait dans le dashboard. Le terminal n'est qu'un secours.

Avant d'entrer, dans `it_incident_agent` :

```bash
ollama pull qwen2.5:7b
ollama serve
.venv\Scripts\activate
streamlit run app.py
```

Navigateur en plein écran. Scénario **Incident combiné**. Le bouton
« Diagnostic par Ollama (qwen2.5:7b) » reste activé. L'approbation automatique
reste désactivée, pour montrer la pause humaine.

L'écran contient, de haut en bas : les six agents, le risque, l'itération,
la source du diagnostic, la cause, le plan, les tickets ServiceNow, le F1 du
modèle SLA, les preuves logs / métriques / sécurité, puis les courbes.

## Qui parle

| Temps | Qui | Quoi dire |
| --- | --- | --- |
| 0:00–1:30 | Salma | Le problème et l'écran |
| 1:30–4:30 | Ghita | Les trois jeux de données |
| 4:30–9:00 | Hamza | La décision, la boucle, le modèle entraîné |
| 9:00–13:00 | Salma | La démo, puis le bouton Approuver |
| 13:00–15:00 | Hamza | Les limites, puis les questions |

## Salma — ouverture

« Un opérateur reçoit en même temps des erreurs Apache, un CPU au-dessus de 85 %
et une rafale d'échecs SSH. Le système relit ces trois sources, propose une cause
et un plan, et s'arrête si le risque est élevé. Après accord, les fichiers
sont écrits dans le dossier runtime de ce PC. »

Montrer le titre du dashboard et les quatre scénarios, sans lancer tout de suite.

## Ghita — les données

« Trois sources publiques. Loghub : 2 000 lignes Linux et 2 000 lignes Apache.
NAB : 17 séries CloudWatch, 67 740 points, seuil métier à 85 % de CPU.
ServiceNow UCI : 24 918 incidents clos, 11 colonnes.
Le CSV est déjà anonymisé : Symptôme 491, code 6. Il n'y a pas de nom ni d'e-mail.
Le total fait 4,71 Mo. »

Si le professeur demande un exemple : incident `INC0000045`, symptôme `Symptom 72`,
clôture `code 5`.

## Hamza — la décision

« Le graphe a quatre nœuds : investigate, diagnose, execute_action, verify.
S'il reste une famille de preuves sans action, on revient à investigate.
Au troisième passage, on s'arrête. Un risque HIGH déclenche une pause :
l'opérateur approuve ou refuse. »

« À côté des agents, un modèle est entraîné sur l'historique. La cible est
`made_sla` : le ticket a-t-il respecté son délai. 24 918 incidents clos,
découpage 70 / 15 / 15, soit 17 442, 3 738 et 3 738.
La régression logistique, sur le test, a un F1 macro de 0,668,
contre 0,388 si on prédit toujours la classe majoritaire.
L'accuracy passe de 0,634 à 0,681.
Ce modèle ne rédige pas le plan de l'incident en direct :
il estime, à partir de la catégorie et du symptôme, si un ticket du même profil
risque de manquer son SLA. »

Le chiffre est en bas de l'écran, sous « Modèle entraîné ». Ce n'est pas la cause de la panne en cours.

## Salma — la démo

1. Scénario **Incident combiné**, Ollama activé.
2. **Lancer l'investigation** et suivre les six cartes.
3. Lire les quatre indicateurs : risque HIGH, itération 1/3, pas encore résolu, source `qwen2.5:7b` (ou « repli local » si Ollama ne répond pas).
4. Lire la cause, le plan et les trois tickets ServiceNow. En bas, le bloc « Modèle entraîné » donne le F1 0,668.
5. Déplier les preuves : logs, CPU, adresse `150.183.249.110`.
6. Quand le bandeau rouge apparaît, cliquer **Approuver l'action**.
7. Montrer « Résolu : oui » et les courbes Avant / Après.
8. Ouvrir « Fichiers écrits sur ce PC », puis dire : « La courbe Après est le CSV runtime/metrics/cpu_after.csv. Les archives d'origine ne sont pas modifiées. »

Si Streamlit ne s'ouvre pas, dans un second terminal :

```bash
python main.py --no-llm --auto-approve
```

Pour montrer la boucle seulement si le professeur la demande :

```bash
python main.py --no-llm --auto-approve --demo-loop
```

Le premier passage échoue sur les métriques, le second les couvre et conclut résolu.

## Questions probables

**Pourquoi pas d'accuracy sur le diagnostic des logs ?**
Il n'y a pas d'étiquette « bonne cause / mauvaise cause » sur les logs.
Le F1 mesure une autre tâche, le respect du SLA, où l'étiquette existe.

**Le RAG retrouve-t-il une vraie solution ?**
Il retrouve des tickets proches. Leurs textes sont des codes (`Symptom 470`,
`code 1`), pas une procédure écrite.

**Pourquoi ne pas exécuter `systemctl` ?**
Ce PC est sous Windows : ces commandes n'y sont pas, et elles modifieraient
la machine en dehors du projet. La preuve est le dossier `runtime/`, relu
par la vérification.

**Qui a fait quoi ?**
Hamza : diagnostic, graphe, pause humaine, entraînement.
Ghita : parseurs et Chroma.
Salma : état partagé, terminal et dashboard.

## Avant d'entrer

- Lancer Streamlit une fois, jusqu'à l'écran des scénarios.
- Vérifier que le panneau affiche le F1 0,668.
- Le dépôt GitHub du groupe ne contient pas encore ce code.
  Le professeur doit voir la copie locale, ou le dépôt doit être mis à jour avant la séance.
