# Reprise Lenovo — RAG Against the Machine

État vérifié le **2 décembre 2026**, après les premiers tests HTTP réels et
l'ajout des tests automatisés de recherche API. Ce document est une transmission
à l'agent Codex de la machine Lenovo de 42. Il décrit le code présent, pas des
fonctionnalités promises. Relire le code après le dernier pull avant toute édition.

## 1. Point d'arrêt exact et prochaine action

**Nous sommes au bonus 5. `GET /health` et `POST /search` fonctionnent.
`POST /answer` n'est pas encore implémenté.**

La prochaine étape pédagogique est de concevoir puis ajouter la génération de
réponses HTTP : recherche, prompt respectant le budget, Qwen sur CPU, sources
réellement incluses. Charger Qwen au premier besoin et le réutiliser ensuite.
Avant son téléchargement, vérifier espace disque, cache des modèles et RAM.

Ne pas recommencer les bonus 1 à 4. Le bonus 4 est implémenté dans le périmètre
retenu ; sa validation complète sur Lenovo et celle du bonus 3 restent à faire.

Lire dans cet ordre :

1. `tutor_agent_RAG_42.md` et `subject.pdf`, notamment pages 20 et 23.
2. Ce document, puis les passages actuels du README sur les bonus et mesures.
3. `src/api_models.py`, `src/api_service.py`, `src/api.py`, leurs tests.
4. `src/cli.py` (`answer`, `answer_dataset`), `src/generator.py`,
   `src/prompting.py` : réutiliser cette logique pour la réponse HTTP.
5. Services d'indexation, de retrieval et de cache listés ci-dessous.

`bonus_rag.md`, `roadmap.md`, `bonus3_architecture.md` et les notes Lenovo
historiques apportent du contexte, mais certaines sections sont anciennes.
Leur mention « API non commencée » ne décrit plus l'état présent.

## 2. Mode de collaboration avec Adrien

- Expliquer en français, code/docstrings et README en anglais.
- Garder l'attitude de professeur : pourquoi, notion, petite modification,
  expérience, analyse de la sortie réelle. Ne pas confondre succès et compréhension.
- Par défaut Adrien recopie lui-même le code de production. Il a autorisé
  explicitement l'agent à ajouter et exécuter les tests ; ne pas en déduire une
  autorisation générale pour réécrire toute l'architecture.
- Adrien exécute les essais réels CLI/modèles/HTTP ; lui fournir les commandes.
- Aller au nécessaire pour terminer le sujet. LRU, limite de capacité, cloud,
  frontend, streaming et authentification ne sont pas explicitement exigés.
- Ne pas faire de commit/push, changer de branche, écraser du travail ou supprimer
  des fichiers sans demande/autorisation adaptée. Le nettoyage final doit être
  préparé et expliqué, pas exécuté aveuglément.
- Le README doit rester en anglais. Toutes les informations spécifiques aux
  bonus sont regroupées sous `## Bonus instructions`, après la partie mandatory.
- Les exemples du README doivent être des commandes CLI explicites, comme le
  mandatory : pas de scripts Python intégrés avec `<<'PY'`, pas de boucles shell
  ou de variables obscures pour présenter les bonus au jury.

## 3. Exigences du sujet et état général

Le mandatory doit être validé avant l'évaluation des bonus. Contraintes de
performance : indexation complète ≤ 5 minutes, recherche de 200 questions
≤ 90 secondes, Recall@5 docs ≥ 80 %, code ≥ 50 %. Ne pas présenter un ancien
résultat Mac/GPU comme une validation Lenovo CPU.

Chaque bonus vaut un point et doit fonctionner sur une machine campus CPU-only :

| Bonus | État actuel |
| --- | --- |
| 1. Embeddings sémantiques | MiniLM CPU, segmentation, pooling, normalisation, persistance, recherche implémentés. |
| 2. Hybride | Fusion RRF pondérée BM25 + MiniLM implémentée. |
| 3. Incrémental | Manifests, chunks/vecteurs réutilisés, générations et CLI fonctionnels sur petit corpus ; benchmark complet à faire. |
| 4. Cache | Statistiques BM25 et résultats des trois méthodes persistés, testés et mesurés sur petit corpus ; mesures complètes et démarrage BM25 à faire. |
| 5. HTTP local | Santé et recherche opérationnelles ; génération de réponses à ajouter. |

Le sujet du bonus 5 demande une API locale permettant de rechercher dans
l'index ET de répondre aux questions. FastAPI, les noms de routes, le port et
la route de santé sont nos choix d'implémentation, pas des prescriptions du PDF.

## 4. Installation et transfert sur Lenovo

Le développement récent a été fait sur MacBook M2, 16 Gio RAM. Il ne restait
qu'environ 6,3 Gio libres au contrôle : décision de ne pas réencoder tout le
corpus sur Mac. Les chiffres ci-dessous ne décrivent pas la machine Lenovo.

- Recréer la `.venv` sur Ubuntu ; ne pas transférer la `.venv` macOS.
- Le projet exige Python `>=3.12,<3.13`. Utiliser `uv sync` et le lockfile.
- Sur Linux/Windows, la source uv de torch est l'index CUDA 13.0 ; cela ne force
  pas l'usage du GPU. MiniLM utilise CPU ; l'API Qwen doit passer `device="cpu"`.
  Ne pas changer le lockfile sans diagnostic si l'installation échoue.
- Les corpus, datasets, poids, index, caches et moulinette sont ignorés par Git.
  Ils ne réapparaîtront donc pas simplement après `git pull`.
- Les chemins sources du corpus officiel doivent rester
  `data/raw/vllm-0.10.1/...` pour les évaluations de provenance.

Depuis la racine du dépôt Lenovo :

```bash
git status --short
uv sync
df -h .
free -h
uv run python -m pytest -q
make lint
```

Préparer les archives et datasets selon le README :
`data/raw/vllm-0.10.1`, `data/datasets/AnsweredQuestions` et
`data/datasets/UnansweredQuestions`. Installer la moulinette Ubuntu fournie
avec le sujet selon le README. Ne pas la remplacer par une version inventée.

### Travail non encore enregistré au moment de cette transmission

Le dernier commit observé est `349cd50`, intitulé
`Implementation of the fondation of bonus 5 create a local HTTP API server`.
Ce n'est pas une instruction de checkout : vérifier l'état réel après transfert.

Avant la création de ce document, `git status --short` montrait :

```text
 M pyproject.toml
 M src/api.py
 M uv.lock
?? src/api_service.py
?? tests/test_api.py
?? tests/test_api_service.py
```

**Important : ces modifications, ainsi que ce fichier de transmission, doivent
être transférées/commitées par Adrien avant de compter sur un pull Lenovo.**
Ne pas oublier les fichiers non suivis ; ne pas écraser leur contenu avec une
ancienne version. Aucun commit ni push n'a été exécuté par l'agent ici.

## 5. Architecture existante à réutiliser

### Indexation, générations et recherche

- `src/manifest.py` : chemins relatifs et empreintes SHA-256 du texte lu ;
  comparaison unchanged/added/modified/deleted, versions et taille des chunks.
  Détection par contenu, pas par seule taille de fichier.
- `src/incremental.py` : redécouper seulement fichiers ajoutés/modifiés,
  supprimer ceux des fichiers supprimés, réutiliser les autres ; remappage
  des positions de chunks.
- `src/semantic_incremental.py` : conserver les lignes de vecteurs réutilisables,
  mettre à jour leurs références et encoder uniquement les nouveaux segments.
  Changement de modèle/révision/token budget invalide ; batch size seul n'invalide
  pas les vecteurs.
- `src/generations.py` : manifest, chunks et vecteurs préparés dans
  `processed/generations/<id>/`, validation avant activation ; remplacement de
  `processed/current.json`. Les anciennes générations restent sur disque.
- `src/indexing_service.py` : première génération, mise à jour et reconstruction
  complète ; `src/cli.py` expose `index_incremental --force_rebuild=True`.
- `src/retrieval.py` : `SearchRetriever` Protocol et `load_retriever()` commun.
  Charge une génération cohérente ou les chemins legacy sans `current.json`.
  Ne pas masquer une génération corrompue par un retour aux anciennes données.

MiniLM : `sentence-transformers/all-MiniLM-L6-v2`, révision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU float32, fenêtres sans overlap
de 256 tokens avec spéciaux, masked mean pooling, normalisation L2, 384 dimensions.
Score du chunk = maximum des scores de ses segments. Les bornes retournées
restent celles du chunk original, pas celles des fenêtres de tokens.

Hybride : RRF, `candidate_k=20`, `rank_constant=0`, poids BM25 0,65 / MiniLM 0,35
dans le chargeur actuel. Ne pas additionner directement BM25 et cosinus.
BM25 filtre les scores non positifs ; le sémantique peut retourner des scores
négatifs. `k` est un maximum, pas une obligation de retourner k sources.

### Cache livré, sans LRU

- `src/index_cache.py` : métadonnées et statistiques BM25 validées, sauvegarde
  JSON temporaire puis remplacement, restauration sans constructeur BM25.
- `src/lexical_cache_service.py` : restaurer si compatible, sinon reconstruire ;
  métadonnées génération, tokenizer, bibliothèque, k1, b, epsilon.
- `src/query_cache.py` : `SearchCacheKey`, `SearchCacheEntry`, SHA-256 d'un JSON
  déterministe, sauvegarde/chargement avec identité interne vérifiée.
- `src/query_cache_service.py` : paramètres lus sur les vrais retrievers,
  `CachedSearchRetriever`, vérification chunks/sources/doublons, miss/recalcul,
  résultats vides cachés ; échec d'écriture du cache non fatal à la recherche.
- Dossiers : `<processed>/cache/bm25/<generation_id>.json` et
  `<processed>/cache/queries/<digest>.json`.
- Clé : génération, question exacte, méthode, k, versions et paramètres.
  L'ordre des clés d'un dictionnaire ne change pas le digest ; l'ordre de la
  liste des résultats a un sens et doit rester décroissant par score.
- Les index legacy sans génération ne sont pas couverts par ces caches.
- Le chargeur initialise encore retrievers/index/MiniLM avant de consulter les
  résultats : un hit évite la recherche mais pas le chargement du modèle.
- Pas de limite de capacité, LRU, TTL, désactivation CLI ou nettoyage automatique.
  Ces ajouts ont été volontairement reportés, sans être déclarés exigés du sujet.
- Pas de cache des réponses Qwen. Ne pas confondre caches disque applicatifs,
  cache des poids Hugging Face et caches du système d'exploitation.

## 6. Bonus 5 : ce qui fonctionne déjà

### Modèles et service

`src/api_models.py` :

- `QuestionRequest` : question non blanche, texte conservé exactement,
  méthode Literal bm25/semantic/hybrid par défaut bm25, k entier strict 1..20
  par défaut 5. La limite 20 est un choix de l'API, pas du sujet.
- `SearchResponse` : question, méthode, `list[ScoredChunk]`.
- `AnswerResponse` : question, méthode, réponse texte, `list[MinimalSource]`.
  Ce dernier modèle existe mais aucune route de réponse ne l'utilise encore.

`src/api_service.py` : `ApiService(processed_dir)` charge BM25 une fois ;
les autres méthodes sont ajoutées au premier besoin dans `self.retrievers`.
`search(QuestionRequest)` renvoie `SearchResponse`. Un `threading.Lock` sérialise
chargement et recherche et protège les objets et écritures de cache via ce service.
Le lock est libéré même en cas d'erreur.

Limites assumées : le sémantique et l'hybride peuvent charger chacun MiniLM ;
chaque méthode sélectionne sa génération au moment de son premier chargement.
**Ne pas réindexer pendant l'exécution du serveur ; le redémarrer après mise à
jour.** Pas de rechargement automatique livré. Utiliser un seul processus Uvicorn.

### Application et commandes réellement utilisées

`src/api.py` : FastAPI, `lifespan` charge `ApiService` au démarrage et le retire
de `app.state` à l'arrêt ; chemin via `RAG_PROCESSED_DIR`, défaut `data/processed`.
Ce défaut peut charger le corpus complet legacy : ce cas a été observé puis
corrigé pour la démonstration en spécifiant le chemin du petit corpus.

```bash
RAG_PROCESSED_DIR=data/output/experiments/incremental/cli_manual/processed \
uv run uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Dans un second terminal :

```bash
curl -i http://127.0.0.1:8000/health

curl -i http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question":"Which port does the HTTP server listen on?","method":"bm25","k":3}'

curl -i http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question":"Which port does the HTTP server listen on?","method":"semantic","k":3}'

curl -i http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question":"Which port does the HTTP server listen on?","method":"hybrid","k":3}'

curl -i http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question":"   ","method":"bm25","k":3}'
```

Résultats réels Mac : santé 200, trois méthodes 200, question blanche 422.
Le petit corpus actif contient server.txt (port 9000), cache.txt et tls.txt.
Sémantique : server 0,7918179 ; tls 0,1012922 ; cache -0,0335488.
Hybride : server 1 ; cache 0,4416667 ; tls 0,175.
BM25 : server 2,3269388 ; cache 0,1748445 (2 résultats pour k=3).

Les chemins et index de démonstration ne sont pas versionnés : s'ils sont absents
sur Lenovo, préparer un petit corpus équivalent et une génération ou employer le
nouveau dossier complet une fois construit. Ne pas annoncer ces mêmes scores
sur un corpus différent. `/docs` expose la documentation interactive.

Les réponses HTTP sont envoyées au client, pas automatiquement enregistrées
comme sorties CLI. Les résultats peuvent être persistés par le cache.
Pour sauvegarder une réponse utiliser `curl -o <fichier>` sans `-i` pour ne pas
inclure les en-têtes dans le JSON. Arrêt du serveur : Ctrl+C.

### Tests déjà exécutés, sans extrapolation

- Avant les fichiers API : suite complète **552 tests passent, 58,98 s** ;
  `make lint` réussi sur **111 fichiers Python**.
- Après recherche API : **25 tests passent en 0,36 s**, dans
  `tests/test_api.py` et `tests/test_api_service.py`.
- Flake8/Mypy ciblés passent sur `src/api.py`, `src/api_models.py`,
  `src/api_service.py` et ces deux tests (5 fichiers).
- **La suite complète n'a pas été relancée après ces ajouts API.** Ne pas
  présenter une addition arithmétique des compteurs comme une exécution réelle.
- `httpx>=0.29.0` a été ajouté en dépendance dev (avec mise à jour du lockfile).
  FastAPI/Starlette émet un avertissement : utilisation de `httpx` par TestClient
  dépréciée au profit de `httpx2`. Les tests passent ; traiter si nécessaire
  après inspection des versions, ne pas masquer l'avertissement aveuglément.
- Versions installées rapportées : FastAPI 0.165.0, Uvicorn 0.55.0.

## 7. Travail restant pour terminer l'API

- [ ] Lire et expliquer la logique actuelle de `RagCli.answer()` et
  `build_budgeted_prompt()`. Favoriser un service réutilisable, pas un subprocess
  qui exécute la CLI depuis une route HTTP.
- [ ] Ajouter à `ApiService` une génération lazy, conservée après le premier
  chargement. Utiliser `Generator(..., device="cpu")` explicitement.
- [ ] Conserver le budget existant (par défaut total 4096, sortie 256), la
  sélection d'un préfixe de chunks complets et les sources réellement incluses.
- [ ] Ajouter la réponse explicite d'insuffisance de preuves, sans charger Qwen
  inutilement si aucune source n'est exploitable ; distinguer « aucun résultat »
  et « aucun passage ne tient dans le budget ».
- [ ] Éviter un verrou non réentrant pris deux fois : `answer()` ne doit pas
  appeler `self.search()` en possédant déjà `self.lock`. Prévoir une méthode
  interne appropriée ou une orchestration explicite.
- [ ] Ajouter `POST /answer` avec `QuestionRequest` et `AnswerResponse`, erreurs
  HTTP structurées ; ne pas exposer les détails internes d'erreurs modèle/disque.
- [ ] Tester chargement unique Qwen, succès, budget, absence de preuves, erreur
  de génération et libération du verrou, puis réaliser un vrai appel CPU.
- [ ] Vérifier que les contrats CLI mandatory et le parcours de génération
  existants restent fonctionnels après éventuelle extraction de service.
- [ ] Documenter serveur, environnement, snapshot, routes, exemples curl,
  démarrage lent au premier appel et limites dans la section Bonus du README.
- [ ] Relancer suite complète et `make lint`, puis essais HTTP CPU sur Lenovo.

## 8. Mesures Mac à conserver telles quelles

Déjà documentées dans le README : microbenchmark du 2 décembre, MacBook M2,
16 Gio, CPU, trois chunks, une question fixe, k=3, modèle échauffé, vingt
répétitions alternant calcul direct et lecture du cache. Cache temporaire isolé.

| Méthode | Chargement (s) | Miss + sauvegarde (ms) | Calcul médian (ms) | Hit médian (ms) | Rapport calcul/hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 2,6302 | 3,225 | 0,048 | 0,149 | 0,32x |
| Sémantique | 2,6646 | 7,959 | 3,217 | 0,160 | 20,12x |
| Hybride | 2,5885 | 5,503 | 3,657 | 0,419 | 8,73x |

Résultats ordonnés et scores identiques. BM25 est plus lent avec cache sur ce
petit corpus : surcoût lecture/validation supérieur au calcul économisé.
Ne pas annoncer un gain général, ni attribuer au cache BM25 des statistiques
le ratio du cache de résultats. Chargement mesuré après imports ; miss unique,
pas une médiane. Pas de purge des caches OS.

CLI sémantique dans trois processus : 4,10 s miss, 2,50 et 2,95 s hits.
Mesures préliminaires sensibles au démarrage et au cache OS, pas une garantie.

Historique corpus complet : BM25 Recall@5 docs 81 %, code 66,67 % ; hybride
83 % / 64,65 % ; sémantique 66 % / 41,41 %. Paramètres choisis sur données
publiques, sans holdout indépendant. Ancienne indexation sémantique : 306,22 s
CPU ; ne pas prétendre qu'elle respecte le plafond de 300 s du mandatory.

## 9. Plan de benchmarks complets Lenovo avant rendu

### 9.1 Préparer les mesures et la provenance

- [ ] Noter machine, CPU, RAM, OS, Python/torch, batch size, version de code,
  corpus, nombre de fichiers/chunks/segments et état initial des caches.
- [ ] Garder le corpus original et les index de référence. Isoler les nouvelles
  mesures sous `data/output/experiments/lenovo_full/`.
- [ ] Utiliser GNU `/usr/bin/time -v` pour durée, maximum RSS ; `du -sh` pour
  taille persistée. Ne pas confondre celle-ci avec le pic temporaire ou la RAM.
- [ ] Conserver logs et résultats utiles localement avant nettoyage ; ajouter
  les synthèses en anglais au README avec provenance et limites.

### 9.2 Mandatory d'abord

```bash
/usr/bin/time -v uv run python -m src index \
  --raw_dir data/raw/vllm-0.10.1 \
  --processed_dir data/processed \
  --max_chunk_size 2000

/usr/bin/time -v uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --processed_dir data/processed \
  --method bm25 \
  --save_directory data/output/lenovo_mandatory/UnansweredQuestions \
  --k 5

/usr/bin/time -v uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --processed_dir data/processed \
  --method bm25 \
  --save_directory data/output/lenovo_mandatory/UnansweredQuestions \
  --k 5

./moulinette evaluate_student_search_results \
  data/output/lenovo_mandatory/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5 --max_context_length 2000 --threshold 0.80

./moulinette evaluate_student_search_results \
  data/output/lenovo_mandatory/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 5 --max_context_length 2000 --threshold 0.50
```

Vérifier effectivement le nombre de questions : les datasets publics observés
ont 100 docs et 99 code. Deux timings séparés ne prouvent pas à eux seuls la
contrainte d'une exécution de 200 questions. Préparer un jeu de timing de 200
questions avec identifiants uniques ; si une question est répétée pour compléter,
le documenter et garder cette duplication hors de l'évaluation recall.
Ne pas utiliser les réponses de référence pour alimenter le retriever.

Tester aussi la génération mandatory sur CPU et les contrats de sortie. La
commande `answer_dataset` accepte `--device cpu`, tandis que `answer` n'expose
pas encore ce paramètre dans sa signature actuelle. Ne pas inventer l'option.

### 9.3 Génération complète et incrémental

```bash
/usr/bin/time -v uv run python -m src index_incremental \
  --raw_dir data/raw/vllm-0.10.1 \
  --processed_dir data/output/experiments/lenovo_full/processed \
  --batch_size 32

du -sh data/output/experiments/lenovo_full/processed
```

- [ ] Première construction : mesurer, relever compteurs et taille de la
  génération. MiniLM doit être CPU ; ne pas inclure un téléchargement initial
  dans une comparaison sans le signaler.
- [ ] Même commande sans changement : aucun segment réencodé. Le code charge
  encore MiniLM, relit/hash les sources et publie une nouvelle génération.
- [ ] Modifier un fichier en conservant sa copie originale **hors du corpus** ;
  une sauvegarde `.txt`/`.md` placée dans raw serait aussi indexée.
- [ ] Relancer et mesurer : un modified, seules ses données recalculées.
  Tester aussi ajout et suppression sur fichiers de démonstration isolés.
- [ ] Vérifier provenance, vecteurs réutilisés, égalité avec reconstruction
  complète (comparaison avec tolérance float adaptée si nécessaire).
- [ ] Restaurer le fichier original et réindexer avant recall et rendu.
- [ ] Tester `--force_rebuild=True` et conserver la possibilité de comparer
  l'état incrémental précédent avec sa reconstruction. Ne pas conclure à
  l'équivalence à partir du seul message « completed ».
- [ ] Attention : les générations s'accumulent ; mesurer une génération et
  l'ensemble du dossier séparément avant d'en supprimer d'anciennes.

### 9.4 Recall et temps des trois méthodes

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --processed_dir data/output/experiments/lenovo_full/processed \
  --method hybrid \
  --save_directory data/output/experiments/lenovo_full/hybrid/UnansweredQuestions \
  --k 5
```

Répéter pour `bm25` et `semantic` avec dossiers distincts, puis pour le dataset
code. Ajouter `/usr/bin/time -v` selon la mesure et évaluer chaque sortie avec
la moulinette, seuil docs 0,80 et code 0,50. Sur génération active, le chargeur
sélectionne l'index sémantique correspondant sans chemin externe.

### 9.5 Cache complet : trois coûts distincts

1. **Cache de statistiques BM25** : comparer construction et restauration sur
   les mêmes chunks complets, même version et paramètres. Le cache des résultats
   ne doit pas masquer le calcul dans cette comparaison. Mesurer aussi la CLI
   complète et ses chargements, sans annoncer uniquement le temps interne.
2. **Cache de résultats** : modèle chargé une fois, comparer calcul direct,
   miss+sauvegarde et hits sur toutes les questions des datasets. Vérifier
   sources, ordre et scores. Nouvelle génération/question/k/configuration : miss.
3. **Serveur HTTP** : distinguer démarrage, première requête (chargement lazy
   éventuel) et requêtes répétées. Ne pas attribuer au seul cache le bénéfice
   du maintien du modèle en mémoire.

Le script suivant peut déjà mesurer une question sur le corpus complet :

```bash
uv run python -m notes.bonus.bonus_benchmark_query_cache \
  --method semantic \
  --processed_dir data/output/experiments/lenovo_full/processed \
  --repeats 20
```

**Il ne parcourt pas le dataset** : `repeats` répète la même question. Son
extension à un dataset entier reste à réaliser si nécessaire pour les mesures.
Répéter aussi bm25/hybrid. Ne pas supprimer tous les caches et appeler ensuite
cela une comparaison isolée du seul cache BM25. Définir précisément ce qui est
chaud/froid, alterner/répéter les essais et ne pas promettre un gain non mesuré.

### 9.6 Démonstration HTTP finale

- [ ] Démarrer avec le dossier complet ou un petit corpus pour la démo rapide,
  `--host 127.0.0.1`, un processus, CPU explicite pour Qwen.
- [ ] Santé, recherche trois méthodes, répétition, entrée invalide, réponse
  sourcée Qwen réelle, absence de preuves et erreur attendue.
- [ ] Vérifier conservation des objets entre appels et stabilité mémoire.
- [ ] Redémarrer après changement de génération, documenter cette politique.
- [ ] Valider un arrêt propre et une nouvelle installation/reprise.

## 10. Nettoyage et revue avant push final

**Le nettoyage n'a pas été exécuté.** Préparer une liste des éléments à enlever
et préserver les résultats nécessaires à la soutenance avant toute suppression.

- [ ] Relire `git status --short`, `git diff`, `git diff --cached` ; vérifier que
  les nouveaux modules/tests et `uv.lock` sont bien inclus dans le commit prévu.
- [ ] Aucun poids de modèle, `.venv`, corpus, dataset, `.pt`, index JSON, cache,
  réponse générée ou secret ne doit être ajouté au dépôt par erreur.
- [ ] Vérifier les fichiers déjà suivis avec `git ls-files` : `.gitignore` ne
  retire pas rétroactivement les gros fichiers suivis.
- [ ] Contrôler archives et binaires fournis, dont d'éventuels
  `moulinette-ubuntu`, dossiers d'extraction et variantes de noms non couvertes
  par les motifs actuels. `subject.pdf` et la documentation utile sont à garder.
- [ ] Conserver les `.gitkeep` utiles dans data ; ne pas supprimer `src/`,
  `tests/`, `notes/` ou les fichiers pédagogiques pour « faire propre » sans
  décision explicite d'Adrien. Leur absence d'import par la CLI est voulue.
- [ ] Enlever les seuls artefacts temporaires approuvés : anciennes sorties,
  caches corrompus `.bak`, fichiers `.tmp`, générations redondantes. Ne pas
  enlever la génération active ou les index nécessaires à la démonstration.
- [ ] `make clean` supprime les caches Python/mypy/pytest ; il ne nettoie pas
  les index et générations sous data. Le lancer seulement au moment approprié.
- [ ] Chercher chemins `/Users/...` codés en dur, secrets, imports inutilisés,
  fonctions obsolètes et documentation contredisant le code ; corriger sans
  refactorisation générale ni suppression de tests valides.
- [ ] Actualiser README : bonus 5 fini seulement après vraie réponse HTTP CPU,
  commandes exécutables, modèles/téléchargements, résultats Lenovo séparés de
  ceux du Mac, limites et mention de l'aide IA.
- [ ] Actualiser `bonus_rag.md` et `roadmap.md` pour éviter leurs anciennes
  priorités/dates. Ce fichier sera aussi à actualiser si le point d'arrêt change.
- [ ] Exécuter `uv sync`, suite complète, `make lint` et parcours de démo final.
  Noter les résultats réellement observés, pas des compteurs supposés.
- [ ] Préparer un diff final lisible et un nom de commit. Adrien contrôle et
  autorise les commits/push ; aucun push automatique n'est demandé ici.

## 11. Première réponse attendue de l'agent Lenovo

Après audit rapide du checkout et de ce document : expliquer en français que
la recherche API est terminée et testée, que la route `/answer` reste à faire,
proposer le petit incrément suivant avec explication de la réutilisation Qwen et
du verrou, puis reprendre avec Adrien. Ne pas relancer d'emblée une longue
indexation ni télécharger un modèle avant d'avoir vérifié les ressources et
les fichiers disponibles. Garder les benchmarks complets comme validation
obligatoire avant rendu, pas comme fonctionnalité déjà validée sur Lenovo.
