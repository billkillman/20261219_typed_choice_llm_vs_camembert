# Un petit LLM ouvert à choix typé et probabilités calibrées peut-il rivaliser avec un CamemBERT fine-tuné sur 77 intentions françaises proches, selon le nombre d'étiquettes par classe ?

> **En bref.** Les chiffres ne permettent pas de trancher entre décision typée par petit LLM et encodeur fine-tuné : l'encodeur est à peine entraîné et le contrôle positif du LLM a échoué. Seule la mise en œuvre est exercée. macro-F1 : 0,125 [0,0865 ; 0,174] pour Décision typée par petit LLM (zéro-shot), contre 0,0245 [0,00236 ; 0,0462] pour CamemBERT fine-tuné (5 ex./classe) (120 exemples de test, échelle réduite, chiffres indicatifs).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

On veut savoir si un petit modèle de langage ouvert, à qui l'on donne simplement la liste des 77 intentions possibles, sait classer des messages clients en français aussi bien qu'un modèle CamemBERT entraîné sur des exemples étiquetés. Le modèle de langage ne rédige pas de réponse libre : il donne une probabilité à chaque intention de la liste, comme s'il répondait à un QCM, puis ces probabilités sont ajustées pour être fiables. On compare la qualité (macro-F1), la fiabilité des probabilités (ECE) et le temps de réponse, en faisant varier le nombre d'exemples étiquetés fournis à CamemBERT. La comparaison indique à partir de combien d'exemples par classe l'entraînement d'un encodeur devient préférable, et à quel prix en temps de calcul se fait l'approche sans entraînement.

**Hypothèse testée.** Un LLM ouvert de 1,7 Md de paramètres, utilisé en décision typée zéro-shot (choix parmi 77 libellés, probabilités par libellé), atteint un macro-F1 supérieur à celui d'un CamemBERT-base fine-tuné avec 5 exemples par classe, mais reste au moins 5 points de macro-F1 sous CamemBERT entraîné sur toutes les étiquettes ; son ECE après calibration par température est inférieure à 0,05 ; sa latence par exemple est au moins 20 fois supérieure à celle de l'encodeur.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | Classifieur CamemBERT-base fine-tuné | Décision typée à choix contraint par petit LLM |
| **Principe** | Encodeur français avec tête de classification, fine-tuné en supervisé sur 5 puis 20 exemples par classe, puis sur tout le train. | Le LLM reçoit le texte et la liste fermée des libellés ; la sortie n'est pas du texte libre mais une distribution de probabilités sur les libellés, obtenue par log-vraisemblance de chaque libellé, puis calibrée. Aucun entraînement. |
| **Mise en œuvre** | transformers AutoModelForSequenceClassification sur almanach/camembert-base, 77 classes, lr 5e-5 (3e-5 pour le plein jeu), batch 32, 10 époques à 5 et 20 exemples par classe, 4 au plein jeu, max_length 64, sélection du meilleur point sur un split validation prélevé dans le train ; calibration par température sur ce split ; sous-échantillons stratifiés tirés avec la graine du moteur. | Équivalent ouvert du principe « choice » : prompt (instruction + 77 libellés nommés issus de mteb/banking77 + énoncé français), préfixe de taxonomie mis en cache (past_key_values), score de chaque libellé par somme des log-probabilités de ses tokens (normalisée par la longueur), softmax sur les 77 libellés, température ajustée sur le split validation, confiance = probabilité max. bfloat16 sur GPU, float32 sur CPU. Mode zéro-shot, sans exemples. Libellés en anglais, énoncés en français (écart assumé). |
| **Modèles** | [`almanach/camembert-base`](https://huggingface.co/almanach/camembert-base) | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>DeepPavlov/banking77_fr"] --> S["Même découpage<br/>120 exemples de test"]
    S --> R["Référence<br/>Classifieur CamemBERT-base fine-tuné"]
    S --> N["Nouvelle approche<br/>Décision typée à choix contraint par petit LLM"]
    R --> M["Mêmes métriques<br/>macro-F1, accuracy, ECE 15 intervalles, après calibration, top-5 accu…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`DeepPavlov/banking77_fr`](https://huggingface.co/datasets/DeepPavlov/banking77_fr) (configuration `default`), évaluation sur le découpage `test` (120 exemples). Jeu français de services financiers à classes nombreuses et proches (77) avec assez d'exemples par classe (~130) pour tracer une courbe selon le budget d'étiquettes ; il permet de comparer encodeur fine-tuné et décision typée sur des classes voisines (carte, virement, frais).
- **Écarts avec des données réelles** : Traduction automatique donc français plus propre ; énoncés courts, pas d'e-mails ni de pièces jointes ; 77 classes plates sans hiérarchie (cohérence motif/sous-motif non mesurée), contre ~300 classes en arbre ; libellés en anglais ; classes presque équilibrées ; licence à valider.
- **Déroulé** : Les énoncés viennent de DeepPavlov/banking77_fr (77 intentions de services financiers) et les noms de classes de mteb/banking77, après un contrôle de l'ordre par comparaison des effectifs. On met de côté 10 % du train, par classe, pour la validation. L'évaluation porte sur un sous-échantillon stratifié du test (1000 énoncés à l'échelle complète), commun à toutes les approches et limité aux textes réellement traités par le LLM dans son budget de temps. CamemBERT-base est fine-tuné à 5 et 20 exemples par classe puis sur tout le train ; on garde la meilleure époque sur la validation, puis on le calibre par température. Le LLM (Qwen3-1.7B) note les 77 libellés par log-vraisemblance moyenne, en une seule passe grâce à un masque d'attention et au cache du préfixe, puis il est calibré par température sur la validation. Les mesures sont : macro-F1, accuracy, top-5, ECE à 15 intervalles, macro-F1 des classes rares et latence en lot de 1, avec IC bootstrap à 95 %, test de McNemar et contrôle de l'ordre des libellés.
- **Deux échelles, un seul code** : l'échelle réduite (120 exemples, CPU, 9 min) valide la mécanique ; l'échelle complète n'a pas été exécutée (approches ou métriques différentes de celles de l'échelle réduite) : résultats indicatifs.

![À gauche, le nombre de textes d'entraînement par classe, classes triées](figures/data_overview.png)

*À gauche, le nombre de textes d'entraînement par classe, classes triées : la répartition est presque équilibrée. À droite, la longueur des énoncés en mots : ce sont des messages courts.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| macro-F1 ★ | Moyenne du F1 de chaque classe, pour que chaque intention compte autant, quelle que soit sa fréquence. | plus haut |
| accuracy | Part des messages classés dans la bonne intention. | plus haut |
| ECE (15 intervalles, après calibration) | Écart moyen entre la confiance affichée par le modèle et son taux de réussite réel. | plus bas |
| latence moyenne par texte (ms) | Temps moyen pour classer un message traité seul, en millisecondes. | plus bas |
| top-5 accuracy | Part des messages dont la bonne intention figure parmi les 5 plus probables. | plus haut |
| macro-F1 des classes rares | Macro-F1 restreint aux 10 % d'intentions les moins représentées dans le train. | plus haut |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | macro-F1 ★ ↑ | accuracy ↑ | ECE (15 intervalles, après calibration) ↓ | top-5 accuracy ↑ | macro-F1 des classes rares ↑ | latence moyenne par texte (ms) ↓ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|
| CamemBERT fine-tuné (5 ex./classe) (référence) | 0,0245 [0,00236 ; 0,0462] | 0,05 [0,0167 ; 0,0917] | **0,0225 [0,00231 ; 0,0643]** | 0,15 [0,0917 ; 0,225] | 0 [0 ; 0] | **35,5 [32,9 ; 39,3]** | 32,8 |
| Décision typée par petit LLM (zéro-shot) (nouvelle approche) | **0,125 [0,0865 ; 0,174]** | **0,175 [0,108 ; 0,25]** | 0,1 [0,0389 ; 0,174] | **0,325 [0,242 ; 0,417]** | **0,208 [0 ; 0,333]** | 2,51e+03 [2,5e+03 ; 2,53e+03] | 2,53e+03 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à maximiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 120 exemples de test.*

![Macro-F1 de CamemBERT selon le nombre d'exemples étiquetés par classe](figures/budget_curve.png)

*Macro-F1 de CamemBERT selon le nombre d'exemples étiquetés par classe (barres : IC 95 %), face au LLM sans entraînement (tirets et bande). Le croisement indique à partir de quel budget l'encodeur fait mieux.*

![Confiance affichée et taux de réussite réel, par tranche de confiance. Les points sur la…](figures/reliability.png)

*Confiance affichée et taux de réussite réel, par tranche de confiance. Les points sur la diagonale signalent des probabilités fiables ; les traits pointillés montrent l'état avant calibration.*

![Chaque point est une classe](figures/per_class_f1.png)

*Chaque point est une classe (taille : nombre de textes de test). Au-dessus de la diagonale, le LLM fait mieux que CamemBERT pour cette classe.*

**Lecture** (confiance moyenne). À l'échelle réduite (substitut de 0,6 Md sur CPU, 120 textes de test, encodeur entraîné 2 époques sur 5 exemples par classe), le LLM atteint un macro-F1 d'environ 0,12 contre 0,02 pour CamemBERT, avec une ECE de 0,10 et une latence d'environ 2,5 s contre 33 ms. Ces chiffres ne permettent pas de trancher : l'encodeur est quasi non entraîné, le contrôle positif du LLM a échoué (0 %), et les échantillons sont minuscules. L'hypothèse (LLM de 1,7 Md, plein jeu, ECE sous 0,05) n'est pas testée. La source, un benchmark éditeur sans comparaison à un encodeur fine-tuné, n'est pas reproduite.

## Ce qu'il faut retenir

**Réserves**

- Le LLM a échoué à reconnaître des demandes évidentes : son niveau mesuré reflète au moins en partie un score de décision peu discriminant sur un petit modèle. Il ne dit presque rien de ce que ferait un LLM de 1,7 Md bien paramétré.
- L'encodeur est loin de son niveau réel avec peu d'étiquettes. L'avantage apparent du LLM n'est pas fiable, et l'écart réel en faveur de l'encodeur est sans doute bien plus grand.
- Les écarts de macro-F1, d'ECE et d'accord entre ordres ne sont pas distinguables du bruit. Ils ne permettent pas de conclure sur la calibration ni sur la sensibilité à l'ordre.

**Limites**

- Jeu traduit automatiquement, aux énoncés courts, à 77 classes plates et presque équilibrées : loin de messages réels longs, structurés en motif et sous-motif et déséquilibrés.
- Les libellés sont en anglais et sans description, alors que les messages sont en français. Cela pénalise probablement le LLM par rapport à une taxonomie interne décrite.
- À l'échelle réduite, CamemBERT est très peu entraîné (2 époques à 5 exemples par classe), son macro-F1 n'est donc pas représentatif de l'échelle complète ; de même, le substitut 0,6 Md ne représente pas le modèle de 1,7 Md.
- La température du LLM est ajustée sur peu d'exemples. L'ECE mesurée sur 100 à 1000 textes reste bruitée, comme le montrent ses intervalles de confiance.
- En phase interne, le service renvoie une confiance déclarée et non des log-probabilités : ses probabilités ne se comparent pas directement à celles de la version locale.

**Pistes d'amélioration**

- Le rapport de latence mesuré concerne le substitut sur CPU, pas la configuration visée ; il n'indique qu'un ordre de grandeur.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `text` | string | Texte du message ou de l'e-mail, anonymisé |
| `reason` | string | Libellé du motif (niveau 1) |
| `sub_reason` | string | Libellé du sous-motif (niveau 2, feuille) |
| `sub_reason_description` | string | Description courte du sous-motif donnée aux annotateurs |
| `received_at` | datetime | Date de réception, pour le découpage temporel |
| `channel` | string | Canal (e-mail, chat, formulaire) |

Volume conseillé : Au moins 15 000 textes étiquetés, 30 par sous-motif au minimum pour les classes évaluées, jusqu'à 300 sous-motifs.

**Conditions pour que la comparaison soit concluante**

- Au moins 30 textes de test par sous-motif évalué, et regrouper ou signaler les classes plus rares.
- Étiquetage par deux annotateurs sur au moins 10 % des textes avec accord inter-annotateurs (kappa) publié.
- Découpage temporel : entraînement sur les périodes anciennes, test et calibration sur les périodes récentes.
- Période d'au moins 6 mois pour couvrir la saisonnalité et le déséquilibre réel des classes.
- Fournir libellés et descriptions des sous-motifs, indispensables au modèle de décision typé.
- Supprimer ou pseudonymiser noms, IBAN, numéros de carte et signatures avant extraction ; exclure les messages contenant des données de santé.
- Garder la distribution réelle des classes dans le test, sans rééquilibrage.

**Constituer l'extraction.** Extraire les messages entrants déjà qualifiés par les conseillers depuis les sources de gestion de la relation client, joindre motif et sous-motif de la taxonomie en vigueur, filtrer les doublons et réponses automatiques, échantillonner par période en gardant la distribution réelle, puis anonymiser avant tout usage.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `LLMAAS_BASE_URL, LLMAAS_MODEL` | service LLM interne à la convention OpenAI (URL en `/v1`, nom du modèle) |
| `LLMAAS_API_KEY ou LLMAAS_API_KEY_FILE` | clé du service, par variable ou par fichier de secret monté |
| `<SERVICE>_HEADERS` | (facultatif) en-têtes HTTP exigés par la passerelle, objet JSON |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : Macro-F1 sur les sous-motifs, exactitude du motif, taux d'incohérence motif/sous-motif, ECE, taux de routage correct à seuil de confiance, latence p95, coût par 1000 textes.

**Garde-fous.** Aucune donnée interne ne part vers un service tiers hors environnement validé ; le LLM tourne via le service interne ; les résultats zéro-shot ne valent pas pour une décision de production sans validation sur l'échantillon interne. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle réduite) : métriques, intervalles, latences, versions et machine |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [The Databricks Decisions API is now generally available: 28x faster and 10x cheaper than frontier LLMs](https://www.databricks.com/blog/databricks-decisions-api-now-generally-available-28x-faster-and-10x-cheaper-frontier-llms)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [mteb/banking77](https://huggingface.co/datasets/mteb/banking77) | Hugging Face, libre | Version anglaise, source des noms de classes. | Anglais ; utilisé seulement pour les libellés, pas pour l'évaluation. |
| [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent) | Hugging Face, libre | 60 intentions en 2 niveaux (18 scénarios), français. | Domaine assistant vocal, classes peu proches, tâche trop facile ; piste pour la cohérence parent/enfant dans une suite. |
| [mteb/MTOPIntentClassification](https://huggingface.co/datasets/mteb/MTOPIntentClassification) | Hugging Face, libre | ~113 intentions déséquilibrées en français. | Étiquettes entières sans noms, licence inconnue, domaine assistant. |
| [timpearce/banking10](https://huggingface.co/datasets/timpearce/banking10) | Hugging Face, libre | Macro-catégories de Banking77, en anglais. | Appariement ligne à ligne avec la version française non vérifié, hiérarchie artificielle. |
| [DeepPavlov/clinc150](https://huggingface.co/datasets/DeepPavlov/clinc150) | Hugging Face, libre | 150 intentions, hors périmètre. | Anglais seulement. |
| [BenGaia/avis-clients](https://huggingface.co/datasets/BenGaia/avis-clients) | Hugging Face, libre | Avis clients français avec note. | Pas d'intentions ni de classes proches. |

**Licences**

- Jeu de données `DeepPavlov/banking77_fr` : voir sa fiche
- `almanach/camembert-base` : mit
- `Qwen/Qwen3-1.7B` : apache-2.0
- `Qwen/Qwen3-0.6B` : apache-2.0
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **Fine-tuning** | Poursuivre l'entraînement d'un modèle pré-entraîné sur des exemples étiquetés de la tâche visée. |
| **Zéro-shot** | Utiliser un modèle sur une tâche sans lui montrer aucun exemple étiqueté. |
| **Log-vraisemblance** | Logarithme de la probabilité que le modèle écrive une suite de tokens donnée ; plus elle est haute, plus le libellé lui semble naturel. |
| **Cache du préfixe** | Calculs gardés en mémoire pour la partie du prompt commune à tous les messages, afin de ne pas la recalculer à chaque fois. |
| **Calibration par température** | Division des scores par un nombre T, choisi sur la validation, pour que les probabilités affichées correspondent au taux de réussite réel. |
| **ECE** | Erreur de calibration attendue : écart moyen entre la confiance annoncée et la proportion de bonnes réponses. |
| **Bootstrap** | On retire des exemples au hasard, avec remise, pour voir à quel point un chiffre dépend de l'échantillon et en déduire un intervalle de confiance. |
| **Test de McNemar** | Test apparié qui compare deux classifieurs sur les seuls exemples où un seul des deux se trompe. |
| **Macro-F1** | Moyenne non pondérée du F1 de chaque classe, où F1 combine la précision et le rappel. |
