# 🚀 Instagram AI Engine — Esprit Ingenieur
### Recommandation de Hashtags & Analyse de Sentiments des Commentaires

> Pipeline Data Science complète pour booster la visibilité de la page Instagram d'Esprit Ingenieur : scraping des données, prédiction des meilleurs hashtags par Deep Learning NLP, et (en cours) réponse automatique intelligente aux commentaires.

---

## 🎯 Problématique & Contexte

La page Instagram d'**Esprit Ingenieur** publie régulièrement du contenu pour attirer de nouveaux étudiants et fidéliser sa communauté. Mais deux problèmes récurrents freinent la croissance organique :

1. **Choix des hashtags par intuition** — sans analyse data, certains hashtags populaires sont sous-exploités et d'autres trop génériques ne génèrent aucune portée Explore.
2. **Gestion manuelle des commentaires** — des centaines de commentaires par publication, souvent sans réponse, ce qui nuit à l'image de l'école et à l'algorithme Instagram (qui favorise les publications avec fort taux d'interaction).

Ce projet adresse les deux problèmes avec une approche Data Science end-to-end.

---

## 🗺️ Vision Globale du Projet

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PHASE 1 — DONE ✅                            │
│  Apify Scraper → URLs des publications → Scraping commentaires       │
│  → Fusion dataset → Feature Engineering → Modèle hashtags           │
├─────────────────────────────────────────────────────────────────────┤
│                        PHASE 2 — IN PROGRESS 🔄                     │
│  Analyse de sentiments sur les commentaires collectés                │
│  → Réponse automatique intelligente selon le type de commentaire     │
├─────────────────────────────────────────────────────────────────────┤
│                        PHASE 3 — FUTURE 🔮                          │
│  Application web :                                                   │
│  • Module 1 : Saisir un sujet → obtenir ses hashtags optimaux        │
│  • Module 2 : Dashboard admin → gérer & répondre aux commentaires   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📦 Étape 1 — Collecte des Données (`01_scraping/`)

### 1.1 Scraping des publications avec Apify

La première étape consiste à récupérer les **URLs des publications** de la page Instagram d'Esprit. J'ai utilisé **Apify** (service de scraping cloud) qui retourne les métadonnées complètes de chaque post : URL, likes, vues, commentaires, date, hashtags, nombre de commentaires, etc.

Les URLs récupérées ont ensuite servi de base pour le scraping approfondi des commentaires.

> 📸 **Aperçu des données brutes récupérées via Apify :**

![Données brutes Apify](04_images/apify_scraping_data.jpeg)

*Chaque ligne correspond à une publication : type, URL, vues, sujet, hashtags, nombre de commentaires.*

---

### 1.2 Scraping des commentaires avec Instaloader

Une fois les 63 URLs récupérées depuis Apify, j'utilise **Instaloader** pour extraire l'ensemble des commentaires de chaque publication.

**Pourquoi scraper les commentaires ?**
- Les commentaires sont le signal d'engagement le plus fort (plus qu'un like)
- Ils contiennent des intentions réelles : questions sur les admissions, réactions aux événements, retours sur la vie étudiante
- Ils serviront de base d'entraînement pour la future analyse de sentiments et réponse automatique

**Données collectées par commentaire :**

| Champ | Description |
|---|---|
| `shortcode` | Identifiant unique du post Instagram |
| `comment_id` | Identifiant unique du commentaire |
| `commenter` | Nom d'utilisateur |
| `text` | Texte du commentaire |
| `created_at` | Date/heure UTC du commentaire |

> 📸 **Échantillon des commentaires collectés (`comments_output_new.csv`) :**

![Commentaires collectés](04_images/commentaires_collectes.jpeg)

*On retrouve une grande diversité de commentaires : emojis, questions en arabe, en français, mentions d'autres utilisateurs, félicitations — exactement ce qu'il faut pour entraîner un modèle de sentiment.*

**Gestion des contraintes Instagram :**
- ⏱️ Pause de **20 secondes** entre chaque post (simulation comportement humain)
- 🔁 Système de **retry automatique** : en cas d'erreur (rate limit, timeout), attente de 2 minutes puis deuxième tentative
- 🔐 Identifiants chargés via `.env` — **jamais en clair dans le code**

```python
# ✅ Bonne pratique — charger depuis .env
from dotenv import load_dotenv
import os
load_dotenv()
username = os.getenv("IG_USERNAME")
password = os.getenv("IG_PASSWORD")
```

> ⚠️ **Sécurité :** Ne jamais committer vos identifiants sur Git. Ajouter `.env` dans `.gitignore`.

---

## 📦 Étape 2 — Construction du Dataset (`02_fusion/`)

### 2.1 Le problème des features manquantes

Après le scraping Apify, le dataset ne contenait que les métadonnées de base. Pour entraîner un modèle qui **prédit les hashtags selon leur impact réel sur l'engagement**, il manquait des signaux clés que seul Instagram Insights peut fournir :

- `Ratio_Hashtags` — % de la portée générée spécifiquement par les hashtags
- `Ratio_Explore` — % de la portée venant de la page Explore
- `Saves` — Nombre de sauvegardes (signal fort pour l'algorithme)
- `Shares` — Nombre de partages

Ces données ont été **récupérées manuellement** depuis Instagram Insights puis **fusionnées** avec le dataset Apify pour construire un dataset complet.

### 2.2 Dataset final — 495 publications

> 📸 **Aperçu du dataset enrichi fusionné :**

![Aperçu dataset](04_images/dataset_apercu.jpeg)

*495 publications avec toutes leurs métriques d'engagement : vues, likes, commentaires, saves, ratios Explore et Hashtags, heure/jour/mois de publication.*

| Colonne | Type | Description |
|---|---|---|
| `sujet` | Texte | Contenu de la publication |
| `type` | Catégorie | Format (Video, Sidecar, Image...) |
| `Views` / `Shares` | Numérique | Métriques de portée |
| `likescount` / `commentscount` | Numérique | Métriques d'interaction |
| `Saves` | Numérique | Sauvegardes (signal fort pour l'Explore) |
| `From_Explore` / `From_Hashtags` | Numérique | Source de la portée par canal |
| `hour` / `day` / `month` | Numérique | Temporalité de la publication |
| `Engagement` | Numérique | Score global (likes + comments + saves) |
| `Ratio_Explore` / `Ratio_Hashtags` | Numérique | % portée par canal |
| `hashtags` | Texte | Hashtags utilisés (**variable cible**) |

✅ **495 lignes** — **0 doublon** — **0 valeur manquante** — **755 hashtags uniques**

---

## 📦 Étape 3 — Recommandation de Hashtags (`03_prediction_hashtags/`)

### 3.1 Pourquoi c'est un problème Multi-label ?

Chaque publication peut — et doit — avoir **plusieurs hashtags simultanément**. Ce n'est pas une classification classique (1 classe parmi N), mais une classification multi-label où chaque hashtag est une décision binaire indépendante : pertinent ou non.

### 3.2 Feature Engineering — Approche Multi-modale

Le modèle combine **deux types de features** pour prédire les hashtags :

**🔤 Features textuelles — SBERT**

J'utilise `paraphrase-multilingual-MiniLM-L12-v2` (Sentence-BERT) pour transformer le texte de chaque publication en un vecteur de 384 dimensions. Contrairement à une recherche par mots-clés, SBERT capture le **sens sémantique** : il comprend que "Symphonie" et "Orchestre" sont liés, même si les mots exacts ne correspondent pas.

**📊 Features numériques — StandardScaler**

Toutes les métriques de performance historiques sont normalisées et fusionnées avec les embeddings texte.

```
SBERT (384 dims) + Métriques numériques (11 dims) = X_combined (455, 395)
```

> Cette approche est clé : le modèle ne choisit pas seulement le hashtag "logique" par rapport au sujet, mais celui qui **statistiquement performe le mieux** pour ce type de contenu.

### 3.3 Défi — Le déséquilibre des hashtags

Le hashtag `#EducationForImpact` apparaît dans quasiment toutes les publications. Sans correction, le modèle "paresseux" prédirait ce tag en permanence et ignorerait les hashtags thématiques pourtant essentiels pour toucher un public nouveau.

**Solutions mises en place :**

| Problème | Solution |
|---|---|
| Déséquilibre massif | **Class Weights uniformes** — même importance mathématique pour chaque hashtag |
| Tag dominant saturant les prédictions | **Seuil différentiel** — seuil 50% pour tags dominants, 15% pour tags thématiques |

### 3.4 Benchmark des modèles classiques

| Modèle | Accuracy |
|---|---|
| Logistic Regression | 0.2418 |
| SVM | 0.4725 |
| XGBoost | 0.5604 |
| 🥇 **Random Forest** | **0.6044** |

### 3.5 Deep Learning — HashtagNet (PyTorch)

```
Input (395)
    │
    ▼
Linear(395 → 512) → BatchNorm1D → ReLU → Dropout(0.4)
    │
    ▼
Linear(512 → 256) → ReLU
    │
    ▼
Linear(256 → 30) → Sigmoid   ← Sigmoid et non Softmax (décisions indépendantes)
    │
    ▼
Output : vecteur de 30 probabilités (une par hashtag du top 30)
```

| Hyperparamètre | Valeur |
|---|---|
| Optimiseur | Adam |
| Learning rate | 0.0008 |
| Loss | BCELoss pondérée |
| Epochs | 120 |
| **Hamming Loss final** | **0.0344** |
| **F1-Score (samples avg)** | **0.67** |

### 3.6 Résultats — Prédictions vs Vrais Tags

> 📸 **Comparaison entre les hashtags prédits et les vrais hashtags :**

![Prédictions vs vrais tags](04_images/predictions_vs_vrais_tags.jpeg)

*Le modèle prédit correctement les hashtags thématiques clés : `['APP0', 'ESPRIT', 'Educationforimpact']` pour un post sur l'APP0, `['Esprit', 'Innovation']` pour un post sur les ingénieurs, `['esprit']` pour un post de bienvenue.*

### 3.7 Système de recommandation finale

Le système final combine **deux sources** de hashtags :

1. **Hashtags prouvés** — issus du modèle, validés par les données historiques d'engagement
2. **Hashtags contextuels** — extraits dynamiquement du texte du post pour couvrir les sujets nouveaux

> 📸 **Exemples de recommandations sur de nouvelles publications :**

![Recommandations hashtags](04_images/recommandations_hashtags.jpeg)

*Pour chaque nouveau sujet soumis, le système retourne les hashtags prouvés par les données + les hashtags contextuels extraits du texte. Exemple : pour "Journée Portes Ouvertes", le modèle recommande `#AI`, `#EducationForImpact`, `#Esprit`, `#Innovation`, `#ingenieur` + `#journée`, `#portes`, `#ouvertes`.*

---

## 🔄 Étape 4 — Analyse de Sentiments & Réponse Automatique (En cours)

### Pourquoi cette étape ?

Les commentaires collectés représentent une mine d'informations non exploitée. En les analysant automatiquement, on peut :

- Détecter les **questions sur les admissions** → répondre avec les infos utiles
- Identifier les **commentaires négatifs** → alerter l'admin pour intervention rapide
- Repérer les **compliments** → répondre pour booster l'engagement algorithmique
- Analyser les **sujets qui génèrent le plus de réactions** → orienter la stratégie de contenu

### Architecture prévue

```
Nouveau commentaire détecté
        │
        ▼
Analyse de sentiment (CamemBERT / multilingual BERT)
        │
        ├── 😊 Positif    → Réponse de remerciement automatique
        ├── ❓ Question   → Réponse informative selon le sujet détecté
        ├── 😠 Négatif   → Notification admin + réponse apaisante suggérée
        └── 😐 Neutre    → Mise en attente ou like automatique
```

---

## 🔮 Étape 5 — Application Web (Future)

L'objectif final est d'intégrer tout ce pipeline dans une application utilisable directement par l'équipe communication d'Esprit.

### Module 1 — Recommandateur de Hashtags

```
┌────────────────────────────────────────────┐
│  📝 Saisir le sujet de votre publication   │
│  ┌──────────────────────────────────────┐  │
│  │ Ex: Cérémonie de remise des diplômes │  │
│  └──────────────────────────────────────┘  │
│                  [Générer]                  │
│                                             │
│  ✅ Hashtags recommandés :                 │
│  #EducationForImpact  #cérémonie           │
│  #diplômes  #esprit  #promotion2025        │
└────────────────────────────────────────────┘
```

### Module 2 — Dashboard de gestion des commentaires

```
┌────────────────────────────────────────────────────────────┐
│  📋 Sélectionner une publication                           │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  [Publication du 15/03 — Journée Portes Ouvertes ▼] │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  💬 Commentaires (12)                                       │
│  ┌────────────────────────────────────────────────────┐    │
│  │ @user1 : "Super événement !"      😊 POSITIF       │    │
│  │ → Réponse suggérée : "Merci beaucoup ! 🙏"         │    │
│  │                         [Envoyer]  [Modifier]      │    │
│  ├────────────────────────────────────────────────────┤    │
│  │ @user2 : "Comment s'inscrire ?"   ❓ QUESTION      │    │
│  │ → Réponse suggérée : "Rdv sur esprit.tn 🎓"        │    │
│  │                         [Envoyer]  [Modifier]      │    │
│  └────────────────────────────────────────────────────┘    │
└────────────────────────────────────────────────────────────┘
```

---

## 🚀 Installation

```bash
git clone https://github.com/ton-username/instagram-ai-engine.git
cd instagram-ai-engine
pip install -r requirements.txt
```

**`requirements.txt`**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
torch
sentence-transformers
xgboost
instaloader
imbalanced-learn
openpyxl
python-dotenv
```

**Configurer les identifiants Instagram :**
```bash
cp .env.example .env
# Éditer .env et remplir IG_USERNAME et IG_PASSWORD
```

**Lancer les notebooks dans l'ordre :**
```bash
# Étape 1 — Scraping
jupyter notebook 01_scraping/scraping_comments.ipynb

# Étape 2 — Fusion
jupyter notebook 02_fusion/fusion_dataset.ipynb

# Étape 3 — Prédiction
jupyter notebook 03_prediction_hashtags/hashtag_recommender.ipynb
```

---

## 📊 Résultats clés

| Étape | Résultat |
|---|---|
| Publications scrapées (Apify) | 63 posts + métadonnées |
| Commentaires collectés (Instaloader) | fichier `comments_output_new.csv` |
| Dataset final après fusion | 495 publications, 17 features |
| Hashtags uniques | 755 |
| Meilleur modèle classique | Random Forest — 60.4% accuracy |
| Hamming Loss (Deep Learning) | 0.0344 |
| F1-Score final | 0.67 (samples avg) |

---

## 📊 Résultats clés

| Fonctionnalité | Statut |
|---|---|
| Scraping des publications et commentaires Instagram | ✅ Réalisé |
| Exploration et nettoyage des données (EDA) | ✅ Réalisé |
| Fusion des deux sources de données | ✅ Réalisé |
| Calcul des métriques manquantes (Saves, From_Explore, From_Hashtags) | ✅ Réalisé |
| Benchmark ML + Deep Learning (HashtagNet) | ✅ Réalisé |
| Recommandation automatique de hashtags | ✅ Réalisé |
| Analyse de sentiment des commentaires | 🔄 En cours |
| Réponse automatique aux commentaires | 🔄 En cours |
| Application web complète (hashtags + commentaires + réponses) | 🔄 En cours |
| Dashboard — % commentaires positifs / négatifs | 🔄 En cours |
| Dashboard — performance des hashtags et engagement | 🔄 En cours |
| Déploiement de l'application | 🔮 Perspective future |

---

> **🚀 Ce projet ne se limite pas à un simple modèle de recommandation de hashtags.** Il constitue un **système intelligent de bout en bout pour la gestion de la présence Instagram d'Esprit Ingénieur** — depuis la collecte automatique des données jusqu'à une application web complète. Le pipeline couvre la recommandation de hashtags optimisés par Deep Learning, l'analyse de sentiment des commentaires pour mesurer la réception réelle du contenu par le public, la génération de réponses automatiques aux commentaires, et un tableau de bord analytique qui donne en temps réel le pouls de la communauté. **L'objectif final : donner à l'équipe communication d'Esprit un outil clé en main pour prendre des décisions basées sur les données, pas sur l'intuition.**

## 👩‍💻 Auteure

**Sarra Lahbib** — Étudiante Data Science & Deep Learning @ Esprit Ingenieur

*Projet réalisé pour améliorer la stratégie de contenu Instagram d'Esprit et attirer davantage d'étudiants via une approche data-driven.*
