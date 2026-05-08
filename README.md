# Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%20100K-green?style=flat-square)

A recommendation system built on the [MovieLens 100K](https://www.kaggle.com/datasets/prajitdatta/movielens-100k-dataset) dataset, implementing Content-Based Filtering, Collaborative Filtering, and a Hybrid Model using classical Machine Learning techniques.

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/RecommendationSystem.git
cd RecommendationSystem
pip install -r requirements.txt
jupyter notebook
```

Run notebooks in order: `01` → `02` → `03` → `04`. The dataset is downloaded automatically on first run.

---

## Project Structure

```
RecommendationSystem/
├── notebooks/
│   ├── 01_Data_Exploration.ipynb         # EDA: distributions, sparsity, statistics
│   ├── 02_Content_Based_Filtering.ipynb  # TF-IDF + Ridge Regression
│   ├── 03_Collaborative_Filtering.ipynb  # KNN User-User & Item-Item
│   └── 04_Hybrid_Model.ipynb             # Weighted ensemble & final evaluation
├── src/
│   ├── dataset.py                        # Data loading & preprocessing
│   └── metrics.py                        # RMSE / MAE helpers
├── data/                                 # Auto-downloaded MovieLens 100K files
├── requirements.txt
└── README.md
```

---

## Dataset

The **MovieLens 100K** dataset contains 100,000 ratings (scale 1–5) from 943 users on 1,682 movies. It is split into a training set (`ua.base`, ~80K ratings) and a test set (`ua.test`, ~20K ratings).

Key fields: `user_id`, `item_id`, `rating`, `genres` (pipe-separated, e.g. `Action|Thriller`).

---

## Algorithms

### 1. Content-Based Filtering

Each movie is represented as a TF-IDF vector over its genre tags. A Ridge Regression model is trained per user to predict ratings based on these vectors, learning individual preference weights (user profile).

### 2. Collaborative Filtering (KNN)

Ratings are organized into a sparse User-Item matrix. Cosine Similarity is computed between rows (users) or columns (items), and a KNN model predicts unseen ratings via a weighted average of the K most similar neighbors.

- **User-User CF** — finds users with similar rating history.
- **Item-Item CF** — finds movies rated similarly across users.

### 3. Hybrid Model

Combines both approaches to mitigate their individual weaknesses (filter bubble & cold-start):

```
ŷ_hybrid = α × ŷ_content + (1 - α) × ŷ_collab,   α = 0.5
```

---

## Results

Evaluated on the held-out test set. Lower is better.

| Model | RMSE | MAE |
|---|:---:|:---:|
| Content-Based Filtering (TF-IDF + Ridge) | 1.0817 | 0.8544 |
| Collaborative Filtering (Item-Item KNN) | **0.9196** | **0.7197** |
| Hybrid Model (α = 0.5) | 0.9452 | 0.7483 |

On a 1–5 scale, an RMSE of ~0.92 means the model's prediction is on average less than 1 star from the actual rating.

---

## Libraries

| Category | Tools |
|---|---|
| Data Processing | `pandas`, `numpy` |
| Machine Learning | `scikit-learn` — TF-IDF, Ridge Regression, KNN, cosine similarity |
| Visualization | `matplotlib`, `seaborn` |
| Environment | `jupyter`, `ipykernel` |

---

## References

- Harper & Konstan (2015). [The MovieLens Datasets: History and Context](https://dl.acm.org/doi/10.1145/2827872). *ACM TIIS*.
- Lops et al. (2011). Content-based Recommender Systems: State of the Art and Trends. *Recommender Systems Handbook*, Springer.
- Sarwar et al. (2001). [Item-based collaborative filtering recommendation algorithms](https://dl.acm.org/doi/10.1145/371920.372071). *WWW '01*.
