# 🎬 Movie Recommendation System

A Machine Learning-based Movie Recommendation System using Collaborative Filtering (User-Based and Item-Based k-NN).

---

## 📌 Project Overview

This project recommends movies to users based on their past ratings using:

- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- k-Nearest Neighbors (Cosine Similarity)
- Sparse Matrix Optimization (CSR format)

It also evaluates model performance using standard recommender system metrics.

---

## 📊 Dataset

This project uses the **MovieLens ml-32m dataset** provided by GroupLens.

- Dataset Source: https://grouplens.org/datasets/movielens/
- Contains:
  - 32 million ratings
  - 200,000+ users
  - 87,000+ movies

### ⚠️ Note:
The dataset is NOT included in this repository due to large file size.  
Users must download it separately and place CSV files in a `data/` folder.

Required files:

data/
 ├── ratings.csv
 ├── movies.csv
 ├── tags.csv
 ├── links.csv

---

## ⚙️ Features

- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- Sparse matrix optimization for scalability
- Top-N movie recommendations
- Evaluation metrics:
  - Precision@K
  - Recall@K
  - nDCG@K
- Popularity analysis of movies

---

## 🧠 Technologies Used

- Python
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Matplotlib
- tqdm

---

## 📁 Project Structure

Movie-Recommendation-System/

├── recommender.py
├── requirements.txt
├── README.md
├── REPORT.md
└── data/   (not included)

---

## 🚀 How to Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Download dataset
https://grouplens.org/datasets/movielens/

Place files inside:
data/

### 3. Run project
python recommender.py

---

## 📈 Evaluation Metrics

- Precision@K
- Recall@K
- nDCG@K

---

## 📊 Results Summary

- Dataset sparsity: ~99.81%
- Item-Based CF performs better than User-Based CF
- Popularity bias observed in top recommendations

---

## 🔮 Future Improvements

- Matrix Factorization (SVD / ALS)
- Hybrid recommender system
- Deep learning-based recommender
- Web UI (Streamlit / Flask)

---

## 👨‍💻 Author

Kainat Tariq

---

## 📜 License

MovieLens dataset used under GroupLens Research License.
