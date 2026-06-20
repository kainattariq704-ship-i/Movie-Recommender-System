# recommender.py
# Scalable recommender: stratified split, sparse matrices, k-NN for user/item CF
# Requires: pandas, numpy, scipy, scikit-learn, matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import math
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# ---------- Config ----------
RANDOM_STATE = 42
TEST_SIZE = 0.2

# For neighbor-based CF
USER_NEIGHBORS = 50    # neighbors to query for user-based CF
ITEM_NEIGHBORS = 50    # neighbors to query for item-based CF
TOP_K = 10             # number of recommended items to return

# Debugging: if you want to run fast on a small subset set SAMPLE_RATINGS to an int (e.g., 1_000_000)
SAMPLE_RATINGS = None  # e.g., 1_000_000 or None to use full dataset
# ----------------------------

# ---------------------------
# Metrics
# ---------------------------
def precision_at_k(recommended, actual, k):
    if len(recommended) == 0:
        return 0.0
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(actual))
    return hits / k

def recall_at_k(recommended, actual, k):
    if len(actual) == 0:
        return 0.0
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(actual))
    return hits / len(actual)

def dcg_at_k(recommended, actual, k):
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        rel = 1.0 if item in actual else 0.0
        denom = math.log2(i + 2)
        dcg += (2**rel - 1) / denom
    return dcg

def ndcg_at_k(recommended, actual, k):
    ideal_rels = [1]*min(len(actual), k)
    ideal_dcg = 0.0
    for i, rel in enumerate(ideal_rels):
        ideal_dcg += (2**rel - 1) / math.log2(i + 2)
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(recommended, actual, k) / ideal_dcg

# ---------------------------
# 1. Load datasets
# ---------------------------
print("Loading data...")
ratings = pd.read_csv("ratings.csv")   # userId,movieId,rating,timestamp
movies  = pd.read_csv("movies.csv")    # movieId,title,genres

print(f"Ratings: {ratings.shape}, Movies: {movies.shape}")

# optional sample for quick debugging
if SAMPLE_RATINGS is not None and SAMPLE_RATINGS < len(ratings):
    print(f"Sampling {SAMPLE_RATINGS} ratings for quick run...")
    ratings = ratings.sample(SAMPLE_RATINGS, random_state=RANDOM_STATE).reset_index(drop=True)
    print("New ratings shape:", ratings.shape)

# ---------------------------
# 2. Sparsity & Top-10
# ---------------------------
n_users = ratings['userId'].nunique()
n_items = ratings['movieId'].nunique()
n_ratings = len(ratings)
sparsity = 1.0 - (n_ratings / (n_users * n_items))
print("\n=== Sparsity ===")
print(f"Users: {n_users}, Items: {n_items}, Ratings: {n_ratings}")
print(f"Sparsity of user-item matrix: {sparsity:.2%}")

# top 10 popular
top_counts = ratings.groupby("movieId")["rating"].count().sort_values(ascending=False).head(10)
top_movies = movies[movies['movieId'].isin(top_counts.index)].set_index('movieId').loc[top_counts.index]
plt.figure(figsize=(10,5))
plt.bar(range(len(top_counts)), top_counts.values)
plt.xticks(range(len(top_counts)), top_movies['title'].values, rotation=60, ha="right")
plt.title("Top 10 Most Popular Movies (by number of ratings)")
plt.ylabel("Number of ratings")
plt.tight_layout()
plt.show()

print("\nTop 10 most popular (movieId : title : count):")
for mid, cnt in top_counts.items():
    title = movies.loc[movies['movieId'] == mid, 'title'].values
    title = title[0] if len(title)>0 else str(mid)
    print(f"{mid} : {title} : {cnt}")
print()

# ---------------------------
# 3. Fast stratified split by userId
# ---------------------------
print("Splitting data (stratified 80/20 by user)...")
# stratify requires that each class appears at least twice; if some user appears only once,
# sklearn will throw; workaround: we can stratify on a clipped userId mapping that duplicates rare users.
# Simpler route: try stratify, if it fails, fall back to random split.
try:
    train_df, test_df = train_test_split(
        ratings,
        test_size=TEST_SIZE,
        stratify=ratings["userId"],
        random_state=RANDOM_STATE
    )
except ValueError:
    print("Stratified split failed (some users have only one rating). Falling back to random split.")
    train_df, test_df = train_test_split(
        ratings,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

print(f"Train: {len(train_df)}, Test: {len(test_df)}")

# ---------------------------
# 4. Build sparse user-item matrix (train)
# ---------------------------
print("\nBuilding sparse user-item matrix (train)...")
unique_user_ids = train_df['userId'].unique()
unique_item_ids = train_df['movieId'].unique()

user_id_to_idx = {uid:i for i, uid in enumerate(unique_user_ids)}
item_id_to_idx = {mid:i for i, mid in enumerate(unique_item_ids)}
user_idx_to_id = list(unique_user_ids)
item_idx_to_id = list(unique_item_ids)

rows = train_df['userId'].map(user_id_to_idx).to_numpy()
cols = train_df['movieId'].map(item_id_to_idx).to_numpy()
data = train_df['rating'].to_numpy(dtype=np.float32)

n_users_train = len(unique_user_ids)
n_items_train = len(unique_item_ids)

user_item_csr = csr_matrix((data, (rows, cols)), shape=(n_users_train, n_items_train))

print("Train CSR shape:", user_item_csr.shape)

# ---------------------------
# 5. Fit NearestNeighbors models
# ---------------------------
print("\nFitting k-NN models (cosine). This should be manageable for moderate sizes...")
# user-based neighbors: fit on user vectors (rows)
user_nn = NearestNeighbors(metric='cosine', algorithm='auto', n_neighbors=min(USER_NEIGHBORS+1, n_users_train))
user_nn.fit(user_item_csr)

# item-based neighbors: fit on item vectors -> transpose
item_nn = NearestNeighbors(metric='cosine', algorithm='auto', n_neighbors=min(ITEM_NEIGHBORS+1, n_items_train))
item_nn.fit(user_item_csr.T)

# ---------------------------
# 6. Recommendation functions
# ---------------------------
def recommend_user_based(user_id, k=TOP_K, neigh_n=USER_NEIGHBORS):
    """User-based CF using k-NN neighbors (cosine)."""
    if user_id not in user_id_to_idx:
        return []
    uidx = user_id_to_idx[user_id]
    user_vec = user_item_csr.getrow(uidx)
    # query neighbors (includes self at distance 0)
    neigh_n_q = min(neigh_n + 1, n_users_train)
    dists, neigh_idxs = user_nn.kneighbors(user_vec, n_neighbors=neigh_n_q, return_distance=True)
    dists = dists.flatten()
    neigh_idxs = neigh_idxs.flatten()
    # remove self
    mask = neigh_idxs != uidx
    neigh_idxs = neigh_idxs[mask]
    dists = dists[mask]
    # similarity = 1 - cosine_distance (sklearn returns cosine distance)
    sims = 1.0 - dists
    # aggregate neighbor ratings
    scores = defaultdict(float)
    weight_sums = defaultdict(float)
    for nbr_idx, sim in zip(neigh_idxs, sims):
        if sim <= 0:
            continue
        nbr_row = user_item_csr.getrow(nbr_idx)
        # nonzero item indices and values
        cols = nbr_row.indices
        vals = nbr_row.data
        for col, val in zip(cols, vals):
            scores[col] += sim * val
            weight_sums[col] += sim
    # compute weighted averages
    scored_items = {}
    for col in scores:
        if weight_sums[col] > 0:
            scored_items[col] = scores[col] / weight_sums[col]
    # remove items the user already rated in train
    user_train_cols = set(user_item_csr.getrow(uidx).indices)
    for col in user_train_cols:
        scored_items.pop(col, None)
    # sort and return top-k movieIds
    ranked = sorted(scored_items.items(), key=lambda x: x[1], reverse=True)
    return [item_idx_to_id[col] for col, _ in ranked[:k]]

def recommend_item_based(user_id, k=TOP_K, neigh_n=ITEM_NEIGHBORS):
    """Item-based CF using item-item neighbors (cosine)."""
    if user_id not in user_id_to_idx:
        return []
    uidx = user_id_to_idx[user_id]
    user_row = user_item_csr.getrow(uidx)
    user_items = user_row.indices
    user_vals = user_row.data
    scores = defaultdict(float)
    weight_sums = defaultdict(float)
    # for each item the user rated, get similar items
    for item_col, rating in zip(user_items, user_vals):
        item_vec = user_item_csr.getcol(item_col).T  # 1 x n_users
        neigh_n_q = min(neigh_n + 1, n_items_train)
        dists, neigh_idxs = item_nn.kneighbors(item_vec, n_neighbors=neigh_n_q, return_distance=True)
        dists = dists.flatten()
        neigh_idxs = neigh_idxs.flatten()
        # remove the item itself from neighbors
        mask = neigh_idxs != item_col
        neigh_idxs = neigh_idxs[mask]
        dists = dists[mask]
        sims = 1.0 - dists
        for other_col, sim in zip(neigh_idxs, sims):
            if sim <= 0:
                continue
            scores[other_col] += sim * rating
            weight_sums[other_col] += sim
    # finalize scores
    scored_items = {}
    for col in scores:
        if weight_sums[col] > 0:
            scored_items[col] = scores[col] / weight_sums[col]
    # remove items user already rated
    for col in user_items:
        scored_items.pop(col, None)
    ranked = sorted(scored_items.items(), key=lambda x: x[1], reverse=True)
    return [item_idx_to_id[col] for col, _ in ranked[:k]]

# ---------------------------
#from joblib 
from tqdm import tqdm

def evaluate(recommend_func, test_df, k=5, sample_users=None):
    if sample_users is None:
        users = test_df['userId'].unique()
    else:
        users = sample_users

    precisions = []
    recalls = []
    ndcgs = []

    for user in tqdm(users):
        actual = list(test_df[test_df['userId'] == user]['movieId'].values)
        if not actual:
            continue
        recs = recommend_func(user, k=k)
        if not recs:
            continue
        precisions.append(precision_at_k(recs, actual, k))
        recalls.append(recall_at_k(recs, actual, k))
        ndcgs.append(ndcg_at_k(recs, actual, k))

    return {
        'precision': np.mean(precisions) if precisions else 0.0,
        'recall': np.mean(recalls) if recalls else 0.0,
        'ndcg': np.mean(ndcgs) if ndcgs else 0.0,
        'n_users': len(precisions)
    }


# Example usage (sample 30 users)
eval_users = np.random.choice(test_df["userId"].unique(), size=30, replace=False)
# old (causing error)
# metrics_user = evaluate_parallel(lambda u, k: recommend_user_based(u, k=k), test_df, k=5, sample_users=eval_users, n_jobs=4)
# metrics_item = evaluate_parallel(lambda u, k: recommend_item_based(u, k=k), test_df, k=5, sample_users=eval_users, n_jobs=4)

# new (sequential)
metrics_user = evaluate(lambda u, k: recommend_user_based(u, k=k), test_df, k=3, sample_users=eval_users)
metrics_item = evaluate(lambda u, k: recommend_item_based(u, k=k), test_df, k=3, sample_users=eval_users)


print("\n=== Results (parallel, K=5) ===")
print("User-based CF:", metrics_user)
print("Item-based CF:", metrics_item)

# ---------------------------
# 8. Example: print recommendations (titles) for a sample user
# ---------------------------
def ids_to_titles(ids):
    # preserve order of ids: we map to titles and return in same sequence
    id_to_title = movies.set_index('movieId')['title'].to_dict()
    return [id_to_title.get(i, str(i)) for i in ids]

sample_user = (eval_users[0] if eval_users is not None else (test_df['userId'].iloc[0] if not test_df.empty else ratings['userId'].iloc[0]))
print(f"\nExample recommendations for user {sample_user}:")
rec_u = recommend_user_based(sample_user, k=5)
rec_i = recommend_item_based(sample_user, k=5)
print("User-based recommended movieIds:", rec_u)
print("User-based titles:", ids_to_titles(rec_u))
print("Item-based recommended movieIds:", rec_i)
print("Item-based titles:", ids_to_titles(rec_i))

print("\nDone.")
