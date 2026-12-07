"""
recsys.py
=========
Inti sistem rekomendasi buku Book-Crossing:

* Content-Based Filtering  : TF-IDF (judul + penulis + penerbit) + cosine similarity
* Collaborative Filtering  : item-based (cosine) dan model-based (SVD / latent factor)
* Hybrid                   : skor = alpha * CF + (1 - alpha) * Content
* Cold-start (user baru)   : K-Means pada usia + negara, ranking buku per klaster

Modul ini dipakai bersama oleh notebook (training, tuning, evaluasi) dan
oleh ``app.py`` (dashboard Streamlit), sehingga hasil keduanya konsisten.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer

CF_LABELS = {"model": "Model-based (SVD)", "item": "Item-based (Cosine)"}
SCORE_COLS = {
    "popularity": "Score_popularity",
    "weighted": "Score_weighted",
    "bayesian": "Score_bayesian",
}
SCORE_METHOD_LABELS = {
    "popularity": "Popularitas (jumlah rating)",
    "weighted": "Popularitas x rata-rata rating",
    "bayesian": "Rata-rata rating Bayesian",
}
_INVALID_COUNTRY = {"", "n/a", "na", "null", "nan", "none", "unknown"}


# =====================================================================
# 1. UTILITAS UMUM
# =====================================================================
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """'Book-Rating' / 'Book.Rating' -> 'Book_Rating'."""
    df = df.copy()
    df.columns = df.columns.str.replace(r"[-.\s]+", "_", regex=True)
    return df


def pretty_country(name: str) -> str:
    name = str(name)
    return name.upper() if len(name) <= 3 else name.title()


# =====================================================================
# 2. CONTENT-BASED FILTERING
# =====================================================================
def build_content_features(
    books: pd.DataFrame,
    text_cols=("Book_Title", "Book_Author", "Publisher"),
) -> sp.csr_matrix:
    """Matriks TF-IDF (baris sudah di-normalisasi L2) -> dot product = cosine."""
    text = books[list(text_cols)].fillna("").astype(str).agg(" ".join, axis=1)
    vec = TfidfVectorizer(
        stop_words="english", token_pattern=r"(?u)\b\w\w+\b", dtype=np.float32
    )
    return vec.fit_transform(text).tocsr()


# =====================================================================
# 3. COLLABORATIVE FILTERING (item-based + model-based)
# =====================================================================
@dataclass
class CFModel:
    mat_csr: sp.csr_matrix      # user x item (biner)
    mat_csc: sp.csc_matrix
    item_norm: np.ndarray       # norma kolom (untuk cosine item-based)
    latent: np.ndarray          # item x k, baris ter-normalisasi (model-based)
    counts: np.ndarray          # jumlah user per item

    @classmethod
    def from_parts(cls, mat: sp.spmatrix, latent: np.ndarray) -> "CFModel":
        mat = sp.csr_matrix(mat, dtype=np.float32)
        counts = np.asarray(mat.sum(axis=0)).ravel()
        norm = np.sqrt(counts)          # matriks biner -> norma = sqrt(jumlah user)
        norm[norm == 0] = 1.0
        return cls(mat, mat.tocsc(), norm, latent.astype(np.float32), counts)


def fit_cf_from_matrix(mat: sp.csr_matrix, rank: int = 30, seed: int = 123) -> CFModel:
    """SVD terpotong (truncated SVD) pada matriks interaksi user x item."""
    k = min(rank, min(mat.shape) - 1)
    if k < 1:
        raise ValueError("Matriks interaksi terlalu kecil untuk SVD.")
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(mat.shape))
    _, s, vt = svds(mat.astype(np.float64), k=k, v0=v0)
    latent = vt.T * s                                   # item x k
    norms = np.linalg.norm(latent, axis=1)
    norms[norms == 0] = 1.0
    return CFModel.from_parts(mat, latent / norms[:, None])


def train_cf(interactions: pd.DataFrame, item_ids, rank: int = 30, seed: int = 123) -> CFModel:
    """interactions: DataFrame dengan kolom User_ID dan ISBN (feedback positif)."""
    inter = interactions[["User_ID", "ISBN"]].drop_duplicates()
    item_idx = pd.Index(item_ids).get_indexer(inter["ISBN"])
    ok = item_idx >= 0
    inter, item_idx = inter[ok], item_idx[ok]
    user_idx, _ = pd.factorize(inter["User_ID"])
    mat = sp.csr_matrix(
        (np.ones(len(inter), dtype=np.float32), (user_idx, item_idx)),
        shape=(int(user_idx.max()) + 1, len(item_ids)),
    )
    return fit_cf_from_matrix(mat, rank=rank, seed=seed)


def get_scores(seed_idx: int, content_features, model: CFModel, cf_type: str = "model"):
    """Skor kemiripan seluruh buku terhadap buku acuan -> (content, cf), nilai 0..1."""
    content = (content_features @ content_features[seed_idx].T).toarray().ravel()
    if cf_type == "item":
        start, end = model.mat_csc.indptr[seed_idx], model.mat_csc.indptr[seed_idx + 1]
        users = model.mat_csc.indices[start:end]
        if len(users) == 0:
            cf = np.zeros(model.mat_csr.shape[1])
        else:
            co = np.asarray(model.mat_csr[users].sum(axis=0)).ravel()
            cf = co / (model.item_norm * model.item_norm[seed_idx])
    elif cf_type == "model":
        cf = model.latent @ model.latent[seed_idx]
    else:
        raise ValueError(f"cf_type tidak dikenal: {cf_type}")
    return np.clip(content, 0, 1), np.clip(cf, 0, 1)


def hybrid_scores(content, cf, alpha: float):
    return alpha * cf + (1 - alpha) * content


# =====================================================================
# 4. ARTEFAK (dihasilkan notebook, dibaca app.py)
# =====================================================================
@dataclass
class Artifacts:
    books: pd.DataFrame
    content_features: sp.csr_matrix
    cf_model: CFModel
    config: dict
    tables: dict = field(default_factory=dict)

    def __post_init__(self):
        self.item_index = pd.Index(self.books["ISBN"])

    @property
    def opt_alpha(self) -> dict:
        return self.config["opt_alpha"]

    @property
    def cold(self) -> dict:
        return self.config["cold"]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Tidak bisa serialisasi {type(o)}")


def save_artifacts(out_dir, books, content_features, cf_model, config, tables) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    books.to_csv(out / "books.csv.gz", index=False)
    sp.save_npz(out / "content_features.npz", sp.csr_matrix(content_features))
    sp.save_npz(out / "interactions.npz", cf_model.mat_csr)
    np.save(out / "latent.npy", cf_model.latent)
    config = dict(config, tables=sorted(tables))
    (out / "config.json").write_text(
        json.dumps(config, indent=2, default=_json_default), encoding="utf-8"
    )
    for name, df in tables.items():
        df.to_csv(out / f"tbl_{name}.csv.gz", index=False)


def load_artifacts(out_dir) -> Artifacts:
    out = Path(out_dir)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    books = pd.read_csv(out / "books.csv.gz", dtype={"ISBN": str}, keep_default_na=False,
                        na_values=[""])
    for col in ("Book_Title", "Book_Author", "Publisher", "Image_URL_M"):
        if col in books:
            books[col] = books[col].fillna("").astype(str)
    cf = CFModel.from_parts(sp.load_npz(out / "interactions.npz"), np.load(out / "latent.npy"))
    content = sp.load_npz(out / "content_features.npz").tocsr()
    tables = {
        name: pd.read_csv(out / f"tbl_{name}.csv.gz", dtype={"ISBN": str, "Country": str},
                          keep_default_na=False, na_values=[""])
        for name in config.get("tables", [])
    }
    return Artifacts(books, content, cf, config, tables)


# =====================================================================
# 5. REKOMENDASI BUKU SERUPA (HYBRID)
# =====================================================================
def recommend_similar(art: Artifacts, seed_isbn: str, alpha: float | None = None,
                      cf_type: str = "model", top_n: int = 5) -> pd.DataFrame:
    idx = art.item_index.get_indexer([seed_isbn])[0]
    if idx < 0:
        raise KeyError(f"ISBN {seed_isbn} tidak ditemukan.")
    if alpha is None:
        alpha = art.opt_alpha[cf_type]["alpha"]
    if not (0 <= alpha <= 1):
        raise ValueError("alpha harus di antara 0 dan 1.")
    content, cf = get_scores(idx, art.content_features, art.cf_model, cf_type)
    score = hybrid_scores(content, cf, alpha)
    score[idx] = -np.inf
    score[art.cf_model.counts <= 0] = -np.inf
    order = np.argsort(-score, kind="stable")[:top_n]
    order = order[np.isfinite(score[order])]
    out = art.books.iloc[order].copy()
    out.insert(0, "Rank", np.arange(1, len(out) + 1))
    out["Hybrid_Score"] = score[order]
    out["CF_Score"] = cf[order]
    out["Content_Score"] = content[order]
    out["CF_Contrib"] = alpha * cf[order]
    out["Content_Contrib"] = (1 - alpha) * content[order]
    return out.reset_index(drop=True)


# =====================================================================
# 6. COLD-START (USER BARU)
# =====================================================================
def clean_profiles(users: pd.DataFrame) -> pd.DataFrame:
    """Dari BX-Users -> User_ID, Age (5..100 atau NaN), Country (huruf kecil)."""
    u = users.copy()
    u["User_ID"] = u["User_ID"].astype(str)
    age = pd.to_numeric(u["Age"], errors="coerce")
    u["Age"] = age.where(age.between(5, 100))
    country = (
        u["Location"].fillna("").astype(str).str.rsplit(",", n=1).str[-1]
        .str.lower().str.replace(r"[^\w\s]", "", regex=True).str.strip()
    )
    u["Country"] = country.where(~country.isin(_INVALID_COUNTRY), "unknown")
    return u[["User_ID", "Age", "Country"]].drop_duplicates("User_ID")


def encode_profiles(ages, countries, cfg: dict) -> np.ndarray:
    """Usia (di-skala) + one-hot negara (top-N + 'other')."""
    ages = pd.Series(np.asarray(ages, dtype=float))
    age_clean = ages.fillna(cfg["median_age"]).to_numpy()
    age_z = (age_clean - cfg["median_age"]) / cfg["age_scale"]
    levels = list(cfg["country_top"]) + ["other"]
    c = pd.Series(np.asarray(countries, dtype=object)).where(
        lambda s: s.isin(cfg["country_top"]), "other"
    )
    onehot = np.column_stack([(c == lvl).to_numpy(float) for lvl in levels])
    return np.column_stack([age_z, onehot])


def assign_cluster(age, country: str, cold_cfg: dict) -> int:
    try:
        age = float(age)
    except (TypeError, ValueError):
        age = np.nan
    if not (5 <= age <= 100):
        age = np.nan
    country = str(country).strip().lower()
    x = encode_profiles([age], [country], cold_cfg)[0]
    centers = np.asarray(cold_cfg["centers"])
    return int(np.argmin(((centers - x) ** 2).sum(axis=1)))


def add_scores(t: pd.DataFrame, global_mean: float, bayes_m: float = 5.0) -> pd.DataFrame:
    t = t.copy()
    t["Score_popularity"] = t["N_Rating"].astype(float)
    t["Score_weighted"] = t["N_Rating"] * t["Mean_Rating"]
    t["Score_bayesian"] = (t["N_Rating"] * t["Mean_Rating"] + bayes_m * global_mean) / (
        t["N_Rating"] + bayes_m
    )
    return t


def build_cluster_book(positive: pd.DataFrame, labels: pd.DataFrame,
                       bayes_m: float = 5.0) -> pd.DataFrame:
    df = positive[["User_ID", "ISBN", "Book_Rating"]].merge(
        labels[["User_ID", "Cluster"]], on="User_ID"
    )
    t = df.groupby(["Cluster", "ISBN"], as_index=False).agg(
        N_Rating=("Book_Rating", "size"), Mean_Rating=("Book_Rating", "mean")
    )
    return add_scores(t, positive["Book_Rating"].mean(), bayes_m)


def build_global_pop(positive: pd.DataFrame, bayes_m: float = 5.0) -> pd.DataFrame:
    t = positive.groupby("ISBN", as_index=False).agg(
        N_Rating=("Book_Rating", "size"), Mean_Rating=("Book_Rating", "mean")
    )
    return add_scores(t, positive["Book_Rating"].mean(), bayes_m)


def cluster_top_sets(cb: pd.DataFrame, gp: pd.DataFrame, method: str,
                     top_n: int, clusters) -> tuple[dict, set]:
    """Top-N ISBN per klaster (dilengkapi buku global bila kurang) + top-N global."""
    col = SCORE_COLS[method]
    gorder = gp.sort_values([col, "N_Rating"], ascending=False)["ISBN"].tolist()
    top = (cb.sort_values(["Cluster", col, "N_Rating"], ascending=[True, False, False])
             .groupby("Cluster").head(top_n))
    lists = {c: g["ISBN"].tolist() for c, g in top.groupby("Cluster")}
    out = {}
    for c in clusters:
        lst = list(lists.get(c, []))
        if len(lst) < top_n:
            have = set(lst)
            lst += [i for i in gorder if i not in have][: top_n - len(lst)]
        out[c] = set(lst)
    return out, set(gorder[:top_n])


def recommend_coldstart(art: Artifacts, age, country: str, top_n: int = 10,
                        method: str | None = None) -> pd.DataFrame:
    cold = art.cold
    method = method or cold["method"]
    col = SCORE_COLS[method]
    cluster = assign_cluster(age, country, cold)
    cb, gp = art.tables["cluster_book"], art.tables["global_pop"]
    cand = (cb[cb["Cluster"] == cluster]
            .sort_values([col, "N_Rating"], ascending=False).head(top_n).copy())
    cand["Source"] = "Klaster"
    if len(cand) < top_n:
        extra = (gp[~gp["ISBN"].isin(cand["ISBN"])]
                 .sort_values([col, "N_Rating"], ascending=False)
                 .head(top_n - len(cand)).copy())
        extra["Source"] = "Global"
        extra["Cluster"] = cluster
        cand = pd.concat([cand, extra], ignore_index=True)
    out = cand.merge(art.books, on="ISBN", how="inner")
    out["Score"] = out[col]
    out.insert(0, "Rank", np.arange(1, len(out) + 1))
    return out
