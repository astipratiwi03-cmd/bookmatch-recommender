# 📚 BookMatch — Hybrid Book Recommender (Book-Crossing)

Content-Based + Collaborative Filtering (item-based & model-based SVD) dengan **α optimal hasil tuning**,
plus rekomendasi **pengguna baru** (K-Means usia + negara), dengan dashboard Streamlit.

## Halaman dashboard
* **Onboarding** (kunjungan pertama): nama, usia & negara, buku favorit, atau *Browse as guest*.
* **For You**, **Discover**, **Similar Books**, **My Shelf**, **Insights**, **Model Lab**.
* Profil dan rak tersimpan hanya selama sesi (tanpa password / database).

## Struktur repo
```
├── Hybrid_Method_Book_Ratings.ipynb   # pipeline: preprocessing → model → tuning → evaluasi → ekspor artefak
├── recsys.py                          # inti model (ditulis otomatis oleh notebook, dipakai juga app.py)
├── app.py                             # dashboard Streamlit
├── requirements.txt
├── .streamlit/config.toml             # tema
├── artifacts/                         # dihasilkan notebook (WAJIB di-commit agar app bisa jalan)
└── data/                              # BX-Books.csv, BX-Users.csv, BX-Book-Ratings.csv (TIDAK di-commit)
```

## Cara pakai
1. Taruh 3 file `BX-*.csv` di folder `data/`.
2. Jalankan notebook dari atas ke bawah (`pip install jupyter matplotlib` bila perlu). Notebook otomatis membuat `artifacts/`, `app.py`, `requirements.txt`, `.streamlit/config.toml`, `.gitignore`, `README.md`, dan mengemas semuanya ke `bookmatch_dashboard.zip` (terunduh otomatis di Colab).
3. Jalankan dashboard:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Deploy: push ke GitHub → [share.streamlit.io](https://share.streamlit.io) → pilih repo, *Main file path* = `app.py`.

## Catatan
* Hanya `artifacts/` (ukuran kecil) yang dibutuhkan saat deploy; data mentah tidak perlu di-commit.
* Parameter (filter user/buku, rank SVD, grid α, jumlah klaster, dll.) ada di sel *PARAMETER* notebook.
