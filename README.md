# Profil Hotel versi 2 — hotelmu terasa bintang berapa? (teks + foto, siap deploy ke Vercel)

Website statis: tempel review satu hotel -> topik yang dibahas tamu -> perkiraan hotel itu paling mirip bintang berapa,
dibanding hotel sejenis. Semua dihitung **di browser** (tidak ada server, tidak ada API key, tidak ada model bahasa besar).

```
public/               website (index.html, styles.css, app.js, profile.js, profile_model.json, img/)
train/                pipeline data + model (tidak ikut di-deploy)
  audit_and_clean.py  pembersihan data (log di reports/)
  eda.py              eksplorasi data
  profile_topics.py   penemuan topik (NMF) -> leksikon topik
  profile_pipeline.py fitur per hotel, model bintang, benchmark, asosiasi rating, hotel contoh -> public/profile_model.json
  profile_figs.py     grafik halaman Hasil
  profile_ref.py + test_parity.py   uji: hasil Python = hasil JS
  qwen_*.py, compare_qwen.py        paket Qwen3-VL (opsional)
  arsip_skor_aspek/   versi lama (skor 6 aspek), tidak dipakai
vercel.json
```

## Deploy ke Vercel (tanpa terminal)
1. Upload SEMUA isi folder ini ke repo GitHub (kecuali `train/data_*.csv`, sudah di .gitignore).
2. vercel.com -> Add New -> Project -> pilih repo -> Import. Framework Preset = **Other**, kosongkan Build Command.
3. Deploy. Tidak ada Environment Variable yang dibutuhkan.

## Coba di laptop
```
python -m http.server 8000 -d public      # lalu buka http://localhost:8000
```

## Dataset bertambah
```
cd train
pip install -r requirements.txt
python update_all.py --data data_combine.csv
```
Lalu commit + push. Hotel dengan kurang dari 5 review berteks tidak ikut dilatih.

## Catatan
- Topik: NMF pada kalimat, 11 topik diberi nama dan kata kuncinya dilengkapi dari kosakata data (bukan BERTopic).
- Perkiraan bintang: regresi logistik pada % review per topik + wilayah. Diuji pada 20% hotel yang disisihkan.
- Foto belum dianalisis (bagian "difoto tapi tidak ditulis" menunggu tema foto).
- Hotel contoh disamarkan; mereka tidak dipakai saat model belajar.

## Versi 2: foto
- Pengguna bisa mengunggah sampai 20 foto. Foto dikenali di browser dengan OpenCLIP ViT-B-32 (laion2b_s34b_b79k), model yang sama dengan skripsi,
  lalu dicocokkan ke 20 pusat kelompok K-means skripsi dan digabung jadi 16 tema (`public/photo_model.json`).
- File model: `public/model/clip_vision_fp16.onnx.part0` dan `.part1` (total sekitar 180 MB, dipecah karena batas 100 MB per file di GitHub; disambung lagi di browser,
  diunduh sekali lalu disimpan di cache browser). Runtime: `public/vendor/` (onnxruntime-web). Resize foto meniru bicubic PIL seperti di skripsi.
- Uji di browser pada 283 foto contoh dataset: 100% tema dan 99,6% kelompok sama dengan hasil skripsi.
- Peluang tiap tema foto per kelas bintang = rata-rata per hotel bagian foto tiap tema (41.038 foto, 926 hotel).
- Uji pada ulasan dari hotel yang tidak dipakai saat belajar (fold 0, 1.898 ulasan): tebakan tepat naik dari 29% (teks saja) menjadi 34% (teks + foto),
  dan yang meleset paling jauh satu bintang naik dari 62% menjadi 70%.
- Skrip pembuatan: `train/foto/` (butuh folder skripsi Thesis_2_Multimodal_Hotel).
- GitHub akan memberi peringatan untuk file di atas 50 MB (kedua bagian model sekitar 90 MB). Itu normal.

## Versi 3: perhitungan di backend (branch `backend-api`)
- Pengenalan foto (OpenCLIP) dan perkiraan bintang dihitung di backend (repo `hotel-apps-demo`, folder `backend/`), bukan di browser. Folder `public/model` dan `public/vendor` (±180 MB) dihapus.
- Atur alamat backend di `public/index.html`: `window.HOTEL_API_URL = "https://nama-space.hf.space"`.
- Cadangan: kalau alamat kosong atau server tidak menjawab, teks dihitung di browser dengan `profile.js` dan pengguna memilih jenis foto sendiri. Hasil cadangan diberi catatan di halaman.
- `profile_model.json` dan `photo_model.json` (kecil) tetap dipakai sebagai data tampilan (nama topik/tema). Kalau model backend diganti dengan daftar topik berbeda, tampilan jatuh ke cadangan (`topic_mismatch`) sampai tampilan disesuaikan.
