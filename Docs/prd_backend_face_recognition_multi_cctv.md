# Product Requirements Document (PRD): Multi-CCTV Face Recognition Backend

## 1. Ringkasan Proyek (Project Overview)
Membangun layanan **Backend REST API & Real-Time AI Worker** berbasis Python untuk sistem pengenalan wajah (*Face Recognition*) terintegrasi dengan kamera IP CCTV (mendukung protokol RTSP seperti IMOU, TP-Link Tapo, Hikvision, dll.) maupun webcam. 

Sistem ini dirancang untuk lingkungan tertutup (*closed-loop*) seperti kafe, sekolah, kampus, atau riset akademik, memungkinkan pengguna/admin untuk:
1. Mendaftarkan identitas dan banyak sudut foto wajah (*multi-pose enrollment*) ke database.
2. Menambahkan dan mengelola kamera CCTV secara dinamis melalui input IP & kredensial (tanpa mengubah kode).
3. Memproses *stream* video CCTV secara *real-time* di latar belakang (*background worker*), mencocokkan wajah dengan database, dan mencatat log deteksi/kehadiran.

---

## 2. Tech Stack & Dependensi Wajib
Gunakan pustaka Python berikut untuk membangun sistem:
* **Web Framework & API:** `fastapi`, `uvicorn`, `python-multipart`
* **Database & ORM:** `sqlalchemy` (SQLite untuk tahap pengembangan/riset, mudah dimigrasi ke PostgreSQL)
* **Computer Vision & Face Detection:** `opencv-python` (menggunakan `cv2.FaceDetectorYN` / model ONNX **YuNet** yang tahan terhadap sudut wajah menoleh kiri/kanan)
* **Face Recognition (Feature Extraction):** `deepface`, `tf-keras` (menggunakan model `Facenet512`)
* **Komputasi Numerik:** `numpy`
* **Keamanan (Opsional/Direkomendasikan):** `cryptography` (untuk mengenkripsi password RTSP di database)

---

## 3. Struktur Direktori Proyek
AI coding assistant harus mengikuti struktur folder modular berikut:

```text
face-recognition-backend/
├── app/
│   ├── __init__.py
│   ├── main.py                  # Entry point FastAPI & lifecycle startup/shutdown worker
│   ├── database.py              # Konfigurasi koneksi SQLAlchemy & session DB
│   ├── models.py                # Skema tabel database (User, FaceEmbedding, Camera, DetectionLog)
│   ├── schemas.py               # Pydantic models untuk validasi request & response API
│   ├── api/
│   │   ├── __init__.py
│   │   ├── users.py             # Endpoint pendaftaran wajah & manajemen profil
│   │   ├── cameras.py           # Endpoint tambah/hapus/tes koneksi RTSP CCTV
│   │   └── logs.py              # Endpoint riwayat deteksi & statistik
│   ├── services/
│   │   ├── __init__.py
│   │   ├── face_engine.py       # Logika deteksi YuNet, ekstraksi FaceNet512, & Cosine Similarity
│   │   └── rtsp_builder.py      # Helper merakit URL RTSP dari merek kamera (IMOU, Tapo, dll.)
│   └── workers/
│       ├── __init__.py
│       └── stream_manager.py    # Multi-threaded CCTV stream reader & real-time matcher
├── models_weights/              # Penyimpanan otomatis file face_detection_yunet_2023mar.onnx
├── uploads/                     # Penyimpanan sementara foto pendaftaran & snapshot log
├── requirements.txt
└── README.md
```

---

## 4. Skema Database (`app/models.py`)

### Tabel 1: `users`
Menyimpan profil subjek/anggota yang terdaftar.
* `id`: Integer, Primary Key, Auto-increment
* `name`: String, Not Null (Nama lengkap atau kode subjek riset)
* `role_or_status`: String (Contoh: "Mahasiswa", "Karyawan", "Member VIP", atau data simulasi)
* `additional_info`: Text, Nullable (JSON string atau catatan tambahan)
* `created_at`: DateTime, Default `utcnow`

### Tabel 2: `face_embeddings`
Menyimpan vektor wajah (*multi-pose* per user). Satu user bisa memiliki banyak baris *embedding* (depan, serong kiri, serong kanan).
* `id`: Integer, Primary Key, Auto-increment
* `user_id`: Integer, Foreign Key (`users.id`, `ondelete="CASCADE"`)
* `pose_label`: String (Contoh: `"front"`, `"left"`, `"right"`)
* `embedding_json`: Text, Not Null (Array 512 float yang di-serialize ke JSON string)
* `image_path`: String, Nullable

### Tabel 3: `cameras`
Menyimpan daftar kamera CCTV yang ditambahkan oleh user melalui UI.
* `id`: Integer, Primary Key, Auto-increment
* `location_name`: String, Not Null (Contoh: `"Pintu Masuk Kafe"`, `"Kelas 3A"`)
* `brand`: String (Contoh: `"IMOU"`, `"TAPO"`, `"HIKVISION"`, `"CUSTOM"`)
* `ip_address`: String, Nullable
* `rtsp_url`: String, Not Null (URL lengkap hasil rakitan)
* `is_active`: Boolean, Default `True`
* `created_at`: DateTime, Default `utcnow`

### Tabel 4: `detection_logs`
Mencatat hasil pengenalan wajah dari CCTV.
* `id`: Integer, Primary Key, Auto-increment
* `user_id`: Integer, Foreign Key (`users.id`, `ondelete="SET NULL"`), Nullable (Null jika `"Unknown"`)
* `camera_id`: Integer, Foreign Key (`cameras.id`, `ondelete="CASCADE"`)
* `confidence_score`: Float (Nilai *Cosine Similarity* `0.0` - `1.0`)
* `snapshot_path`: String, Nullable (Path gambar potongan wajah saat terdeteksi)
* `detected_at`: DateTime, Default `utcnow`

---

## 5. Spesifikasi Fungsional & Endpoint API

### A. Manajemen User & Enrollment Wajah (`app/api/users.py`)
1. **`POST /api/users/register`**
   * **Input (`multipart/form-data`):** `name` (str), `role_or_status` (str), `files` (List of UploadFile - minimal 1 foto, disarankan 3 foto: depan, kiri, kanan).
   * **Proses:**
     * Simpan file foto sementara.
     * Jalankan deteksi wajah dengan YuNet untuk memastikan ada wajah yang jelas di setiap foto.
     * Ekstrak 512-d *embedding* menggunakan `DeepFace.represent(..., model_name="Facenet512", enforce_detection=False)`.
     * Simpan data user ke tabel `users` dan seluruh vektor ke tabel `face_embeddings`.
     * Beri sinyal ke `stream_manager` untuk memuat ulang *cache* vektor wajah di memori.
   * **Output:** JSON detail user beserta jumlah *embedding* yang berhasil disimpan.

2. **`GET /api/users`**
   * Menampilkan daftar seluruh user terdaftar beserta jumlah foto/pose yang dimiliki.

3. **`DELETE /api/users/{user_id}`**
   * Menghapus user beserta seluruh vektor wajahnya dan memperbarui *cache* memori.

### B. Manajemen Kamera CCTV (`app/api/cameras.py`)
1. **`POST /api/cameras/test-connection`**
   * **Input (JSON):** `brand`, `ip_address`, `username` (default `"admin"`), `password` (Safety Code IMOU), atau `custom_rtsp_url`.
   * **Proses:** Rakit URL RTSP menggunakan `rtsp_builder.py`, lalu coba buka *stream* menggunakan `cv2.VideoCapture(rtsp_url)` dengan timeout 5 detik dan baca 1 *frame*.
   * **Output:** Status sukses/gagal beserta *preview* gambar (base64 JPEG) jika berhasil terhubung.

2. **`POST /api/cameras`**
   * Menyimpan kamera baru ke database. Jika `is_active=True`, langsung jalankan *thread worker* baru di `stream_manager` tanpa perlu me-restart server FastAPI.

3. **`PATCH /api/cameras/{camera_id}/toggle`**
   * Mengaktifkan atau menonaktifkan pemrosesan AI pada kamera tertentu secara dinamis.

4. **`GET /api/cameras`**
   * Menampilkan daftar kamera beserta status koneksinya (`online` / `reconnecting` / `stopped`).

### C. Riwayat Log & Live Preview (`app/api/logs.py`)
1. **`GET /api/logs`**
   * Mengambil riwayat deteksi terbaru (mendukung filter `camera_id`, `user_id`, dan `limit`).
2. **`GET /api/cameras/{camera_id}/stream`** (Opsional untuk Dashboard)
   * Endpoint MJPEG *streaming* (`StreamingResponse`) yang menampilkan video CCTV lengkap dengan kotak deteksi (*bounding box*) dan nama subjek secara *real-time* di browser.

---

## 6. Spesifikasi Mesin AI & CCTV Worker

### A. `app/services/rtsp_builder.py`
Fungsi helper untuk merakit format RTSP sesuai merek kamera:
* **IMOU:** `rtsp://{username}:{password}@{ip}:554/cam/realmonitor?channel=1&subtype=1` *(gunakan `subtype=1` untuk sub-stream ringan)*
* **TP-Link Tapo:** `rtsp://{username}:{password}@{ip}:554/stream2`
* **Hikvision:** `rtsp://{username}:{password}@{ip}:554/Streaming/Channels/102`
* **CUSTOM:** Menggunakan string URL langsung dari user.

### B. `app/services/face_engine.py`
1. **Auto-Download Model:** Saat inisialisasi pertama kali, periksa apakah `models_weights/face_detection_yunet_2023mar.onnx` ada. Jika belum, unduh otomatis dari repositori resmi OpenCV Zoo.
2. **In-Memory Vector Cache:** Muat semua `embedding_json` dari database ke dalam matriks NumPy di RAM saat aplikasi mulai agar pencocokan berjalan dalam hitungan milidetik tanpa *query* database berulang kali.
3. **Threshold Pencocokan:** Gunakan *Cosine Similarity* dengan ambang batas default `0.60` (dapat dikonfigurasi melalui environment variable `SIMILARITY_THRESHOLD`).

### C. `app/workers/stream_manager.py`
1. **Arsitektur Multi-Threading:** Setiap kamera aktif di database dijalankan pada `threading.Thread` tersendiri.
2. **Optimasi Performa (Frame Skipping):** Baca *frame* terus-menerus dari `cv2.VideoCapture` (dengan `CAP_PROP_BUFFERSIZE = 1` agar tidak terjadi penumpukan buffer/delay), namun jalankan inferensi `FaceNet512` setiap **5 frame sekali** (`frame_count % 5 == 0`).
3. **Anti-Spam Log (Cooldown):** Jika wajah yang sama terdeteksi terus-menerus di depan kamera yang sama, simpan ke tabel `detection_logs` maksimal **1 kali setiap 30 detik** (*cooldown period*) agar database tidak penuh dengan log duplikat.
4. **Auto-Reconnect:** Jika `cap.read()` mengembalikan `False` (koneksi Wi-Fi CCTV terputus), tutup koneksi, tunggu 3 detik, dan sambungkan ulang secara otomatis dalam loop tanpa mematikan aplikasi.

---

## 7. Urutan Implementasi untuk AI Coding Assistant
Instruksikan AI coding Anda untuk membangun proyek ini secara bertahap dengan urutan berikut:
1. Buat `requirements.txt`, `app/database.py`, dan `app/models.py`.
2. Implementasikan `app/services/rtsp_builder.py` dan `app/services/face_engine.py` (pastikan fungsi ekstraksi vektor dan perbandingan *Cosine Similarity* teruji).
3. Implementasikan endpoint CRUD pada `app/api/users.py` dan `app/api/cameras.py`.
4. Implementasikan `app/workers/stream_manager.py` untuk pemrosesan latar belakang multi-kamera dengan mekanisme *cooldown* dan *auto-reconnect*.
5. Satukan seluruh router dan siklus hidup *background worker* (`lifespan` FastAPI) di dalam `app/main.py`, serta aktifkan dokumentasi otomatis Swagger UI (`/docs`) dan CORS agar siap dihubungkan ke *frontend* apa pun.