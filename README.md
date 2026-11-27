# Multi-CCTV Face Recognition Backend

Backend REST API + real-time AI worker untuk pengenalan wajah multi-kamera. Dibangun dengan **FastAPI**, **SQLAlchemy**, **OpenCV YuNet**, dan **DeepFace FaceNet512**. Mendukung CCTV RTSP (IMOU, TP-Link Tapo, Hikvision, Dahua), aplikasi kamera HP (IP Webcam / DroidCam), dan webcam laptop.

> Proyek ini ditujukan untuk lingkungan tertutup (kafe, kelas, kampus, riset) dengan persetujuan subjek yang direkam. Baca bagian **Privasi & Etika** sebelum digunakan.

---

## 1. Fitur

- **Multi-camera worker**: satu thread pembaca per kamera, inference dijalankan di executor terpisah agar stream tetap ringan.
- **Deteksi wajah YuNet** yang relatif tahan sudut menoleh, dengan auto-download model ONNX.
- **FaceNet512 (DeepFace)** untuk ekstraksi embedding 512 dimensi.
- **Multi-pose enrollment**: 1–6 foto per orang (depan, kiri, kanan, dst.).
- **Cache vektor di RAM**: pencocokan cosine similarity dilakukan dengan satu operasi matriks NumPy (milidetik), bukan query DB berulang.
- **Anti-spam log**: cooldown 30 detik per orang/kamera (unknown juga di-cooldown per kamera).
- **Auto-reconnect**: kamera yang terputus disambung ulang otomatis tanpa restart server.
- **MJPEG live preview** lengkap dengan bounding box dan nama, plus endpoint snapshot JPEG.
- **Manajemen kamera dinamis** lewat API tanpa mengubah kode/restart.
- **Keamanan**: API key, password RTSP/HTTP dienkripsi Fernet, URL sensitif selalu di-mask, validasi upload, path traversal protection, rate limit endpoint berat.
- **Siap integrasi**: OpenAPI/Swagger di `/docs`, CORS, response JSON konsisten, timestamp UTC ISO-8601 dengan suffix `Z`.
- **Dev-friendly**: webcam laptop dan IP camera HP didukung langsung; tersedia script one-command.

---

## 2. Struktur Proyek

```text
.
├── app/
│   ├── main.py                  # FastAPI app, lifespan, warmup, router
│   ├── config.py                # Semua konfigurasi via environment/.env
│   ├── database.py              # Engine, session, SQLite PRAGMA (FK, WAL)
│   ├── models.py                # User, FaceEmbedding, Camera, DetectionLog
│   ├── schemas.py               # Pydantic request/response
│   ├── security.py              # API key, Fernet encryption, rate limit
│   ├── middleware.py            # Body size limit, security headers (ASGI)
│   ├── utils.py                 # URL masking, path safety, UTC helpers
│   ├── api/
│   │   ├── users.py             # Enrollment & manajemen user
│   │   ├── cameras.py           # CRUD kamera, test connection, MJPEG
│   │   ├── logs.py              # Riwayat, statistik, snapshot
│   │   ├── health.py            # Health check
│   │   └── deps.py              # Dependency injection
│   ├── services/
│   │   ├── face_engine.py       # YuNet + FaceNet512 + vector cache
│   │   ├── rtsp_builder.py      # Perakitan URL per merek kamera
│   │   ├── camera_source.py     # Resolve URL + decrypt password
│   │   ├── video_source.py      # OpenCV capture & probe
│   │   └── storage.py           # Penyimpanan file aman
│   └── workers/
│       └── stream_manager.py    # Worker multi-kamera, cooldown, reconnect
├── models_weights/              # Model YuNet (auto-download)
├── uploads/                     # Foto enrollment & snapshot deteksi
├── data/                        # SQLite database (default)
├── scripts/
│   ├── dev_add_cameras.py       # Tambah webcam + IP cam HP sekali jalan
│   └── check_face_engine.py     # Uji deteksi/embedding pada foto lokal
├── tests/                       # Unit + API tests (tanpa model berat)
├── .env.example
├── requirements.txt
└── README.md
```

> Catatan: file `main.py` di root adalah demo lama satu-file (webcam + DeepFace). Entry point layanan ini adalah `app/main.py`, dijalankan dengan `uvicorn app.main:app`. File demo lama dibiarkan agar eksperimen awal tetap dapat dibuka.

---

## 3. Instalasi

### Prasyarat

- Python **3.10–3.13**
- Webcam laptop (opsional)
- CCTV RTSP atau HP dengan aplikasi IP camera (opsional)
- RAM minimal 4 GB (TensorFlow + model FaceNet512); 8 GB lebih nyaman

> Repo ini sudah memiliki virtualenv di folder `face/`. Jika ingin memakainya langsung, lewati langkah pembuatan venv.

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Jika memakai venv yang sudah ada:

```bash
face\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### Menjalankan server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Atau:

```bash
python -m app.main
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>
- Health: <http://127.0.0.1:8000/api/health>

Saat pertama kali dijalankan, model YuNet diunduh otomatis ke `models_weights/`. Bobot FaceNet512 diunduh DeepFace ke `~/.deepface/weights` (sekitar 95 MB). Proses warmup memakan waktu ±20–30 detik pada CPU; API tetap bisa diakses dan status model terlihat di `/api/health`.

---

## 4. Konfigurasi Keamanan

Edit `.env`:

```dotenv
ENVIRONMENT=production
API_KEY=hasil-generate-yang-panjang
SECRET_KEY=random-string-panjang
FERNET_KEY=hasil-Fernet.generate_key()
CORS_ORIGINS=https://dashboard.example.com
```

Generate nilai:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

- Jika `API_KEY` kosong, autentikasi **nonaktif** (hanya untuk development).
- `FERNET_KEY` dipakai untuk mengenkripsi password kamera. Jika `FERNET_KEY` diganti setelah kamera tersimpan, password lama tidak bisa didekripsi — hapus dan tambahkan ulang kamera.
- Endpoint media (`/stream`, `/snapshot`, foto enrollment, snapshot log) menerima `?api_key=` karena tag `<img>` browser tidak bisa mengirim header. Jangan pakai query key di URL yang dibagikan.
- Untuk akses internet, taruh di belakang reverse proxy HTTPS (Caddy/Nginx) dan batasi jaringan.

---

## 5. Development Mode: Webcam Laptop + IP Camera HP

### 5.1 Webcam laptop

Cara tercepat:

```bash
python scripts/dev_add_cameras.py
```

Script akan mengetes webcam dan mendaftarkannya. Atau lewat API:

```bash
curl -X POST http://127.0.0.1:8000/api/cameras \
  -H "Content-Type: application/json" \
  -H "X-API-Key: API_KEY_KAMU" \
  -d '{
    "location_name": "Laptop Camera",
    "brand": "WEBCAM",
    "device_index": 0,
    "is_active": true
  }'
```

- `device_index=0` biasanya webcam utama; coba `1` jika ada kamera eksternal.
- Di Windows, backend `CAP_DSHOW` dipakai agar kamera terbuka cepat.
- Jika webcam sedang dipakai aplikasi lain (Zoom/Meet), worker akan gagal membuka dan terus reconnect. Tutup aplikasi tersebut.

### 5.2 Android — IP Webcam

1. Install aplikasi **IP Webcam** (Pavel Khlebnikov) di HP.
2. Hubungkan HP dan laptop ke Wi-Fi yang sama.
3. Buka aplikasi → **Start server**. Catat alamat, misalnya `http://192.168.1.70:8080`.
4. Tes dari browser laptop: <http://192.168.1.70:8080/video>.
5. Daftarkan:

```bash
python scripts/dev_add_cameras.py --phone-ip 192.168.1.70
```

Atau lewat API:

```bash
curl -X POST http://127.0.0.1:8000/api/cameras \
  -H "Content-Type: application/json" \
  -d '{
    "location_name": "HP Android",
    "brand": "IP_WEBCAM",
    "ip_address": "192.168.1.70",
    "port": 8080,
    "is_active": true
  }'
```

URL yang dirakit otomatis: `http://192.168.1.70:8080/video`.

### 5.3 Android — DroidCam

```bash
python scripts/dev_add_cameras.py --phone-ip 192.168.1.70 --phone-brand DROIDCAM
```

DroidCam memakai port `4747` → `http://192.168.1.70:4747/video`.

### 5.4 iPhone / aplikasi lain

Gunakan brand `CUSTOM` dan URL MJPEG/RTSP dari aplikasi:

```bash
python scripts/dev_add_cameras.py --phone-url http://192.168.1.70:8080/video
```

Atau:

```bash
curl -X POST http://127.0.0.1:8000/api/cameras \
  -H "Content-Type: application/json" \
  -d '{
    "location_name": "iPhone Camera",
    "brand": "CUSTOM",
    "custom_rtsp_url": "http://192.168.1.70:8080/video",
    "is_active": true
  }'
```

### 5.5 CCTV RTSP

| Brand | Format URL |
|---|---|
| IMOU | `rtsp://user:pass@ip:554/cam/realmonitor?channel=1&subtype=1` |
| TP-Link Tapo | `rtsp://user:pass@ip:554/stream2` |
| Hikvision | `rtsp://user:pass@ip:554/Streaming/Channels/102` |
| Dahua | `rtsp://user:pass@ip:554/cam/realmonitor?channel=1&subtype=1` |
| CUSTOM | URL RTSP/HTTP apa pun |

Contoh IMOU:

```bash
curl -X POST http://127.0.0.1:8000/api/cameras \
  -H "Content-Type: application/json" \
  -d '{
    "location_name": "Pintu Masuk",
    "brand": "IMOU",
    "ip_address": "192.168.1.50",
    "username": "admin",
    "password": "SAFETY_CODE_IMOU",
    "is_active": true
  }'
```

- `password` dienkripsi di database dan tidak pernah dikembalikan API.
- Gunakan substream (`subtype=1` / `stream2` / channel `102`) agar CPU ringan.
- Tes URL terlebih dahulu di VLC: **Media → Open Network Stream**.

### 5.6 Tes koneksi + preview sebelum simpan

```bash
curl -X POST http://127.0.0.1:8000/api/cameras/test-connection \
  -H "Content-Type: application/json" \
  -d '{
    "brand": "IP_WEBCAM",
    "ip_address": "192.168.1.70",
    "timeout_seconds": 8
  }'
```

Response berisi `success`, `message`, `latency_ms`, dan `preview_base64` (JPEG) jika berhasil.

---

## 6. API Ringkas

Semua endpoint di bawah prefix `/api`. Jika `API_KEY` diisi, kirim header `X-API-Key: <key>` (atau `Authorization: Bearer <key>`). Pengecualian: `/api/health`, `/health`, `/`, `/docs`, dan `/openapi.json` bersifat publik agar mudah dipakai oleh probe/monitoring dan dokumentasi.

| Method | Path | Fungsi |
|---|---|---|
| POST | `/users/register` | Daftarkan user + 1–6 foto (`multipart/form-data`) |
| GET | `/users` | List user (search, pagination) |
| GET | `/users/{id}` | Detail user + pose |
| GET | `/users/{id}/embeddings/{eid}/image` | Foto enrollment |
| DELETE | `/users/{id}` | Hapus user, embedding, foto |
| GET | `/cameras/brands` | Daftar brand + field yang dibutuhkan |
| POST | `/cameras/test-connection` | Tes stream + preview JPEG base64 |
| POST | `/cameras` | Tambah kamera + langsung jalankan worker |
| GET | `/cameras` | List kamera + status (`online`/`reconnecting`/`stopped`) |
| GET | `/cameras/{id}` | Detail kamera |
| PATCH | `/cameras/{id}/toggle` | Aktif/nonaktifkan AI (body opsional `{ "is_active": true }`) |
| POST | `/cameras/{id}/restart` | Restart worker kamera |
| DELETE | `/cameras/{id}` | Hapus kamera + log deteksinya |
| GET | `/cameras/{id}/stream` | MJPEG live preview + bounding box |
| GET | `/cameras/{id}/snapshot` | Snapshot JPEG terbaru |
| GET | `/logs` | Riwayat deteksi (filter `camera_id`, `user_id`, `known`, waktu) |
| GET | `/logs/stats` | Statistik `period_hours` (default 24) |
| GET | `/logs/{id}/snapshot` | Snapshot wajah saat deteksi |
| GET | `/health` | Status DB, model, cache, worker |

### Contoh enrollment

```bash
curl -X POST http://127.0.0.1:8000/api/users/register \
  -H "X-API-Key: API_KEY_KAMU" \
  -F "name=Muhamad Fadli" \
  -F "role_or_status=Mahasiswa" \
  -F "pose_labels=front,left,right" \
  -F "files=@foto_fadli_depan.jpg" \
  -F "files=@foto_fadli_kiri.jpg" \
  -F "files=@foto_fadli_kanan.jpg"
```

Python:

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", timeout=120) as client:
    with open("foto_fadli_depan.jpg", "rb") as f1, \
         open("foto_fadli_kiri.jpg", "rb") as f2, \
         open("foto_fadli_kanan.jpg", "rb") as f3:
        response = client.post(
            "/api/users/register",
            headers={"X-API-Key": "API_KEY_KAMU"},
            data={
                "name": "Muhamad Fadli",
                "role_or_status": "Mahasiswa",
                "pose_labels": "front,left,right",
            },
            files=[
                ("files", ("depan.jpg", f1, "image/jpeg")),
                ("files", ("kiri.jpg", f2, "image/jpeg")),
                ("files", ("kanan.jpg", f3, "image/jpeg")),
            ],
        )
    response.raise_for_status()
    print(response.json())
```

Semua foto diproses **all-or-nothing**: jika satu foto tidak terdeteksi wajah, seluruh pendaftaran ditolak dengan detail error per foto.

### Live preview di browser

```html
<img
  src="http://127.0.0.1:8000/api/cameras/1/stream?api_key=API_KEY_KAMU"
  alt="Live CCTV"
  style="max-width: 100%"
/>
```

Jika `API_KEY` kosong (development), hilangkan query `api_key`.

### Integrasi frontend (fetch)

```javascript
const BASE = "http://127.0.0.1:8000";
const headers = { "X-API-Key": "API_KEY_KAMU" };

const cameras = await fetch(`${BASE}/api/cameras`, { headers }).then((r) => r.json());
const logs = await fetch(`${BASE}/api/logs?limit=20`, { headers }).then((r) => r.json());
```

- Response timestamp memakai UTC dan suffix `Z`.
- URL media yang dikembalikan bersifat **relatif** terhadap base URL API.
- `stream_url`/`snapshot_url` sudah disertakan pada response kamera.

---

## 7. Cara Kerja AI Worker

1. Saat startup, semua kamera `is_active=true` dijalankan pada thread masing-masing.
2. Thread membaca frame terus-menerus. Setiap `FRAME_SKIP` (default 5) frame, frame dikirim ke executor inference.
3. Executor menjalankan YuNet → crop wajah → FaceNet512 → cosine similarity terhadap cache vektor.
4. Jika skor ≥ `SIMILARITY_THRESHOLD` (default 0.60), wajah dianggap dikenal.
5. Hasil dicatat ke `detection_logs` maksimal sekali per 30 detik untuk orang/kamera yang sama.
6. Overlay digambar pada frame; JPEG hanya di-encode saat ada penonton MJPEG/snapshot (hemat CPU).
7. Jika `cap.read()` gagal, worker menutup koneksi, menunggu 3 detik, lalu reconnect otomatis.
8. Enrollment user baru langsung memuat ulang cache tanpa restart.

Catatan performa:

- Model FaceNet di-share dan inference diserialisasi oleh lock. Ini aman untuk TensorFlow, tetapi banyak kamera akan berbagi kapasitas inference yang sama.
- Untuk 1–4 kamera CPU modern biasanya cukup dengan `INFERENCE_WORKERS=1`, `FRAME_SKIP=5`, dan substream 640×480.
- Untuk lebih banyak kamera: naikkan `FRAME_SKIP`, turunkan `INFERENCE_MAX_WIDTH`, atau gunakan GPU.
- Encoding MJPEG hanya aktif ketika ada viewer. `STREAM_JPEG_FPS` mengatur FPS preview.

---

## 8. Environment Variables Penting

| Variable | Default | Keterangan |
|---|---|---|
| `API_KEY` | kosong | Kosong = auth nonaktif (dev) |
| `SECRET_KEY` | `change-me...` | Turunan kunci enkripsi jika `FERNET_KEY` kosong |
| `FERNET_KEY` | kosong | Kunci enkripsi password kamera |
| `CORS_ORIGINS` | `*` | Pisahkan dengan koma |
| `DATABASE_URL` | SQLite `data/face_recognition.db` | Bisa PostgreSQL |
| `SIMILARITY_THRESHOLD` | `0.60` | Turunkan jika false negative, naikkan jika false positive |
| `FRAME_SKIP` | `5` | Inference tiap N frame |
| `DETECTION_COOLDOWN_SECONDS` | `30` | Anti-spam log |
| `RECONNECT_DELAY_SECONDS` | `3` | Jeda reconnect |
| `INFERENCE_MAX_WIDTH` | `640` | Resize frame untuk deteksi |
| `STREAM_JPEG_FPS` | `12` | FPS preview MJPEG |
| `MAX_UPLOAD_MB` | `15` | Batas per file enrollment |
| `LOG_UNKNOWN_FACES` | `true` | Simpan log wajah tidak dikenal |
| `SAVE_UNKNOWN_SNAPSHOTS` | `false` | Simpan crop wajah unknown |
| `WARMUP_ON_STARTUP` | `true` | Load model di background saat startup |

Daftar lengkap ada di `.env.example` dan `app/config.py`.

---

## 9. Pengujian

Pasang dependensi test sekali saja:

```bash
pip install -r requirements-dev.txt
```

Lalu jalankan:

```bash
python -m pytest
```

Jika memakai virtualenv bawaan repo:

```bash
face/Scripts/python.exe -m pytest
```

Test yang disertakan tidak memuat TensorFlow/model berat:

- perakitan URL RTSP/HTTP/webcam,
- enkripsi password dan masking URL,
- cache embedding + cosine similarity,
- API auth, health, brands, validasi kamera.

Verifikasi model pada foto asli:

```bash
python scripts/check_face_engine.py
```

Script akan menampilkan jumlah wajah, box, dan matriks cosine similarity antar foto.

---

## 10. Troubleshooting

| Masalah | Solusi |
|---|---|
| Webcam tidak terbuka | Tutup Zoom/Meet/Teams; coba `device_index=1`; cek izin kamera Windows |
| RTSP timeout | Tes URL di VLC; pastikan IP/port/user/password benar; gunakan substream; cek Wi-Fi |
| HP tidak bisa diakses | HP dan laptop harus satu jaringan; matikan AP isolation; tes `http://IP:8080/video` di browser laptop |
| `cv2.FaceDetectorYN` tidak ada | `pip install opencv-contrib-python` |
| Error TensorFlow/Keras | Pastikan `tf-keras` terpasang; aplikasi sudah menyetel `TF_USE_LEGACY_KERAS=1` |
| Model lambat/first request lama | Tunggu warmup; cek `/api/health`; turunkan `INFERENCE_MAX_WIDTH` |
| Password kamera tidak bisa didekripsi | `FERNET_KEY`/`SECRET_KEY` berubah — hapus dan tambah ulang kamera |
| 401 Unauthorized | Kirim `X-API-Key`; atau kosongkan `API_KEY` saat development |
| CORS error | Tambahkan origin frontend ke `CORS_ORIGINS` |
| SQLite `database is locked` | Jangan jalankan dua proses write; WAL sudah aktif; untuk produksi gunakan PostgreSQL |
| Wajah dikenal sering Unknown | Tambah foto pose lain; turunkan threshold sedikit (mis. 0.55); pastikan pencahayaan cukup |

---

## 11. Migrasi ke PostgreSQL

```bash
pip install "psycopg[binary]"
```

```dotenv
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/face_recognition
```

Tabel dibuat otomatis saat startup. Untuk produksi jangka panjang, gunakan Alembic untuk migrasi versi skema.

---

## 12. Catatan Produksi

- Jalankan di belakang HTTPS reverse proxy; jangan expose Uvicorn langsung ke internet.
- Set `ENVIRONMENT=production`, `DEBUG=false`, `API_KEY`, `SECRET_KEY`, `FERNET_KEY`, dan `CORS_ORIGINS`.
- Backup `data/` dan `uploads/` secara berkala. Keduanya berisi data biometrik sensitif.
- Batasi akses jaringan ke kamera dan server (VLAN/firewall).
- Pantau `/api/health`; status `degraded` menandakan DB atau model bermasalah.
- Log server tidak pernah menulis password kamera, tetapi tetap lindungi file log.

---

## 13. Privasi & Etika

Sistem ini memproses data biometrik. Gunakan hanya untuk subjek yang memberikan persetujuan, sediakan mekanisme penghapusan data (endpoint `DELETE /api/users/{id}`), dan patuhi regulasi perlindungan data yang berlaku di lingkungan Anda. Untuk riset akademik, dokumentasikan tujuan, masa retensi, dan prosedur anonimisasi.
