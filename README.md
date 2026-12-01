# SentraVision — Multi-Tenant Face Recognition

Sistem pemantauan video dan pengenalan wajah multi-kamera dengan backend **FastAPI**, **SQLAlchemy**, **OpenCV YuNet**, **DeepFace FaceNet512**, serta frontend dashboard **Vite/JavaScript**. Mendukung CCTV RTSP (IMOU, TP-Link Tapo, Hikvision, Dahua), kamera HP (IP Webcam / DroidCam), dan webcam laptop. Backend mendukung beberapa organisasi (tenant) dengan API key dan pembatasan data per organisasi.

> Proyek ini ditujukan untuk lingkungan tertutup (kafe, kelas, kampus, riset) dengan persetujuan subjek yang direkam. Baca bagian **Privasi & Etika** sebelum digunakan.

---

## 1. Fitur

- **Multi-camera worker**: satu thread pembaca per kamera, inference dijalankan di executor terpisah agar stream tetap ringan.
- **Deteksi wajah YuNet** yang relatif tahan sudut menoleh, dengan auto-download model ONNX.
- **FaceNet512 (DeepFace)** untuk ekstraksi embedding 512 dimensi.
- **Multi-pose enrollment**: 1–6 foto per orang (depan, kiri, kanan, dst.).
- **Cache vektor di RAM**: pencocokan cosine similarity dilakukan dengan satu operasi matriks NumPy (milidetik), bukan query DB berulang.
- **Anti-spam log**: cooldown dapat dikonfigurasi per orang/kamera (unknown di-cooldown per kamera).
- **Auto-reconnect**: kamera yang terputus disambung ulang otomatis tanpa restart server.
- **MJPEG live preview** lengkap dengan bounding box dan nama, plus endpoint snapshot JPEG.
- **Manajemen kamera dinamis** lewat API tanpa mengubah kode/restart.
- **Multi-tenant**: organisasi untuk kategori pendidikan, bisnis, keamanan, atau umum; setiap tenant memakai API key sendiri dan hanya dapat mengakses data organisasinya.
- **Alert & webhook**: klasifikasi event `VERIFIED`, `UNKNOWN_ALERT`, dan `BLACKLIST_ALERT`; pengiriman event ke webhook organisasi melalui dispatcher background.
- **Frontend dashboard SentraVision**: monitor kamera langsung, statistik dan riwayat, pengelolaan organisasi/subjek/kamera, serta pengaturan koneksi API.
- **Keamanan**: API key admin dan tenant, password kamera dienkripsi Fernet, URL sensitif di-mask, validasi upload, path traversal protection, dan rate limit endpoint berat.
- **Siap integrasi**: OpenAPI/Swagger di `/docs`, CORS, response JSON konsisten, timestamp UTC ISO-8601 dengan suffix `Z`.
- **Dev-friendly**: webcam laptop dan IP camera HP didukung langsung; tersedia script one-command.

---

## 2. Struktur Proyek

```text
.
├── app/
│   ├── main.py                  # FastAPI app, lifespan, warmup, router
│   ├── config.py                # Semua konfigurasi via environment/.env
│   ├── database.py              # Engine, session, tuning PostgreSQL/SQLite
│   ├── models.py                # Organization, User, FaceEmbedding, Camera, DetectionLog
│   ├── schemas.py               # Pydantic request/response
│   ├── security.py              # API key admin/tenant, Fernet, rate limit
│   ├── middleware.py            # Body size limit, security headers (ASGI)
│   ├── utils.py                 # URL masking, path safety, UTC helpers
│   ├── api/
│   │   ├── users.py             # Enrollment & manajemen user
│   │   ├── cameras.py           # CRUD kamera, test connection, MJPEG
│   │   ├── logs.py              # Riwayat, statistik, snapshot
│   │   ├── organizations.py     # Organisasi, API key tenant, webhook
│   │   ├── health.py            # Health check
│   │   └── deps.py              # Dependency injection
│   ├── services/
│   │   ├── face_engine.py       # YuNet + FaceNet512 + vector cache
│   │   ├── rtsp_builder.py      # Perakitan URL per merek kamera
│   │   ├── camera_source.py     # Resolve URL + decrypt password
│   │   ├── video_source.py      # OpenCV capture & probe
│   │   ├── storage.py           # Penyimpanan file aman
│   │   └── event_dispatcher.py  # Pengiriman webhook background
│   └── workers/
│       └── stream_manager.py    # Worker multi-kamera, cooldown, reconnect
├── frontend/                    # Dashboard Vite + JavaScript
│   ├── src/api/client.js        # Client API dan konfigurasi koneksi
│   ├── src/main.js              # Dashboard dan interaksi UI
│   └── vite.config.js           # Dev server + proxy /api ke backend
├── models_weights/              # Model YuNet (auto-download)
├── uploads/                     # Foto enrollment & snapshot deteksi
├── data/                        # Data runtime (database kini di PostgreSQL)
├── scripts/
│   ├── dev_add_cameras.py       # Tambah webcam + IP cam HP sekali jalan
│   ├── migrate_sqlite_to_postgres.py  # Salin data SQLite lama ke PostgreSQL
│   └── check_face_engine.py     # Uji deteksi/embedding pada foto lokal
├── tests/                       # Unit + API tests (tanpa model berat)
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

> Catatan: file `main.py` di root adalah demo lama satu-file (webcam + DeepFace). Entry point layanan ini adalah `app/main.py`, dijalankan dengan `uvicorn app.main:app`. File demo lama dibiarkan agar eksperimen awal tetap dapat dibuka.

---

## 3. Instalasi

### Prasyarat

- Python **3.10–3.13**
- PostgreSQL **14+** (mis. bawaan Laragon) yang sudah berjalan
- Webcam laptop (opsional)
- CCTV RTSP atau HP dengan aplikasi IP camera (opsional)
- RAM minimal 4 GB (TensorFlow + model FaceNet512); 8 GB lebih nyaman

> Repo ini sudah memiliki virtualenv di folder `face/`. Jika ingin memakainya langsung, lewati langkah pembuatan venv.

### Menyiapkan PostgreSQL

Buat role dan database aplikasi (sekali saja). Contoh dengan `psql` bawaan Laragon:

```bash
psql -U postgres -h localhost -c "CREATE ROLE face_app WITH LOGIN PASSWORD 'ganti-password-ini';"
psql -U postgres -h localhost -c "CREATE DATABASE face_recognition OWNER face_app ENCODING 'UTF8';"
```

Lalu isi kredensial pada `.env` (lihat bagian Database di bawah). Tabel dibuat otomatis saat startup pertama.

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

### Menjalankan backend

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

### Menjalankan frontend

Frontend berada di folder tersendiri dan membutuhkan Node.js/npm:

```bash
cd frontend
npm install
npm run dev
```

Buka URL yang ditampilkan Vite (default <http://localhost:5173>). Dev server meneruskan request `/api` ke backend di `http://127.0.0.1:8000`. Untuk build production:

```bash
npm run build
npm run preview
```

`frontend/.env.example` menyediakan `VITE_API_BASE_URL=http://localhost:8000`. Salin/atur `VITE_API_BASE_URL` pada `frontend/.env` sesuai origin backend. Untuk memakai proxy Vite saat development, kosongkan nilainya; untuk alamat backend berbeda, isi misalnya `http://localhost:8000`. **Jangan simpan `API_KEY` admin atau API key tenant di `VITE_API_KEY`**: variabel `VITE_*` bisa disertakan dalam bundle publik. Masukkan key pada menu pengaturan koneksi di browser; frontend menyimpannya pada `localStorage` browser tersebut.

---

## 4. Konfigurasi Keamanan

Salin `.env.example` menjadi `.env`, lalu isi konfigurasi backend. Untuk development lokal, API key boleh kosong; untuk deployment, atur sekurangnya:

```dotenv
ENVIRONMENT=production
DEBUG=false
API_KEY=<kunci-admin-yang-kuat>
SECRET_KEY=<secret-random-yang-kuat>
FERNET_KEY=<kunci-fernet>
CORS_ORIGINS=https://dashboard.example.com
```

Generate nilai:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

- Jika `API_KEY` kosong, autentikasi **nonaktif** (hanya untuk development).
- Saat `API_KEY` kosong, semua request diperlakukan sebagai administrator dan tidak ada isolasi berdasarkan tenant key. Karena itu tenant key tidak memberi isolasi apa pun sampai `API_KEY` admin dikonfigurasi non-kosong di backend.
- `API_KEY` adalah kunci **administrator global**. Simpan hanya di server/admin; jangan masukkan ke frontend, kirim ke tenant, atau commit ke Git. Buat key acak dengan perintah di atas.
- `SECRET_KEY` digunakan untuk menurunkan kunci Fernet saat `FERNET_KEY` kosong. Di production atur kedua nilai secara kuat dan simpan di secret manager/environment server.
- `FERNET_KEY` mengenkripsi password kamera. Jika kunci enkripsi berubah setelah kamera disimpan, password lama tidak dapat didekripsi; pulihkan kunci lama atau konfigurasi ulang password kamera.
- Endpoint media menerima `?api_key=` untuk elemen browser seperti `<img>` yang tidak dapat mengatur header. URL query dapat tercatat di riwayat/log/proxy; gunakan HTTPS, jangan membagikan URL berisi key, dan utamakan header pada request yang mendukungnya.
- Batasi `CORS_ORIGINS` ke origin frontend yang dipercaya, jangan gunakan `*` di production. Untuk akses jaringan publik, gunakan reverse proxy HTTPS dan batasi akses jaringan server/kamera.

### Akses multi-tenant

#### Peran dan pembuatan key

- **Admin** memakai nilai `API_KEY` dari `.env` backend. Tidak ada login username/password admin pada aplikasi ini; API key adalah kredensial admin.
- **Tenant** memakai API key terpisah yang diterbitkan admin untuk satu organisasi. Tenant hanya dapat melihat/memperbarui detail organisasinya sendiri; tenant tidak dapat membuat/menghapus organisasi atau menerbitkan/mencabut API key.
- Key tenant berupa token acak. Backend hanya menyimpan hash dan petunjuk empat karakter terakhir. Nilai plaintext ditampilkan satu kali saat dibuat/dirotasi; simpan dengan aman. Jika hilang, rotasi key dan bagikan key baru.

Cara admin menerbitkan key:

1. Pastikan `API_KEY` sudah diatur di `.env`, jalankan backend, lalu buka Swagger di <http://127.0.0.1:8000/docs>.
2. Klik **Authorize**, masukkan nilai `API_KEY` admin, lalu authorize.
3. Jalankan `POST /api/organizations` dengan body misalnya:

   ```json
   {
     "name": "Sekolah Contoh",
     "category": "EDUCATION"
   }
   ```

   Catat `id` organisasi dari response.
4. Jalankan `POST /api/organizations/{org_id}/api-key`, dengan `org_id` dari langkah sebelumnya.
5. Salin `api_key` dari response dan berikan hanya kepada pihak tenant yang berwenang. Tenant memasukkannya di **Pengaturan Koneksi API** pada dashboard frontend.

Contoh curl dengan key admin:

```bash
curl -X POST http://127.0.0.1:8000/api/organizations/1/api-key \
  -H "X-API-Key: API_KEY_ADMIN"
```

Untuk key hilang/terduga bocor, gunakan `POST /api/organizations/{org_id}/api-key` lagi untuk **rotasi** (key lama langsung tidak berlaku), atau `DELETE /api/organizations/{org_id}/api-key` untuk mencabut key.

#### Batas isolasi

Backend menentukan tenant dari key tervalidasi, bukan dari organisasi yang dipilih atau dikirim klien. Key tenant hanya dapat membaca/mengubah/menghapus kamera, subjek, foto enrollment, log, snapshot, dan statistik milik organisasinya. Akses ke resource tenant lain dibalas `404`; filter `organization_id` yang menunjuk tenant lain ditolak `403`. Saat tenant membuat kamera atau mendaftarkan subjek, backend otomatis mengikat data ke organisasinya. Pencocokan wajah kamera juga dibatasi ke embedding organisasi kamera tersebut.

Admin dengan `API_KEY` tetap memiliki akses lintas organisasi. Data lama yang belum memiliki `organization_id` tetap bisa dikelola admin; data tersebut tidak otomatis dibagikan ke tenant. `/api/health` tidak memerlukan key untuk probe, tetapi metrik global hanya disertakan untuk key admin yang valid; probe publik tidak menampilkan hitungan data tenant.

> **Penting:** API key tenant di frontend adalah kredensial bearer. Pengguna yang mendapat key dapat mengakses semua fungsi tenant yang diizinkan key tersebut; frontend adalah UI, bukan pengganti pemeriksaan otorisasi backend. Hindari XSS, selalu gunakan HTTPS, dan jangan gunakan satu tenant key bersama untuk organisasi berbeda.

---

## 5. Development Mode: Webcam Laptop + IP Camera HP

### 5.1 Webcam laptop

Cara tercepat:

```bash
python scripts/dev_add_cameras.py
```

Script akan mengetes webcam dan mendaftarkannya. Atau lewat API:

Saat autentikasi diaktifkan, script memerlukan key. Berikan lewat argumen `--api-key` atau environment variable `API_KEY`; tanpa key hanya berfungsi jika autentikasi backend dinonaktifkan untuk development. Admin key dapat memilih organisasi saat membuat kamera; tenant key otomatis mengikat kamera ke organisasinya.

```bash
curl -X POST http://127.0.0.1:8000/api/cameras \
  -H "Content-Type: application/json" \
  -H "X-API-Key: API_KEY_ADMIN_ATAU_TENANT" \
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
python scripts/dev_add_cameras.py --phone-ip 192.168.1.70 --api-key API_KEY_ADMIN_ATAU_TENANT
```

Atau lewat API:

```bash
curl -X POST http://127.0.0.1:8000/api/cameras \
  -H "Content-Type: application/json" \
  -H "X-API-Key: API_KEY_ADMIN_ATAU_TENANT" \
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
python scripts/dev_add_cameras.py --phone-ip 192.168.1.70 --phone-brand DROIDCAM --api-key API_KEY_ADMIN_ATAU_TENANT
```

DroidCam memakai port `4747` → `http://192.168.1.70:4747/video`.

### 5.4 iPhone / aplikasi lain

Gunakan brand `CUSTOM` dan URL MJPEG/RTSP dari aplikasi:

```bash
python scripts/dev_add_cameras.py --phone-url http://192.168.1.70:8080/video --api-key API_KEY_ADMIN_ATAU_TENANT
```

Atau:

```bash
curl -X POST http://127.0.0.1:8000/api/cameras \
  -H "Content-Type: application/json" \
  -H "X-API-Key: API_KEY_ADMIN_ATAU_TENANT" \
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
  -H "X-API-Key: API_KEY_ADMIN_ATAU_TENANT" \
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
  -H "X-API-Key: API_KEY_ADMIN_ATAU_TENANT" \
  -d '{
    "brand": "IP_WEBCAM",
    "ip_address": "192.168.1.70",
    "timeout_seconds": 8
  }'
```

Response berisi `success`, `message`, `latency_ms`, dan `preview_base64` (JPEG) jika berhasil. Endpoint ini hanya menguji koneksi; preview tidak disimpan.

---

## 6. API Ringkas

Semua endpoint aplikasi memakai prefix `/api` secara default (dapat diubah dengan `API_PREFIX`). Semua endpoint organisasi, user, kamera, dan log memerlukan `X-API-Key: <key>` atau `Authorization: Bearer <key>` saat autentikasi aktif. Gunakan `API_KEY` admin untuk administrasi lintas tenant atau key tenant untuk lingkup organisasi tertentu. Endpoint media yang dipakai langsung oleh browser juga menerima `?api_key=<key>`. `/api/health`, alias `/health`, root `/`, `/docs`, dan `/openapi.json` bersifat publik; metrik global health hanya ditampilkan kepada admin yang terautentikasi.

| Method | Path | Fungsi |
|---|---|---|
| POST | `/organizations` | Buat organisasi (admin saja) |
| GET | `/organizations` | List organisasi; key tenant hanya melihat organisasinya sendiri |
| GET | `/organizations/{id}` | Detail organisasi dan hitungan subjek/kamera |
| PATCH | `/organizations/{id}` | Ubah nama, kategori, atau URL webhook |
| POST | `/organizations/{id}/api-key` | Terbitkan atau rotasi key tenant (admin saja) |
| DELETE | `/organizations/{id}/api-key` | Cabut key tenant (admin saja) |
| DELETE | `/organizations/{id}` | Hapus organisasi dan semua data anaknya (admin saja) |
| POST | `/users/register` | Daftarkan user + 1–6 foto (`multipart/form-data`) |
| GET | `/users` | List user (search, `organization_id`, `status_tag`, pagination) |
| GET | `/users/{id}` | Detail user + pose |
| PATCH | `/users/{id}` | Ubah profil user tanpa mengganti organisasi atau foto enrollment |
| GET | `/users/{id}/embeddings/{eid}/image` | Foto enrollment |
| DELETE | `/users/{id}` | Hapus user, embedding, foto |
| GET | `/cameras/brands` | Daftar brand + field yang dibutuhkan |
| POST | `/cameras/test-connection` | Tes stream + preview JPEG base64 |
| POST | `/cameras` | Tambah kamera + langsung jalankan worker |
| GET | `/cameras` | List kamera + status (`online`/`reconnecting`/`stopped`) |
| GET | `/cameras/{id}` | Detail kamera |
| PATCH | `/cameras/{id}` | Ubah lokasi, konfigurasi stream, alert, atau status aktif kamera |
| PATCH | `/cameras/{id}/toggle` | Aktif/nonaktifkan AI (body opsional `{ "is_active": true }`) |
| POST | `/cameras/{id}/restart` | Restart worker kamera |
| DELETE | `/cameras/{id}` | Hapus kamera + log deteksinya |
| GET | `/cameras/{id}/stream` | MJPEG live preview + bounding box |
| GET | `/cameras/{id}/snapshot` | Snapshot JPEG terbaru |
| GET | `/logs` | Riwayat deteksi (filter kamera, user, organisasi, tipe event, known, waktu, pagination) |
| GET | `/logs/stats` | Statistik `period_hours` (1–720, default 24) dan filter organisasi |
| GET | `/logs/{id}/snapshot` | Snapshot wajah saat deteksi |
| GET | `/health` | Status DB/model dan metrik sesuai tingkat akses |

### Contoh enrollment

Kirim header API key. Jika menggunakan key tenant, `organization_id` otomatis berasal dari key; tenant tidak dapat mendaftarkan subjek ke organisasi lain.

```bash
curl -X POST http://127.0.0.1:8000/api/users/register \
  -H "X-API-Key: API_KEY_ADMIN_ATAU_TENANT" \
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

api_key = "API_KEY_ADMIN_ATAU_TENANT"
with httpx.Client(base_url="http://127.0.0.1:8000", timeout=120) as client:
    with open("foto_fadli_depan.jpg", "rb") as f1, \
         open("foto_fadli_kiri.jpg", "rb") as f2, \
         open("foto_fadli_kanan.jpg", "rb") as f3:
        response = client.post(
            "/api/users/register",
            headers={"X-API-Key": api_key},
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
Field form opsional meliputi `organization_id` (admin), `status_tag` (`REGISTERED`, `ACTIVE`, `VIP`, `BLACKLIST`, `VISITOR`), `additional_info`, dan `metadata_json` (JSON valid sesuai kategori/use case).

### Live preview di browser

```html
<img
  src="http://127.0.0.1:8000/api/cameras/1/stream?api_key=API_KEY_TENANT"
  alt="Live CCTV"
  style="max-width: 100%"
/>
```

Endpoint ini memeriksa kepemilikan kamera sebelum membuka stream. Query key dapat terekspos melalui history/log browser; gunakan HTTPS dan hindari menyalin atau membagikan URL tersebut. Jika autentikasi dinonaktifkan untuk development lokal, query `api_key` tidak diperlukan.

### Integrasi frontend (fetch)

```javascript
const BASE = "http://127.0.0.1:8000";
const headers = { "X-API-Key": "API_KEY_ADMIN_ATAU_TENANT" };

const cameras = await fetch(`${BASE}/api/cameras`, { headers }).then((r) => r.json());
const logs = await fetch(`${BASE}/api/logs?limit=20`, { headers }).then((r) => r.json());
```

- Response timestamp memakai UTC dan suffix `Z`.
- URL media yang dikembalikan bersifat **relatif** terhadap base URL API.
- `stream_url`/`snapshot_url` sudah disertakan pada response kamera.

### Kategori, status, dan webhook

Kategori organisasi yang tersedia: `EDUCATION`, `BUSINESS`, `SECURITY`, dan `GENERAL`. Pembuatan kamera pada organisasi kategori `SECURITY` secara default mengaktifkan `alert_on_unknown`; field eksplisit pada request kamera dapat menimpa default tersebut.

Status subjek mendukung `REGISTERED`, `ACTIVE`, `VIP`, `BLACKLIST`, dan `VISITOR`. Tipe event yang dicatat adalah:

- `VERIFIED`: event normal/non-alert; umumnya wajah cocok dengan subjek terdaftar yang bukan blacklist.
- `UNKNOWN_ALERT`: wajah tidak dikenal dan kamera dikonfigurasi untuk alert wajah unknown.
- `BLACKLIST_ALERT`: subjek cocok dan `status_tag`-nya `BLACKLIST`.

Jika `LOG_UNKNOWN_FACES=true` tetapi `alert_on_unknown=false`, unknown tetap dicatat sebagai event `VERIFIED` (bukan alert). Jika organisasi memiliki `webhook_url` HTTP(S), event yang dicatat dikirim melalui queue background ke URL tersebut. Payload mencakup `event_type`, `organization_id`, `camera_id`, `location_name`, nama/ID subjek bila ada, status/metadata, confidence, dan timestamp UTC. Pengiriman webhook best-effort; kegagalan dicatat di log server dan tidak menghentikan worker kamera. URL webhook ditolak jika memakai skema non-HTTP(S) atau berisi kredensial.

### Frontend SentraVision

Dashboard menampilkan stream kamera, pilihan organisasi/kamera, status AI/FPS, ringkasan deteksi 24 jam, riwayat deteksi, detail subjek/metadata, dan menyediakan modal untuk mengelola organisasi, subjek, kamera, serta koneksi API. Untuk tenant, masukkan **tenant API key**, bukan key admin, dari menu pengaturan koneksi.

- Pada admin key, pemilih organisasi dapat menampilkan lintas tenant. Pada tenant key, backend hanya mengembalikan organisasi milik key tersebut.
- Tenant key disimpan di `localStorage` browser yang menggunakannya. Menghapus konfigurasi key dari browser dilakukan melalui pengaturan koneksi; mencabut/merotasi key dilakukan oleh admin melalui API.
- Pembuatan dan rotasi API key tenant dilakukan melalui Swagger/API admin; jangan mengasumsikan memasukkan `organization_id` pada frontend memberi hak akses ke tenant itu.
- Untuk host backend berbeda, set `VITE_API_BASE_URL` di `frontend/.env` ke origin backend (tanpa prefix `/api`); backend perlu mengizinkan origin frontend melalui `CORS_ORIGINS`.

---

## 7. Cara Kerja AI Worker

1. Saat startup, semua kamera `is_active=true` dijalankan pada thread masing-masing.
2. Thread membaca frame terus-menerus. Setiap `FRAME_SKIP` (default 5) frame, frame dikirim ke executor inference.
3. Executor menjalankan YuNet → crop wajah → FaceNet512 → cosine similarity terhadap cache vektor.
4. Jika skor ≥ `SIMILARITY_THRESHOLD` (default 0.60), wajah dianggap dikenal.
5. Hasil actionable dicatat ke `detection_logs` maksimal sekali dalam cooldown `DETECTION_COOLDOWN_SECONDS` untuk orang/kamera yang sama (unknown di-cooldown per kamera). Unknown dicatat jika `LOG_UNKNOWN_FACES=true` atau kamera memiliki `alert_on_unknown=true`.
6. Overlay digambar pada frame; JPEG hanya di-encode saat ada penonton MJPEG/snapshot (hemat CPU).
7. Jika `cap.read()` gagal, worker menutup koneksi, menunggu 3 detik, lalu reconnect otomatis.
8. Enrollment user baru langsung memuat ulang cache tanpa restart.

Catatan performa:

- Model FaceNet di-share dan inference diserialisasi oleh lock. Ini aman untuk TensorFlow, tetapi banyak kamera akan berbagi kapasitas inference yang sama.
- Untuk 1–4 kamera CPU modern biasanya cukup dengan `INFERENCE_WORKERS=1`, `FRAME_SKIP=5`, dan substream 640×480.
- Untuk lebih banyak kamera: naikkan `FRAME_SKIP`, turunkan `INFERENCE_MAX_WIDTH`, atau gunakan GPU.
- Encoding MJPEG hanya aktif ketika ada viewer. `STREAM_JPEG_FPS` mengatur FPS preview.

---

## 8. Environment Variables

| Variable | Default | Keterangan |
|---|---|---|
| `APP_NAME` / `APP_VERSION` | Nama API / `1.0.0` | Nama dan versi yang ditampilkan API |
| `ENVIRONMENT` / `DEBUG` | `development` / `true` | Mode deployment dan logging |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Bind address dan port Uvicorn |
| `API_PREFIX` | `/api` | Prefix router API |
| `DOCS_URL` / `OPENAPI_URL` | `/docs` / `/openapi.json` | URL docs dan OpenAPI; dapat dinonaktifkan |
| `API_KEY` | kosong | Kunci admin global; kosong menonaktifkan auth, hanya untuk development |
| `API_KEY_HEADER` | `X-API-Key` | Nama header autentikasi |
| `SECRET_KEY` | `change-me-before-production` | Sumber derivasi key enkripsi jika Fernet key kosong |
| `FERNET_KEY` | kosong | Key Fernet eksplisit untuk enkripsi password kamera |
| `CORS_ORIGINS` | `*` | Daftar origin dipisahkan koma |
| `CORS_ALLOW_CREDENTIALS` | `false` | Izin credential CORS |
| `TRUSTED_HOSTS` | `*` | Daftar host yang diterima; pisahkan koma |
| `MAX_UPLOAD_MB` / `MAX_REQUEST_MB` | `15` / `65` | Batas ukuran per file dan total request |
| `RATE_LIMIT_ENABLED` | `true` | Aktifkan rate limit in-process |
| `DATABASE_URL` | kosong (diisi dari `POSTGRES_*`) | SQLAlchemy URL PostgreSQL, mis. `postgresql+psycopg://face_app:secret@localhost:5432/face_recognition` |
| `POSTGRES_HOST` / `POSTGRES_PORT` | `localhost` / `5432` | Host dan port server PostgreSQL |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` | `face_app` / kosong | Kredensial role aplikasi |
| `POSTGRES_DB` | `face_recognition` | Nama database aplikasi |
| `DATABASE_ECHO` | `false` | Tampilkan SQL untuk debugging |
| `DATA_DIR` / `UPLOADS_DIR` / `MODELS_DIR` | `data` / `uploads` / `models_weights` | Override lokasi data, upload, dan model |
| `SIMILARITY_THRESHOLD` | `0.60` | Ambang kemiripan; atur berdasarkan pengujian data |
| `MODEL_NAME` | `Facenet512` | Model embedding DeepFace |
| `YUNET_SCORE_THRESHOLD` | `0.60` | Ambang confidence deteksi YuNet |
| `YUNET_NMS_THRESHOLD` / `YUNET_TOP_K` | `0.30` / `500` | Konfigurasi non-maximum suppression dan kandidat YuNet |
| `INFERENCE_MAX_WIDTH` | `640` | Batas lebar frame untuk inference |
| `FACE_CROP_MARGIN` / `MAX_FACES_PER_FRAME` | `0.25` / `10` | Margin crop dan jumlah maksimum wajah per frame |
| `WARMUP_ON_STARTUP` | `true` | Muat model saat startup melalui thread background |
| `FRAME_SKIP` | `5` | Proses inference tiap N frame |
| `DETECTION_COOLDOWN_SECONDS` | `30` | Cooldown event per orang/kamera |
| `RECONNECT_DELAY_SECONDS` | `3` | Jeda sebelum worker reconnect |
| `INFERENCE_WORKERS` | `1` | Jumlah worker inference |
| `STREAM_JPEG_FPS` / `STREAM_JPEG_QUALITY` | `12` / `80` | Batas FPS dan kualitas encode MJPEG |
| `LOG_UNKNOWN_FACES` | `true` | Catat deteksi unknown kecuali kebijakan kamera memicu alert |
| `SAVE_SNAPSHOTS` / `SAVE_UNKNOWN_SNAPSHOTS` | `true` / `false` | Simpan snapshot event / snapshot wajah unknown |
| `SNAPSHOT_JPEG_QUALITY` | `90` | Kualitas JPEG snapshot |
| `CAMERA_OPEN_TIMEOUT_MS` | `5000` | Timeout saat membuka kamera/probe tertentu |

Nilai path relatif diselesaikan terhadap project base; daftar ini sesuai konfigurasi di `app/config.py` dan `.env.example`.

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
- cache embedding + cosine similarity, termasuk isolasi pencocokan wajah berdasarkan organisasi,
- migrasi database, validasi, event dispatcher, dan security kamera,
- API auth, organisasi dan key tenant, serta uji akses silang data kamera/log/statistik/media.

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
| 401 Unauthorized | Pastikan backend memiliki `API_KEY`; kirim key admin atau tenant yang masih aktif pada `X-API-Key`. Key tenant yang dirotasi/dicabut tidak berlaku lagi |
| 403 Forbidden / 404 pada resource | Tenant key hanya berhak atas organisasi sendiri; gunakan key organisasi yang benar atau minta admin memeriksa akses |
| Dashboard frontend tidak terhubung / CORS error | Pastikan backend berjalan; set `VITE_API_BASE_URL` sesuai origin API dan tambahkan origin frontend ke `CORS_ORIGINS` |
| PostgreSQL `connection refused` | Pastikan service PostgreSQL (Laragon) berjalan dan `POSTGRES_HOST`/`POSTGRES_PORT` benar |
| PostgreSQL `password authentication failed` | Periksa `POSTGRES_USER`/`POSTGRES_PASSWORD`; role harus punya hak `LOGIN` dan `CREATE` pada database |
| Wajah dikenal sering Unknown | Tambah foto pose lain; turunkan threshold sedikit (mis. 0.55); pastikan pencahayaan cukup |

---

## 11. Migrasi dari SQLite ke PostgreSQL

Database aplikasi kini PostgreSQL. Jika Anda masih memiliki data pada database SQLite lama (`data/face_recognition.db`), salin isinya dengan script bawaan:

```bash
python scripts/migrate_sqlite_to_postgres.py --truncate
```

Script akan membuat skema di PostgreSQL, menyalin seluruh tabel sesuai urutan foreign key, lalu menyelaraskan kembali sequence `id`. Gunakan `--truncate` agar aman dijalankan ulang (mengosongkan tabel tujuan lebih dulu). Setelah data terverifikasi, file SQLite lama boleh dihapus.

Untuk produksi jangka panjang, gunakan Alembic untuk migrasi versi skema.

---

## 12. Catatan Produksi

- Jalankan di belakang HTTPS reverse proxy; jangan expose Uvicorn langsung ke internet.
- Set `ENVIRONMENT=production`, `DEBUG=false`, `API_KEY`, `SECRET_KEY`, `FERNET_KEY`, dan `CORS_ORIGINS`.
- Backup `uploads/` dan database PostgreSQL (`pg_dump`) secara berkala. Keduanya berisi data biometrik sensitif.
- Batasi akses jaringan ke kamera dan server (VLAN/firewall).
- Pantau `/api/health`; status `degraded` menandakan DB atau model bermasalah.
- Log server tidak pernah menulis password kamera, tetapi tetap lindungi file log.

---

## 13. Privasi & Etika

Sistem ini memproses data biometrik. Gunakan hanya untuk subjek yang memberikan persetujuan, sediakan mekanisme penghapusan data (endpoint `DELETE /api/users/{id}`), dan patuhi regulasi perlindungan data yang berlaku di lingkungan Anda. Untuk riset akademik, dokumentasikan tujuan, masa retensi, dan prosedur anonimisasi.
