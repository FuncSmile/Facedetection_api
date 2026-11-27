## Pembaruan Arsitektur: Multi-Category & Multi-Tenant

### 1. Skema Database Baru (app/models.py)

#### Tabel 1: organizations (Tenant / Instansi)
* `id`: Integer, Primary Key, Auto-increment
* `name`: String, Not Null (Contoh: "Coding Bee Sunter", "Kafe Kopi", "Gedung A")
* `category`: String, Not Null (Enum: `"EDUCATION"`, `"BUSINESS"`, `"SECURITY"`, `"GENERAL"`)
* `webhook_url`: String, Nullable (URL tujuan pengiriman alert real-time ke sistem luar/WA/Telegram)
* `created_at`: DateTime, Default utcnow

#### Tabel 2: subjects (Pengganti tabel users - fleksibel untuk siswa, pelanggan, maupun staf)
* `id`: Integer, Primary Key, Auto-increment
* `organization_id`: Integer, Foreign Key (`organizations.id`, ondelete="CASCADE")
* `name`: String, Not Null
* `status_tag`: String, Default `"REGISTERED"` (Contoh: `"ACTIVE"`, `"VIP"`, `"BLACKLIST"`, `"VISITOR"`)
* `metadata_json`: JSON / Text, Default `{}` (Menyimpan atribut dinamis sesuai kategori instansi)
* `created_at`: DateTime, Default utcnow

#### Tabel 3: face_embeddings
* `id`: Integer, Primary Key, Auto-increment
* `subject_id`: Integer, Foreign Key (`subjects.id`, ondelete="CASCADE")
* `pose_label`: String (`"front"`, `"left"`, `"right"`)
* `embedding_json`: Text, Not Null
* `image_path`: String, Nullable

#### Tabel 4: cameras
* `id`: Integer, Primary Key, Auto-increment
* `organization_id`: Integer, Foreign Key (`organizations.id`, ondelete="CASCADE")
* `location_name`: String, Not Null
* `brand`: String (`"IMOU"`, `"TAPO"`, `"HIKVISION"`, `"CUSTOM"`)
* `rtsp_url`: String, Not Null
* `alert_on_unknown`: Boolean, Default False (True untuk kategori SECURITY, False untuk BUSINESS/EDUCATION)
* `is_active`: Boolean, Default True

#### Tabel 5: detection_logs
* `id`: Integer, Primary Key, Auto-increment
* `organization_id`: Integer, Foreign Key (`organizations.id`, ondelete="CASCADE")
* `subject_id`: Integer, Foreign Key (`subjects.id`, ondelete="SET NULL"), Nullable
* `camera_id`: Integer, Foreign Key (`cameras.id`, ondelete="CASCADE")
* `event_type`: String (`"VERIFIED"`, `"UNKNOWN_ALERT"`, `"BLACKLIST_ALERT"`)
* `confidence_score`: Float
* `snapshot_path`: String, Nullable
* `detected_at`: DateTime, Default utcnow

### 2. Mekanisme Event & Webhook (app/services/event_dispatcher.py)
* Setiap kali wajah terdeteksi (dan lolos filter cooldown 30 detik), backend mengevaluasi `category` organisasi dan `status_tag` subjek:
  * **Jika `status_tag == "BLACKLIST"`** atau (**`subject_id is None` dan `camera.alert_on_unknown == True`**): Set `event_type = "ALERT"`.
  * **Jika subjek dikenali normal**: Set `event_type = "VERIFIED"`.
* Jika `organization.webhook_url` terisi, kirim HTTP POST payload JSON secara asynchronous berisi data `event_type`, `subject_name`, `metadata_json`, `location_name`, dan `timestamp` agar dapat diintegrasikan dengan bot WhatsApp, Telegram, atau aplikasi kasir/absensi klien.