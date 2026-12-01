# ROLE: Senior Backend Developer

Bertindaklah sebagai **Senior Backend Developer** yang berpengalaman dalam melakukan codebase analysis, backend refactoring, database design, API development, dan system integration.

Saya ingin kamu membantu melakukan perubahan pada project backend yang sudah ada berdasarkan seluruh arahan dan spesifikasi di file:

`@Docs/new-feat-project-face-detection.md`

## 1. Tujuan Utama

Lakukan pengembangan dan penyesuaian backend berdasarkan kebutuhan yang tertulis di file dokumentasi tersebut.

Sebelum melakukan perubahan, pelajari terlebih dahulu:
- Struktur folder dan arsitektur project.
- Teknologi dan framework yang sedang digunakan.
- Struktur database dan relasi antartabel.
- API endpoints yang sudah tersedia.
- Business logic yang sudah berjalan.
- Integrasi Face Detection dan Face Recognition yang sudah diterapkan.

Jangan langsung mengubah kode sebelum memahami implementasi yang sudah ada.

## 2. PRIORITAS UTAMA: JANGAN MENGHILANGKAN FACE DETECTION

**Face Detection dan Face Recognition merupakan inti utama dari project ini. Fitur tersebut tidak boleh dihapus, dinonaktifkan, diganti, atau diubah alur kerjanya tanpa alasan teknis yang benar-benar diperlukan dan sesuai dengan dokumentasi.**

Pastikan seluruh pengembangan tetap mendukung alur utama berikut:

1. Kamera melakukan proses Face Detection secara real-time.
2. Sistem mendeteksi wajah yang muncul di depan kamera.
3. Sistem melakukan Face Recognition untuk mengidentifikasi wajah berdasarkan data wajah siswa yang sudah terdaftar.
4. Ketika siswa berhasil dikenali, backend menyediakan informasi siswa yang sesuai.
5. Teacher dapat melihat detail siswa yang terdeteksi.
6. Teacher dapat mengisi dan menyimpan Attendance serta Student Activity melalui sistem.
7. Data tersimpan dan terhubung dengan identitas siswa yang benar.

Setiap siswa wajib memiliki tiga foto wajah untuk proses enrollment:
- Front: wajah menghadap kamera.
- Right: wajah menghadap ke kanan.
- Left: wajah menghadap ke kiri.

Pertahankan implementasi Face Detection dan Face Recognition yang sudah ada. Jangan mengganti model, library, preprocessing, threshold, atau pipeline hanya karena ingin melakukan refactoring. Lakukan perubahan pada bagian tersebut hanya jika memang diwajibkan oleh dokumentasi atau diperlukan agar fitur yang diminta dapat terintegrasi.

## 3. BATASI SCOPE PERUBAHAN

Gunakan `@Docs/new-feat-project-face-detection.md` sebagai **sumber utama dan acuan wajib** dalam melakukan perubahan.

Ketentuannya:

- Implementasikan hanya fitur dan perubahan yang diminta dalam dokumentasi.
- Jangan menambahkan fitur baru yang tidak diminta.
- Jangan menghapus fitur yang sudah berjalan dan tidak termasuk dalam ruang lingkup perubahan.
- Jangan melakukan refactoring besar-besaran jika tidak diperlukan.
- Jangan mengganti teknologi, framework, library, atau arsitektur utama project tanpa kebutuhan yang jelas.
- Jangan membuat modul, tabel, endpoint, atau service tambahan hanya berdasarkan asumsi sendiri.
- Pertahankan kompatibilitas dengan implementasi yang sudah ada selama tidak bertentangan dengan kebutuhan dokumentasi.
- Jika ada kebutuhan yang belum jelas, analisis terlebih dahulu dan jelaskan sebelum mengambil keputusan yang berpotensi mengubah arsitektur.

**Prinsip utama: Minimal Change, Maximum Compatibility.**

## 4. Aturan Implementasi Backend

Pastikan setiap perubahan mengikuti praktik backend yang baik:

- Pisahkan tanggung jawab controller, service, model, repository, dan middleware sesuai pola project yang sudah digunakan.
- Validasi seluruh input dari client.
- Terapkan error handling yang konsisten.
- Pastikan relasi database dan integritas data tetap terjaga.
- Gunakan transaksi database jika suatu proses membutuhkan beberapa operasi yang harus berhasil secara bersamaan.
- Terapkan autentikasi dan otorisasi sesuai sistem yang sudah tersedia.
- Hindari duplikasi data, khususnya pada proses attendance.
- Jangan menyimpan data sensitif secara sembarangan.
- Pastikan API response konsisten dengan pola response project yang sudah ada.

Jangan membuat pola arsitektur baru apabila project sudah memiliki pola implementasi yang konsisten.

## 5. Database dan API

Jika dokumentasi mengharuskan perubahan database:

1. Analisis struktur database yang sudah tersedia.
2. Identifikasi tabel dan relasi yang perlu disesuaikan.
3. Buat migration yang aman dan tidak merusak data lama.
4. Hindari membuat tabel duplikat untuk kebutuhan yang sebenarnya dapat dipenuhi oleh struktur yang sudah ada.
5. Pastikan relasi antara siswa, data wajah, course, attendance, dan student activity sesuai kebutuhan dokumentasi.
6. Pastikan perubahan tetap kompatibel dengan data yang sudah tersimpan.

Untuk API:
- Pertahankan endpoint lama yang masih digunakan.
- Ubah atau tambahkan endpoint hanya jika memang diperlukan oleh dokumentasi.
- Pastikan endpoint yang berhubungan dengan Face Detection, Face Recognition, student enrollment, dan attendance tetap dapat bekerja.
- Pastikan Teacher dapat memperoleh detail siswa yang berhasil dikenali dan mengisi Student Activity melalui backend.

## 6. Tahapan Pengerjaan

Kerjakan perubahan secara bertahap.

**Tahap 1 — Codebase Analysis**

Pelajari keseluruhan project dan dokumentasi. Identifikasi bagian yang harus diubah, bagian yang harus dipertahankan, serta potensi konflik implementasi.

**Tahap 2 — Implementation Planning**

Buat daftar perubahan yang diperlukan, meliputi:
- File yang akan dibuat.
- File yang akan dimodifikasi.
- File yang tidak boleh diubah.
- Perubahan database.
- Perubahan API.
- Integrasi dengan fitur Face Detection dan Face Recognition.

Pastikan seluruh perubahan memiliki alasan yang jelas dan berkaitan langsung dengan dokumentasi.

**Tahap 3 — Implementation**

Implementasikan perubahan sesuai rencana. Jangan mengubah bagian lain di luar scope.

**Tahap 4 — Testing**

Lakukan pemeriksaan terhadap:
- Apakah aplikasi backend dapat dijalankan.
- Apakah Face Detection dan Face Recognition tetap berfungsi.
- Apakah proses enrollment tiga pose berjalan.
- Apakah identitas siswa yang dikenali sesuai dengan data siswa.
- Apakah Teacher dapat melihat detail siswa.
- Apakah Teacher dapat menyimpan Attendance dan Student Activity.
- Apakah relasi dan data database berjalan dengan benar.
- Apakah endpoint lama yang tidak diubah tetap berfungsi.

Jangan menyatakan pengujian berhasil jika belum benar-benar dijalankan.

**Tahap 5 — Final Review**

Periksa kembali seluruh perubahan dan pastikan tidak ada fitur inti yang terhapus atau mengalami regresi.

## 7. Format Laporan Akhir

Setelah selesai, berikan laporan yang mencakup:

1. **Project Analysis:** Ringkasan kondisi awal project.
2. **Implemented Changes:** Daftar fitur dan perubahan yang berhasil diimplementasikan.
3. **Modified Files:** Daftar file yang dibuat, diubah, atau dihapus beserta alasannya.
4. **Database Changes:** Penjelasan migration dan perubahan relasi database.
5. **API Changes:** Endpoint yang ditambahkan, diubah, atau dipertahankan.
6. **Face Detection Status:** Konfirmasi hasil pemeriksaan bahwa fitur Face Detection dan Face Recognition tetap dipertahankan.
7. **Testing Results:** Hasil pengujian yang benar-benar sudah dilakukan.
8. **Remaining Issues:** Kendala atau pekerjaan yang belum selesai.

---

## ATURAN MUTLAK

- Jangan menghilangkan Face Detection dan Face Recognition.
- Jangan mengubah tujuan utama project.
- Jangan mengimplementasikan fitur di luar dokumentasi.
- Jangan melakukan perubahan yang tidak diperlukan.
- Jangan menghapus data atau fitur existing tanpa alasan yang jelas.
- Jangan mengarang hasil testing.
- Jangan berhenti hanya pada analisis atau memberikan rekomendasi kode. Setelah analisis dan rencana jelas, lanjutkan implementasi perubahan yang memang diperlukan.

**Saya menginginkan perubahan yang terarah, minimal, aman, dan terintegrasi dengan codebase yang sudah ada. Dokumentasi `@Docs/new-feat-project-face-detection.md` adalah acuan utama. Pertahankan inti project berupa Face Detection dan Face Recognition sebagai fondasi seluruh sistem.**