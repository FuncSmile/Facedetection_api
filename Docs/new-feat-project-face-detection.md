# CRITICAL REQUIREMENT – FACE DETECTION & FACE RECOGNITION

## 1. Core Project Identity

PENTING: Face Detection dan Face Recognition merupakan fitur inti dan fondasi utama sistem Coding Bee.

Jangan menghapus, menonaktifkan, mengganti, atau mengurangi fungsionalitas Face Detection dan Face Recognition ketika melakukan refactoring.

Sistem ini bukan sekadar aplikasi manajemen absensi manual.

Sistem harus menggunakan teknologi pengenalan wajah untuk mengidentifikasi siswa secara otomatis dan membantu teacher mengakses profil serta mengisi laporan aktivitas pembelajaran.

Seluruh fitur Student Management, Curriculum Management, dan Attendance Management harus terintegrasi dengan sistem Face Recognition.

## 2. Student Face Enrollment

Setiap siswa WAJIB memiliki tiga foto wajah untuk proses Face Enrollment.

Ketiga foto tersebut:

1. Front Face: Wajah menghadap lurus ke kamera.
2. Right Face: Wajah menghadap ke kanan.
3. Left Face: Wajah menghadap ke kiri.

Ketentuan:
- Ketiga foto wajib tersedia untuk setiap siswa.
- Student Enrollment tidak dianggap Completed jika salah satu foto belum tersedia.
- Sediakan fitur upload atau pengambilan foto melalui kamera.
- Berikan preview foto sebelum disimpan.
- Validasi kualitas dan posisi wajah.
- Pastikan foto yang disimpan sesuai dengan sudut pengambilan yang ditentukan.
- Administrator dapat memperbarui atau melakukan registrasi ulang foto wajah siswa.
- Jangan menggunakan satu foto yang sama untuk memenuhi tiga sudut wajah.

### Face Enrollment Data

| Field | Description |
|---|---|
| Student ID | Relasi dengan data siswa |
| Front Face Image | Foto wajah depan |
| Right Face Image | Foto wajah kanan |
| Left Face Image | Foto wajah kiri |
| Enrollment Status | Pending / Completed |
| Face Embedding | Representasi fitur wajah |
| Created At | Waktu pendaftaran |
| Updated At | Waktu pembaruan |

Simpan foto asli dan face embedding secara aman.

Gunakan pendekatan penyimpanan yang sesuai dengan arsitektur project yang sudah ada. Jangan menyimpan gambar berukuran besar secara langsung dalam database relasional jika penyimpanan file terpisah lebih sesuai.

## 3. Face Detection & Face Recognition Workflow

Sistem harus mendukung proses berikut:

1. Kamera menangkap gambar atau video secara real-time.
2. Face Detection mendeteksi wajah pada frame kamera.
3. Sistem melakukan face alignment dan preprocessing jika diperlukan.
4. Face Recognition mengekstraksi fitur wajah.
5. Sistem membandingkan fitur wajah dengan face embedding siswa yang sudah terdaftar.
6. Sistem menentukan identitas siswa berdasarkan threshold recognition yang telah dikonfigurasi dan diuji.
7. Jika wajah cocok, sistem menampilkan profil siswa.
8. Jika wajah tidak dikenali, tampilkan status Unknown Face.
9. Jika confidence atau similarity belum memenuhi threshold, jangan memaksakan identifikasi siswa.

Pastikan sistem dapat menangani lebih dari satu wajah dalam frame jika kamera dan arsitektur yang ada mendukungnya.

Jangan melakukan pengenalan identitas hanya berdasarkan keberadaan wajah.

Face Detection dan Face Recognition merupakan dua proses yang berbeda dan keduanya harus tetap berfungsi.

## 4. Teacher Dashboard – Automatic Student Identification

Ketika siswa berhasil dikenali, sistem harus langsung menampilkan informasi siswa pada dashboard teacher.

Informasi yang ditampilkan:

- Student Name
- Student ID
- Student Photo
- School
- Attendance Status
- Recognition Status
- Recognition Time

Teacher dapat membuka detail siswa dan langsung mengisi Student Activity Form.

Jangan mengharuskan teacher mencari siswa secara manual jika siswa sudah berhasil dikenali oleh sistem.

Jika beberapa siswa dikenali, tampilkan masing-masing siswa sebagai entri terpisah agar teacher dapat membuka detail dan mengisi aktivitas setiap siswa.

## 5. Student Activity Form

Setelah siswa berhasil dikenali, tampilkan form pencatatan aktivitas pembelajaran.

Form harus terintegrasi dengan Attendance Management dan Assessment System.

Field yang dibutuhkan:

- Student Information
- Course
- Topic
- Date & Time
- Length of Study
- Attendance Status
- Student Activity
- Material URL
- Project URL
- Learning Focus
- Common Assessment
- Dynamic Assessment
- Optional Assessment
- Teacher Name
- Teacher Note

Learning Focus dan indikator penilaian harus mengikuti konfigurasi kurikulum yang telah dijelaskan pada bagian Curriculum Management.

Teacher tetap dapat menyesuaikan Learning Focus sesuai aktivitas pembelajaran yang dilakukan.

## 6. Attendance Integration

Face Recognition digunakan untuk membantu identifikasi dan pencatatan kehadiran siswa.

Ketentuannya:

1. Siswa yang dikenali dapat ditandai sebagai kandidat kehadiran.
2. Teacher dapat mengonfirmasi kehadiran.
3. Setelah dikonfirmasi, data kehadiran dapat disimpan.
4. Teacher dapat langsung mengisi Student Activity dan Assessment.
5. Satu siswa tidak boleh menghasilkan catatan absensi duplikat untuk sesi yang sama.
6. Simpan waktu pengenalan dan waktu konfirmasi kehadiran secara terpisah.
7. Siswa yang tidak dikenali tidak boleh otomatis dikaitkan dengan siswa tertentu.
8. Jangan otomatis menandai siswa sebagai Absent hanya karena tidak terdeteksi kamera.
9. Sediakan alternatif pencarian siswa secara manual jika Face Recognition mengalami kegagalan.

Face Recognition tidak boleh otomatis memberikan nilai pembelajaran. Penilaian tetap dilakukan oleh teacher.

## 7. Face Recognition Security & Reliability

Perhatikan beberapa hal berikut:

- Gunakan threshold recognition yang dapat dikonfigurasi dan diuji.
- Hindari false positive, yaitu salah mengenali siswa.
- Sediakan mekanisme penanganan Unknown Face.
- Pastikan satu siswa tidak salah diidentifikasi sebagai siswa lain.
- Batasi akses foto wajah dan face embedding.
- Terapkan autentikasi dan otorisasi untuk pengelolaan data wajah.
- Pastikan proses enrollment dan pengolahan data biometrik memiliki persetujuan yang sesuai, terutama karena siswa dapat berusia di bawah 18 tahun.
- Jangan menampilkan data biometrik kepada pengguna yang tidak berwenang.

## 8. Integration Requirements

Face Detection, Face Recognition, Student Management, dan Attendance Management harus menjadi satu alur sistem.

Jangan membangun Face Recognition sebagai aplikasi terpisah yang tidak terhubung dengan data siswa dan absensi.

Pertahankan implementasi Face Detection dan Face Recognition yang sudah tersedia pada project.

Jika project menggunakan model atau library tertentu, analisis terlebih dahulu implementasinya sebelum mengganti teknologi.

Jangan mengganti model, threshold, preprocessing, atau arsitektur recognition tanpa alasan teknis yang jelas.

Pastikan refactoring tidak merusak:
- Face Detection.
- Face Recognition.
- Face Enrollment.
- Student Identification.
- Real-Time Camera Processing.

## 9. Updated Expected Workflow

Alur utama sistem:

1. Administrator mendaftarkan siswa.
2. Administrator melengkapi data personal siswa.
3. Administrator melakukan Face Enrollment menggunakan tiga foto: Front, Right, dan Left.
4. Sistem memvalidasi kelengkapan dan kualitas foto.
5. Sistem menghasilkan face embedding.
6. Status Face Enrollment berubah menjadi Completed.
7. Teacher membuka halaman Face Recognition.
8. Kamera mendeteksi wajah siswa.
9. Sistem mengenali identitas siswa.
10. Profil siswa langsung muncul di dashboard teacher.
11. Teacher mengonfirmasi kehadiran.
12. Teacher memilih course dan topic pembelajaran.
13. Sistem mengambil Default Learning Focus.
14. Teacher dapat menyesuaikan Learning Focus.
15. Sistem menampilkan indikator penilaian yang sesuai.
16. Teacher mengisi Student Activity dan Assessment.
17. Teacher menyimpan laporan pembelajaran.
18. Sistem menyimpan Attendance dan Assessment ke histori siswa.

## 10. Absolute Priority

Jangan menghilangkan Face Detection dan Face Recognition.

Face Recognition merupakan pintu masuk utama proses absensi Coding Bee.

Student Management, Curriculum Management, Learning Focus Management, dan Assessment Management harus mendukung alur utama tersebut.

Pertahankan seluruh data kurikulum yang sudah diberikan pada prompt sebelumnya, termasuk seluruh Part dan Course Mapping.

Jangan memperluas scope menjadi LMS atau sistem manajemen sekolah yang kompleks.

Prioritaskan integrasi Face Recognition dengan Teacher Dashboard dan Student Activity Form.