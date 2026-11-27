import cv2
import numpy as np
import os
import urllib.request
from deepface import DeepFace

# 1. Unduh otomatis model detektor YuNet (tahan sudut menoleh kiri/kanan, ringan di CPU)
model_yunet = "face_detection_yunet_2023mar.onnx"
if not os.path.exists(model_yunet):
    print("Mengunduh model detektor wajah YuNet...")
    url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    urllib.request.urlretrieve(url, model_yunet)

# Inisialisasi detektor YuNet (score_threshold=0.6 agar tetap sensitif saat menoleh)
detector = cv2.FaceDetectorYN.create(
    model=model_yunet,
    config="",
    input_size=(320, 320),
    score_threshold=0.6,
    nms_threshold=0.3,
    top_k=5000
)

# 2. Simulasi Database Tim (Mendukung banyak foto/sudut per orang)
data_mentah_tim = [
    {
        "nama": "Muhamad Fadli",
        "jabatan": "Peneliti Utama",
        "foto_list": ["foto_fadli_depan.jpg", "foto_fadli_kiri.jpg", "foto_fadli_kanan.jpg"]
    }
]

print("Mengekstrak fitur wajah database tim...")
database_tim = []
for anggota in data_mentah_tim:
    embeddings = []
    for path_foto in anggota["foto_list"]:
        if os.path.exists(path_foto):
            emb = DeepFace.represent(path_foto, model_name="Facenet512", enforce_detection=False)[0]["embedding"]
            embeddings.append(emb)
    if embeddings:
        database_tim.append({
            "nama": anggota["nama"],
            "jabatan": anggota["jabatan"],
            "embeddings": embeddings
        })

def hitung_cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# 3. Proses Real-time dari Kamera
cap = cv2.VideoCapture(0)
frame_count = 0
hasil_terakhir = []  # Menyimpan hasil deteksi agar video tetap mulus (tidak lag)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    detector.setInputSize((w, h))

    # Jalankan pengenalan wajah setiap 5 frame sekali agar FPS tinggi
    if frame_count % 5 == 0:
        _, faces = detector.detect(frame)
        hasil_sementara = []

        if faces is not None:
            for face in faces:
                # Ambil koordinat kotak wajah (x, y, lebar, tinggi)
                x, y, box_w, box_h = map(int, face[:4])
                
                # Pastikan koordinat tidak keluar dari batas ukuran frame
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w, x + box_w), min(h, y + box_h)
                wajah_crop = frame[y1:y2, x1:x2]

                identitas_ditemukan = "Tidak Dikenal"
                skor_tertinggi = 0.0

                if wajah_crop.size > 0 and len(database_tim) > 0:
                    target_embedding = DeepFace.represent(
                        wajah_crop, model_name="Facenet512", enforce_detection=False
                    )[0]["embedding"]

                    for orang in database_tim:
                        # Bandingkan dengan semua variasi sudut foto (depan, kiri, kanan)
                        for db_emb in orang["embeddings"]:
                            skor = hitung_cosine_similarity(target_embedding, db_emb)
                            if skor > 0.60 and skor > skor_tertinggi:
                                skor_tertinggi = skor
                                identitas_ditemukan = f"{orang['nama']} ({orang['jabatan']}) [{skor:.2f}]"

                hasil_sementara.append((x1, y1, x2, y2, identitas_ditemukan))
        
        hasil_terakhir = hasil_sementara

    # Gambar kotak dan teks pada setiap frame
    for (x1, y1, x2, y2, label) in hasil_terakhir:
        warna = (0, 255, 0) if "Tidak Dikenal" not in label else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna, 2)

    frame_count += 1
    cv2.imshow("Riset Face Recognition (YuNet + FaceNet512)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()