
from flask import Flask, request, jsonify
import cv2
import numpy as np

app = Flask(__name__)


def ekstrak_fitur(data_gambar):
    """
    Mengubah data gambar (bytes) menjadi 512 angka
    histogram warna HSV.
    """

    # 1. Ubah bytes menjadi gambar OpenCV
    array = np.frombuffer(data_gambar, dtype=np.uint8)
    gambar = cv2.imdecode(array, cv2.IMREAD_COLOR)

    if gambar is None:
        return None  # File bukan gambar atau gambar rusak

    # 2. Samakan ukuran gambar
    gambar = cv2.resize(gambar, (256, 256))

    # 3. Ubah warna gambar dari BGR ke HSV
    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)

    # 4. Hitung histogram 8 x 8 x 8 = 512 bin
    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    # 5. Ratakan histogram menjadi 512 angka
    fitur = hist.flatten()

    # 6. Normalisasi agar total nilai = 1
    fitur = fitur / fitur.sum()

    # 7. Bulatkan menjadi 6 angka di belakang koma
    return [round(float(nilai), 6) for nilai in fitur]


# Route halaman utama
@app.route("/", methods=["GET"])
def beranda():
    return jsonify({
        "success": True,
        "message": "Server CBIR Python berjalan"
    })


# Route untuk ekstraksi fitur gambar
@app.route("/extract", methods=["POST"])
def extract():

    # Pastikan file gambar dikirim dengan nama "image"
    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "File dengan nama 'image' tidak ditemukan"
        }), 400

    # Ambil file gambar
    file = request.files["image"]

    # Ekstraksi fitur gambar
    fitur = ekstrak_fitur(file.read())

    # Periksa apakah gambar valid
    if fitur is None:
        return jsonify({
            "success": False,
            "message": "File bukan gambar yang valid"
        }), 400

    # Kirim hasil ekstraksi dalam format JSON
    return jsonify({
        "success": True,
        "dimensions": len(fitur),
        "features": fitur
    })


# Menjalankan server Flask
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
