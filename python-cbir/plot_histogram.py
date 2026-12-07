import cv2
import matplotlib.pyplot as plt

def ekstrak_fitur(nama_file):
    gambar = cv2.imread(nama_file)
    if gambar is None:
        print("Gagal membaca", nama_file)
        exit()
    gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)
    gambar_resized = cv2.resize(gambar, (256, 256))
    hsv = cv2.cvtColor(gambar_resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    fitur = hist.flatten()
    return gambar_rgb, fitur / fitur.sum()

img1, fitur1 = ekstrak_fitur("gambar1.jpg")
img2, fitur2 = ekstrak_fitur("gambar2.jpg")

fig, axes = plt.subplots(2, 2, figsize=(11, 5), gridspec_kw={'width_ratios': [1, 3]})

axes[0, 0].imshow(img1)
axes[0, 0].set_title("Gambar 1")
axes[0, 0].axis("off")

axes[0, 1].bar(range(512), fitur1, width=1.5, color="crimson")
axes[0, 1].set_title("Histogram HSV Gambar 1 (512 bin)")
axes[0, 1].set_ylabel("proporsi piksel")
axes[0, 1].set_xlim(0, 512)
axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

axes[1, 0].imshow(img2)
axes[1, 0].set_title("Gambar 2")
axes[1, 0].axis("off")

axes[1, 1].bar(range(512), fitur2, width=1.5, color="dodgerblue")
axes[1, 1].set_title("Histogram HSV Gambar 2 (512 bin)")
axes[1, 1].set_xlabel("nomor bin (0 - 511)")
axes[1, 1].set_ylabel("proporsi piksel")
axes[1, 1].set_xlim(0, 512)
axes[1, 1].grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()