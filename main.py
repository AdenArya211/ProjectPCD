import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================
# 1. Baca citra input
# ==========================
image = cv2.imread('input/citra.jpg')

if image is None:
    print("Gambar tidak ditemukan!")
    exit()

# ==========================
# 2. Konversi ke grayscale
# ==========================
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imwrite('output/grayscale.jpg', gray)

# ==========================
# 3. Gaussian Filter (Image Enhancement)
# ==========================
gaussian = cv2.GaussianBlur(gray, (5, 5), 0)
cv2.imwrite('output/gaussian.jpg', gaussian)

# ==========================
# 4. Sobel Edge Detection
# ==========================
sobel_x = cv2.Sobel(gaussian, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gaussian, cv2.CV_64F, 0, 1, ksize=3)

# Konversi ke nilai absolut
sobel_x = cv2.convertScaleAbs(sobel_x)
sobel_y = cv2.convertScaleAbs(sobel_y)

# Gabungkan sobel X dan Y
sobel_combined = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

cv2.imwrite('output/sobel_x.jpg', sobel_x)
cv2.imwrite('output/sobel_y.jpg', sobel_y)
cv2.imwrite('output/sobel_combined.jpg', sobel_combined)

# ==========================
# 5. Tampilkan hasil
# ==========================
titles = ['Original', 'Grayscale', 'Gaussian Filter', 'Sobel Edge']
images = [image, gray, gaussian, sobel_combined]

plt.figure(figsize=(10, 8))
for i in range(4):
    plt.subplot(2, 2, i + 1)
    if i == 0:
        plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()
# ==========================
# Evaluasi MSE & PSNR
# ==========================
mse = np.mean((gray - gaussian) ** 2)
psnr = 10 * np.log10((255 ** 2) / mse)

print("MSE :", mse)
print("PSNR :", psnr)
