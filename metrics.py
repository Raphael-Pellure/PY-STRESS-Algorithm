import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


def compare_results(original, result, title='Résultat'):

    # Vérifie que les deux images ont la même taille
    if original.shape != result.shape:
        raise ValueError("Les dimensions des images ne correspondent pas.")

    # Conversion en niveaux de gris si les images sont en couleur
    if len(original.shape) == 3 and original.shape[2] == 3:
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        result_gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    else:
        original_gray = original
        result_gray = result

    # Calcul des métriques
    ssim_val = ssim(original_gray, result_gray)
    psnr_val = psnr(original_gray, result_gray)

    print(f"\n[{title}]")
    print(f"SSIM : {ssim_val:.4f}")
    print(f"PSNR : {psnr_val:.2f} dB")

    # Histogramme
    hist_orig = cv2.calcHist([original_gray], [0], None, [256], [0, 256])
    hist_res = cv2.calcHist([result_gray], [0], None, [256], [0, 256])
    hist_orig /= hist_orig.sum()
    hist_res /= hist_res.sum()
    hist_diff = np.sum(np.abs(hist_orig - hist_res))
    print(f"Différence d'histogramme (L1) : {hist_diff:.4f}")

    # Affichage
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(original_gray, cmap='gray')
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Résultat")
    plt.imshow(result_gray, cmap='gray')
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Différence (abs)")
    plt.imshow(cv2.absdiff(original_gray, result_gray), cmap='hot')
    plt.axis("off")

    plt.tight_layout()
    plt.show()
