"""    
    process_pixel_rgb: Calcule la nouvelle valeur d'un canal du pixel en fonction de son enveloppe locale.

    Arguments:
        img: image à traiter N'AYANT QUE UNE DIMENSION (grayscale ou un des canaux RGB)
        x0: abcisse pixel étudié
        y0: ordonnée pixel étudié
        channel: canal de l'image (0, 1, 2 pour RGB)
        R: rayon de l'échantillonnage
        N: nombre d'itérations pour l'échantillonnage
        M: nombre de points échantillonnés
"""

import numpy as np
import cv2
import time
from calcul_enveloppe import calcul_enveloppe

def process_pixel_rgb(x0, y0, channel, img, R, N, M):
    p0 = (y0, x0)
    p0_value = img[p0[0], p0[1], channel]
    Emin, Emax = calcul_enveloppe(img[:, :, channel], p0, R, N, M)

    if Emax != Emin:
        p_stress = (p0_value - Emin) / (Emax - Emin)
        value = np.clip(int(p_stress * 255), 0, 255) # normalisation entre 0 et 255
    else:
        value = int(p0_value)  # garder la valeur originale
    return value

def process_pixel_grayscale(x0, y0, img, R, N, M):
    p0 = (y0, x0)
    p0_value = img[p0[0], p0[1]]
    Emin, Emax = calcul_enveloppe(img, p0, R, N, M)

    if Emax != Emin:
        p_stress = (p0_value - Emin) / (Emax - Emin)
        value = np.clip(int(p_stress * 255), 0, 255)
    else:
        value = int(p0_value)
    return value

def convert_to_grayscale(x0, y0, img, R, N, M):
    p0 = (y0, x0)
    p0_value = img[p0[0], p0[1]]  # RGB pixel

    w = np.zeros(3)
    b = np.zeros(3)

    for channel in range(3):
        Emin, Emax = calcul_enveloppe(img[:, :, channel], p0, R, N, M)
        w[channel] = Emax
        b[channel] = Emin

    norm_squared = np.sum((w - b) ** 2)
    if norm_squared != 0:
        g = np.dot((p0_value - b), (w - b)) / norm_squared
        value = np.clip(int(g * 255), 0, 255)
    else:
        value = int(np.mean(p0_value))  # moyenne des 3 canaux
    return value

# TEST
if __name__ == "__main__":
    img_path = "Data/amelioration_contraste/low/493.png"
    img_original = cv2.imread(img_path)
    img_grayscale = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)

    R = 100
    N = 5
    M = 50
    x0, y0 = 550 , 350

    start_time = time.time()

    processed_img_rgb = np.zeros(3, dtype=np.uint8)

    for channel in range(3):
        processed_img_rgb[channel] = process_pixel_rgb(x0, y0, channel, img_original, R, N, M)

    end_time = time.time()

    elapsed_time = 1000 * (end_time - start_time)

    print("Elapsed time:", round(elapsed_time, 2), "ms")
    print("Original RGB pixel:", img_original[y0, x0])
    print("Processed RGB pixel:", processed_img_rgb)

    #processed_img_gray = process_pixel_grayscale(x0, y0, img_grayscale, R, N, M)
    #converted_gray_from_rgb = convert_to_grayscale(x0, y0, img_original, R, N, M)

    #print("Original Grayscale pixel:", img_grayscale[y0, x0])
    #print("Processed Grayscale pixel:", processed_img_gray)
    #print("Converted grayscale from RGB (STRESS):", converted_gray_from_rgb)
