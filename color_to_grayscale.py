"""    
    Calcule l'image en niveaux de gris à partir d'une image RGB en utilisant un échantillonnage local.

    Arguments:
        img: image à traiter (RGB)
        R: rayon de l'échantillonnage
        N: nombre d'itérations pour l'échantillonnage
        M: nombre de points échantillonnés
"""

import numpy as np
import cv2

from joblib import Parallel, delayed
import process_pixel as pp


def color_to_grayscale(img, R, N, M):

    if len(img.shape) == 3:
        hauteur, largeur, canaux = img.shape
    
        # Parallel processing for RGB image
        results = Parallel(n_jobs=-1)(
        delayed(pp.convert_to_grayscale)(x0, y0, img, R, N, M)
        for y0 in range(hauteur)
        for x0 in range(largeur)
        )
        # Reconstruction of the RGB image
        img_result = np.array(results, dtype=np.uint8).reshape((hauteur, largeur))
        img_result = cv2.cvtColor(img_result, cv2.COLOR_GRAY2BGR)

    else: 
        print("L'image n'est pas en RGB, aucune conversion effectuée.")
    
    return img_result
