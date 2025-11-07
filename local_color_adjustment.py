"""    
    Calcule la nouvelle image en ajustant les couleurs localement en fonction de l'enveloppe des pixels voisins.

    Arguments:
        img: image à traiter (grayscale ou RGB)
        R: rayon de l'échantillonnage
        N: nombre d'itérations pour l'échantillonnage
        M: nombre de points échantillonnés
"""

import numpy as np
import cv2
from joblib import Parallel, delayed

import process_pixel as pp

def local_color_adjustment(img, R, N, M):

    if len(img.shape) == 3:  # image RGB 
        hauteur, largeur, canaux = img.shape
    
        # Parallel processing
        results = Parallel(n_jobs=-1)(
        delayed(pp.process_pixel_rgb)(x0, y0, channel, img, R, N, M)
        for y0 in range(hauteur)
        for x0 in range(largeur)
        for channel in range(3)
        )

        # Reconstruction de l'image RGB
        img_result = np.array(results, dtype=np.uint8).reshape((hauteur, largeur, 3))
        
   

    else:  # image Grayscale 
        hauteur, largeur = img.shape
    
        results = Parallel(n_jobs=-1)(
        delayed(pp.process_pixel_grayscale)(x0, y0, img, R, N, M)
        for y0 in range(hauteur)
        for x0 in range(largeur)
        )

        # Reconstruction de l'image grayscale
        img_result = np.array(results, dtype=np.uint8).reshape((hauteur, largeur))
        img_result = cv2.cvtColor(img_result, cv2.COLOR_GRAY2BGR)  # Convertion en BGR pour afficher

    return img_result