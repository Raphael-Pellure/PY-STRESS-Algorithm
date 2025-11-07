"""    
    Calcule l'enveloppe de l'image à l'aide d'un échantillonnage stochastique.

    Arguments:
        img: image à traiter N'AYANT QUE UNE DIMENSION (grayscale ou un des canaux RGB)
        p0: point de référence pour le calcul de l'enveloppe
        R: rayon de l'échantillonnage
        N: nombre d'itérations pour l'échantillonnage
        M: nombre de points échantillonnés
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
import time

from stochastic_disk_test import stochastic_disk_test
from stochastic_polar_sampling import stochastic_polar_sampling


def calcul_enveloppe(img, p0, R, N, M):

    Emin = 0 
    Emax = 0
    r = np.zeros(N)  
    v = np.zeros(N)  
    p0_val = img[p0[0], p0[1]]  # Valeur du pixel de départ p0

    # On fait N échantillons et on calcule le Emin et Emax pour construire l'enveloppe
    for i in range(N):
        
        sample = stochastic_polar_sampling(img, p0, R, M)[0]
        #sample = stochastic_disk_test(img, p0, R, M) # première version plus longue

        s_i_max = np.max(sample)
        s_i_min = np.min(sample)

        r[i] = s_i_max - s_i_min

        if (r[i] == 0):
            v[i] = 1/2
        else:
            v[i] = (p0_val - s_i_min) / r[i]

    r_moyen = np.mean(r)  
    v_moyen = np.mean(v)  

    Emin = p0_val - r_moyen * v_moyen  
    Emax = p0_val + r_moyen * (1 - v_moyen)  

    return Emin, Emax


# TEST
if __name__ == "__main__":
    img_path = "Data/amelioration_contraste/low/493.png"
    img_original = cv2.imread(img_path)      
    img_grayscale = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY) 

    img = img_grayscale

    p0 = (350, 550)  
    R = 100 
    N = 5  
    M = 50  


    start_time = time.time()

    Emin, Emax = calcul_enveloppe(img, p0, R, N, M)

    end_time = time.time()
    elapsed_time = end_time - start_time

    print("Elapsed time:", 1000*elapsed_time, "ms")

    print("p0:", img[p0[0], p0[1]] )
    print("Emin:", Emin)
    print("Emax:", Emax)

    # Choisir même ligne que p0
    line_idx = p0[0]
    scan_line = img[line_idx, :]

    # Initialiser enveloppes
    emin_line = np.zeros_like(scan_line, dtype=float)
    emax_line = np.zeros_like(scan_line, dtype=float)
    new_line = np.zeros_like(scan_line, dtype=float)

    # Calculer Emin et Emax pour la ligne
    for col in range(scan_line.shape[0]):
        p0_value = img[line_idx, col]

        Emin, Emax = calcul_enveloppe(img, (line_idx, col), R, N, M)
        emin_line[col] = Emin
        emax_line[col] = Emax

        if Emax != Emin:
            p_stress = (p0_value - Emin) / (Emax - Emin)
        else:
            p_stress = p0_value

        new_line[col] = p_stress*255


    # Tracer la figure
    plt.figure(figsize=(12, 5))
    plt.plot(scan_line, color='blue', label='intensité originale')
    plt.plot(emin_line, color='green', label='Emin')
    plt.plot(emax_line, color='red', label='Emax')
    plt.plot(new_line, color='orange', label='intensité corrigée')
    plt.title(f'Enveloppes à la ligne {line_idx}')
    plt.xlabel('x')
    plt.ylabel('Intensité')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



