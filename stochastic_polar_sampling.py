"""    
    Effectue un échantillonnage stochastique en coordonnées polaires sur l'image.

    Arguments:
        img: image à traiter N'AYANT QUE UNE DIMENSION (grayscale ou un des canaux RGB)
        p0: point de départ pour l'échantillonnge
        R: rayon de l'échantillonnage
        M: nombre de points échantillonnés
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
import time


# Précalcul des valeurs possibles de cos et sin (pour éviter de recalculer à chaque itération)
theta_values = np.linspace(0, 2 * np.pi, 360)
cos_values = np.cos(theta_values)
sin_values = np.sin(theta_values)

def stochastic_polar_sampling(img, p0, R, M):
    sample = np.zeros(M)
    positions = [p0]
    p0_val = img[p0[0], p0[1]]
    sample[0] = p0_val  # p0 appartient toujours au sample

    for i in range(1, M):
        while True:

            # Sample p(d) prop à 1/d: à chier enfaite on est en 1/d^2 car est sur un disque
            #eps = 1e-3  # To avoid division by zero at d = 0
            #u = np.random.uniform(0, 1)
            #d = eps * (R / eps) ** u  # CDF^-1(u)

            # Sample uniforme sur le disque 1/d
            d = np.random.uniform(0, R)

            # Sample uniforme en AIRE: tend plus vers les bords 
            #d = np.sqrt(np.random.uniform(0, R**2))

            theta_index = np.random.randint(0, len(theta_values))  # Choix aléatoire de l'angle
            cos_theta = cos_values[theta_index]
            sin_theta = sin_values[theta_index]

            x = int(p0[1] + d * cos_theta) 
            y = int(p0[0] + d * sin_theta)

            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0] and (y, x) != p0:
                sample[i] = img[y, x]
                positions.append((y, x))
                break

    return sample, positions



# TEST
if __name__ == "__main__":
    img_path = "Data/amelioration_contraste/low/493.png"
    img_original = cv2.imread(img_path)
    img_grayscale = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)

    p0 = (350, 550) 
    R = 100
    M = 50

    start_time = time.time()
    sample, positions = stochastic_polar_sampling(img_grayscale, p0, R, M)
    end_time = time.time()

    elapsed_time = end_time - start_time
    print("Elapsed time:", 1000 * elapsed_time, "ms")
    print("Sample values:", sample)

    # Plot positions des samples 
    y_coords, x_coords = zip(*positions)
    plt.figure(figsize=(6, 6))
    plt.imshow(img_grayscale, cmap='gray')
    plt.scatter(p0[1], p0[0], c='red', label='p0', marker='x')
    plt.scatter(x_coords, y_coords, c='lime', label='Sample', alpha=0.6)
    circle = plt.Circle((p0[1], p0[0]), R, color='red', fill=False, linestyle='-')
    plt.gca().add_patch(circle)
    plt.legend()
    plt.title("Sample Distribution")
    plt.axis('off')
    plt.show()
