import cv2
import matplotlib.pyplot as plt
import numpy as np

def plot_histogram(img_original, img_result):
    """
    Affiche les histogrammes de luminance (canal L) pour deux images dans l'espace colorimétrique CIELAB.

    :param img_original: Image originale (format BGR).
    :param img_result: Image résultante (format BGR).
    """
    if len(img_original.shape) != 3:
        img_original = cv2.cvtColor(img_original, cv2.COLOR_GRAY2BGR)
        
    # Conversion en CIELAB
    img_lab_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2Lab)
    img_lab_result = cv2.cvtColor(img_result, cv2.COLOR_BGR2Lab)

    # Extraction du canal L (luminance)
    L_original = img_lab_original[:, :, 0]
    L_result = img_lab_result[:, :, 0]

    # Calcul des histogrammes
    hist_L_original = cv2.calcHist([L_original], [0], None, [256], [0, 256])
    hist_L_result = cv2.calcHist([L_result], [0], None, [256], [0, 256])

    # Normalisation des histogrammes pour visualisation
    cv2.normalize(hist_L_original, hist_L_original, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist_L_result, hist_L_result, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

    # Affichage des histogrammes
    plt.figure(figsize=(10, 5))
    plt.plot(hist_L_original, label='Original', color='blue')
    plt.plot(hist_L_result, label='Result', color='red', linestyle='--')
    plt.title('Histogram of Luminance (in CIELAB)', fontsize=14)
    plt.xlabel('Intensity  (L)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_results(img_original, img_result, R, N, M, execution_time):

    hauteur, largeur = img_original.shape[:2] 

    '''RESIZE / CONVERT / SAVE / DISPLAY'''
    img_result = cv2.resize(img_result.astype(np.uint8), (largeur, hauteur))
    
    output_filename = f"our_result/result_R{R}_N{N}_M{M}.png"
    cv2.imwrite(output_filename, img_result)

    # Affichage des images avec un titre 
    plt.figure(figsize=(12, 6))
    plt.suptitle(f'STRESS\n Image size: {hauteur}x{largeur}\n R={R}, N={N}, M={M}\n Execution time:{int(np.round(execution_time))} s', fontsize=16)  # Titre global avec paramètres

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('Resulting image')
    plt.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Ajuste le titre
    plt.show()
