READ ME

Prérequis: Python ≥ 3.7 / OpenCV / NumPy / Matplotlib / scikit-image
pip install opencv-python numpy matplotlib scikit-image

Fonctionnement: 

1. Lancer le main
2. Sélectionner une image: 
Data/amelioration_contraste/low/493.png 
(ou 'Data/amelioration_contraste/low/1.png ou Data/amelioration_contraste/low/778.png)
3. Choisir R: entrer un nombre entre 0 et 600
4. Choisir N: entrer un nombre entre 0 et 10
5. Choisir M: entrer un nombre entre 0 et 50
6. Appuyer sur entré

Chacune des fonctions peut être testé individuellement.


L'usage de l'ia (chatgpt) aura été utile pour:

-Chercher des pistes d'améliorations (vitesse en parallélisant, quels affichages mettre en avant, quels metriques sont pertinentes ex: skimage.metrics utilisé pour les calculs de psnr et ssim)

-Le tracé des graphiques (découverte de cv2.calcHist, ...)

-Débogage dans certains cas (ex: formats d'images incohérents)

