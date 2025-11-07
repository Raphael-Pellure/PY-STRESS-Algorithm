def saisir_parametres():
    print("===== PARAMÈTRES STRESS ===== \n")

    img_path = input("Chemin de l'image (.png, .jpg, .jpeg) : ").strip()
    if not img_path.lower().endswith((".png", ".jpg", ".jpeg")):
        raise ValueError("Format d'image non supporté.")

    try:
        R = int(input("Rayon R (1-600) : "))
        N = int(input("Nombre d'itérations N (1-20) : "))
        M = int(input("Nombre de samples M (1-100) : "))
    except ValueError:
        raise ValueError("Tous les paramètres doivent être des entiers.")

    if not (1 <= R <= 600 and 1 <= N <= 20 and 1 <= M <= 100):
        raise ValueError("Valeurs hors des plages autorisées.")

    print(f"Image : {img_path} \n R = {R} \n N = {N} \n M = {M}")

    return img_path, R, N, M
