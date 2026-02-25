# Importar librerías necesarias
import cv2
import numpy as np
import os
import random
import time

# Carpeta donde están las imágenes del dataset
current_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(current_dir, "Huellas")  # Cambia esta ruta según tu carpeta en Colab

# Cargar todas las imágenes en un diccionario {usuario: [imagenes]}
dataset = {}
for filename in os.listdir(dataset_path):
    if filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".tif"):  # <- Agregado .tif
        usuario = filename.split("_")[0]  # Asumiendo nombre: 101_1.tif, 102_2.tif, etc.
        img = cv2.imread(os.path.join(dataset_path, filename), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue  # Ignorar si no se cargó correctamente
        if usuario not in dataset:
            dataset[usuario] = []
        dataset[usuario].append(img)

# Función de preprocesamiento: binarización adaptativa
def preprocesar(img):
    img = cv2.resize(img, (300,300))  # Normalizar tamaño
    bin_img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
    return bin_img

# Inicializar ORB
orb = cv2.ORB_create()

# Función para obtener keypoints y descriptores
def extraer_features(img):
    kp, des = orb.detectAndCompute(img, None)
    return kp, des

# Elegir aleatoriamente una huella "desconocida"
usuario_desconocido = random.choice(list(dataset.keys()))
imagen_desconocida = random.choice(dataset[usuario_desconocido])
imagen_desconocida = preprocesar(imagen_desconocida)

# Extraer características de la huella desconocida
kp1, des1 = extraer_features(imagen_desconocida)

# Inicializar FLANN Matcher para ORB
index_params = dict(algorithm=6,  # FLANN_INDEX_LSH
                    table_number=6,
                    key_size=12,
                    multi_probe_level=1)
search_params = dict(checks=50)
flann = cv2.FlannBasedMatcher(index_params, search_params)

# Comparar con todas las huellas del dataset
mejor_usuario = None
mejor_coincidencia = 0
start_time = time.time()

for usuario, imagenes in dataset.items():
    total_matches = 0
    for img in imagenes:
        img_proc = preprocesar(img)
        kp2, des2 = extraer_features(img_proc)
        if des2 is None or des1 is None:
            continue
        matches = flann.knnMatch(des1, des2, k=2)
        # Lowe's Ratio Test
        buenos_matches = []
        for m_n in matches:
          if len(m_n) == 2:
             m, n = m_n
             if m.distance < 0.75 * n.distance:
                buenos_matches.append(m)
        total_matches += len(buenos_matches)
    if total_matches > mejor_coincidencia:
        mejor_coincidencia = total_matches
        mejor_usuario = usuario

end_time = time.time()

# Mostrar resultados
print(f"Usuario real de la huella: {usuario_desconocido}")
print(f"Usuario identificado por el sistema: {mejor_usuario}")
print(f"Puntaje de coincidencia: {mejor_coincidencia}")
print(f"Tiempo de ejecución: {end_time - start_time:.2f} segundos")