"""Aumento de datos (Data Augmentation) coherente para imágenes de microscopía y sus máscaras.

Reglas respetadas del proyecto:
- Las transformaciones geométricas (volteos, rotaciones, zoom/recorte) se aplican de forma
  idéntica a la imagen y a la máscara.
- La máscara SIEMPRE usa interpolación de vecino más cercano (`cv2.INTER_NEAREST`) para no
  deformar ni crear valores intermedios fuera de {0, 1}.
- Las transformaciones fotométricas (contraste, brillo, gamma, ruido y desenfoque ligero)
  se aplican ÚNICAMENTE a la imagen, nunca a la máscara.
"""
from __future__ import annotations

import random

import cv2
import numpy as np


def aplicar_aumentos_entrenamiento(
    imagen_float: np.ndarray,
    mascara_float: np.ndarray,
    probabilidad_volteo_horizontal: float = 0.5,
    probabilidad_volteo_vertical: float = 0.5,
    probabilidad_rotacion_ligera: float = 0.5,
    angulo_maximo_grados: float = 20.0,
    probabilidad_zoom: float = 0.35,
    rango_zoom: tuple[float, float] = (0.88, 1.15),
    probabilidad_fotometrico: float = 0.7,
    probabilidad_ruido: float = 0.3,
    probabilidad_desenfoque: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica aumentos geométricos coherentes y perturbaciones fotométricas suaves.

    Entradas:
        imagen_float: Arreglo float32 2D con intensidades en [0, 1].
        mascara_float: Arreglo float32 2D con valores binarios {0.0, 1.0}.

    Retorna:
        (imagen_aumentada, mascara_aumentada) con la misma forma 2D.
    """
    imagen_aug = imagen_float.copy()
    mascara_aug = mascara_float.copy()
    alto, ancho = imagen_aug.shape

    # 1. Volteos horizontales y verticales (invarianza natural de cultivos celulares).
    if random.random() < probabilidad_volteo_horizontal:
        imagen_aug = np.fliplr(imagen_aug)
        mascara_aug = np.fliplr(mascara_aug)

    if random.random() < probabilidad_volteo_vertical:
        imagen_aug = np.flipud(imagen_aug)
        mascara_aug = np.flipud(mascara_aug)

    # 2. Rotación ligera y/o zoom moderado con matriz afín conjunta.
    aplicar_rotacion = random.random() < probabilidad_rotacion_ligera
    aplicar_zoom = random.random() < probabilidad_zoom
    if aplicar_rotacion or aplicar_zoom:
        angulo = random.uniform(-angulo_maximo_grados, angulo_maximo_grados) if aplicar_rotacion else 0.0
        escala = random.uniform(rango_zoom[0], rango_zoom[1]) if aplicar_zoom else 1.0
        centro = (ancho / 2.0, alto / 2.0)
        matriz_afin = cv2.getRotationMatrix2D(centro, angulo, escala)

        # Pequeño desplazamiento aleatorio para variar la posición de los miotubos.
        desplazamiento_x = random.uniform(-0.04 * ancho, 0.04 * ancho)
        desplazamiento_y = random.uniform(-0.04 * alto, 0.04 * alto)
        matriz_afin[0, 2] += desplazamiento_x
        matriz_afin[1, 2] += desplazamiento_y

        imagen_aug = cv2.warpAffine(
            imagen_aug,
            matriz_afin,
            (ancho, alto),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mascara_aug = cv2.warpAffine(
            mascara_aug,
            matriz_afin,
            (ancho, alto),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    # 3. Cambios leves de contraste, brillo y gamma (SOLO sobre la imagen).
    if random.random() < probabilidad_fotometrico:
        factor_contraste = random.uniform(0.85, 1.15)
        desplazamiento_brillo = random.uniform(-0.06, 0.06)
        imagen_aug = np.clip(imagen_aug * factor_contraste + desplazamiento_brillo, 0.0, 1.0)

        exponente_gamma = random.uniform(0.85, 1.15)
        imagen_aug = np.power(np.clip(imagen_aug, 0.0, 1.0), exponente_gamma)

    # 4. Ruido gaussiano suave para simular ruido del sensor del microscopio.
    if random.random() < probabilidad_ruido:
        desviacion_ruido = random.uniform(0.005, 0.02)
        ruido = np.random.normal(0.0, desviacion_ruido, size=imagen_aug.shape).astype(np.float32)
        imagen_aug = np.clip(imagen_aug + ruido, 0.0, 1.0)

    # 5. Desenfoque ligero ocasional para simular ligeras variaciones de enfoque.
    if random.random() < probabilidad_desenfoque:
        imagen_aug = cv2.GaussianBlur(imagen_aug, (3, 3), sigmaX=0.6)

    mascara_aug = (mascara_aug > 0.5).astype(np.float32)
    return imagen_aug.astype(np.float32), mascara_aug
