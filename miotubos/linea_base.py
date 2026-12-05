"""Línea base clásica (sin deep learning) para segmentación de miotubos.

Funciona como punto de referencia reproducible para comprobar si la red U-Net
realmente aporta una mejora real sobre técnicas tradicionales de procesamiento
de imágenes:
1. Recibe la imagen filtrada con Otsu + dilatación (sin el borde del pozo).
2. Aplica suavizado ligero (Gaussiano 3x3) para reducir ruido.
3. Estima el fondo local mediante desenfoque gaussiano amplio y detecta regiones
   significativamente más oscuras que su entorno local.
4. Suprime cualquier respuesta sobre `mascara_borde_pozo`.
5. Aplica cierre morfológico para unir pequeños huecos dentro de un miotubo.
6. Filtra componentes conectados por área mínima y relación de aspecto (elongación)
   para conservar estructuras alargadas tipo miotubo.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from miotubos.metricas import calcular_matriz_confusion_binaria, resumir_metricas_conjunto
from miotubos.utilidades import guardar_json


def segmentar_linea_base_clasica(
    imagen_filtrada_uint8: np.ndarray,
    configuracion_clasica: dict[str, Any],
    mascara_borde_pozo: np.ndarray | None = None,
) -> np.ndarray:
    """Segmenta miotubos mediante reglas clásicas de procesamiento de imágenes.

    Parámetros:
        imagen_filtrada_uint8: Imagen preprocesada 2D en 0..255.
        configuracion_clasica: Diccionario con:
            - `diferencia_fondo`: cuántos niveles más oscuro que el fondo local debe ser un píxel.
            - `sigma_fondo`: escala del desenfoque gaussiano que estima el fondo local.
            - `area_minima`: área mínima en píxeles de una región candidata.
            - `relacion_aspecto_minima`: razón largo/ancho mínima (filtra manchas redondas).
        mascara_borde_pozo: Máscara booleana del borde del pozo a excluir.

    Retorna:
        Máscara binaria uint8 (0 = fondo, 1 = miotubo).
    """
    diferencia_fondo = float(configuracion_clasica["diferencia_fondo"])
    sigma_fondo = float(configuracion_clasica.get("sigma_fondo", 9.0))
    area_minima = int(configuracion_clasica["area_minima"])
    relacion_aspecto_minima = float(configuracion_clasica["relacion_aspecto_minima"])

    # Paso 1: Suavizado ligero para atenuar ruido de alta frecuencia.
    imagen_suavizada = cv2.GaussianBlur(imagen_filtrada_uint8, (3, 3), sigmaX=0)

    # Paso 2: Estimación del fondo local y detección de regiones más oscuras que el fondo.
    fondo_local = cv2.GaussianBlur(imagen_suavizada, (0, 0), sigmaX=sigma_fondo)
    contraste_oscuro = fondo_local.astype(np.float32) - imagen_suavizada.astype(np.float32)
    mascara_candidata = (contraste_oscuro > diferencia_fondo).astype(np.uint8)

    # Paso 3: Suprimir explícitamente la orilla del pozo detectada por Otsu + dilatación.
    if mascara_borde_pozo is not None:
        mascara_candidata[mascara_borde_pozo.astype(bool)] = 0

    # Paso 4: Cierre morfológico para unir huecos pequeños dentro de cada miotubo.
    kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mascara_cerrada = cv2.morphologyEx(mascara_candidata, cv2.MORPH_CLOSE, kernel_cierre)

    # Paso 5: Filtrar componentes conectados por área y forma alargada.
    cantidad_componentes, mapa_etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(
        mascara_cerrada,
        connectivity=8,
    )
    mascara_final = np.zeros_like(mascara_cerrada, dtype=np.uint8)

    for id_componente in range(1, cantidad_componentes):
        area = int(estadisticas[id_componente, cv2.CC_STAT_AREA])
        if area < area_minima:
            continue

        # Usar recorte de la caja delimitadora en lugar de recorrer toda la imagen (1000x más rápido en alta resolución).
        x0 = int(estadisticas[id_componente, cv2.CC_STAT_LEFT])
        y0 = int(estadisticas[id_componente, cv2.CC_STAT_TOP])
        w0 = int(estadisticas[id_componente, cv2.CC_STAT_WIDTH])
        h0 = int(estadisticas[id_componente, cv2.CC_STAT_HEIGHT])
        recorte = (mapa_etiquetas[y0 : y0 + h0, x0 : x0 + w0] == id_componente).astype(np.uint8)
        contornos, _ = cv2.findContours(recorte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contornos:
            continue
        contorno_principal = max(contornos, key=cv2.contourArea)
        (_, _), (ancho_rect, alto_rect), _ = cv2.minAreaRect(contorno_principal)
        lado_largo = max(ancho_rect, alto_rect)
        lado_corto = max(min(ancho_rect, alto_rect), 1.0)
        elongacion = lado_largo / lado_corto

        if elongacion >= relacion_aspecto_minima:
            mascara_final[y0 : y0 + h0, x0 : x0 + w0][recorte > 0] = 1

    if mascara_borde_pozo is not None:
        mascara_final[mascara_borde_pozo.astype(bool)] = 0

    return mascara_final


def ajustar_linea_base_en_validacion(
    imagenes_validacion: np.ndarray,
    mascaras_validacion: np.ndarray,
    bordes_validacion: np.ndarray,
    ancho_trabajo: int,
    alto_trabajo: int,
    usar_filtro_otsu: bool,
    directorio_experimento: Path,
) -> dict[str, Any]:
    """Busca la mejor configuración clásica exclusivamente sobre el conjunto de validación.

    Nunca consulta el conjunto de prueba. Guarda el resultado en `linea_base.json`.
    """
    # Escalar áreas y sigma proporcionalmente respecto a la referencia 512x384.
    factor_escala_lineal = ancho_trabajo / 512.0
    factor_escala_area = (ancho_trabajo * alto_trabajo) / (512.0 * 384.0)

    rejilla_diferencia = [6, 10, 14]
    rejilla_sigma = [round(9.0 * factor_escala_lineal, 1), round(15.0 * factor_escala_lineal, 1)]
    rejilla_area = [max(20, int(round(20 * factor_escala_area))), max(45, int(round(45 * factor_escala_area)))]
    rejilla_elongacion = [1.5, 2.2]

    mejor_registro: dict[str, Any] | None = None
    mejor_dice = -1.0
    total_candidatos = 0

    for diferencia, sigma, area, elongacion in itertools.product(
        rejilla_diferencia,
        rejilla_sigma,
        rejilla_area,
        rejilla_elongacion,
    ):
        total_candidatos += 1
        config_actual = {
            "diferencia_fondo": diferencia,
            "sigma_fondo": sigma,
            "area_minima": area,
            "relacion_aspecto_minima": elongacion,
        }
        conteos_validacion = [
            calcular_matriz_confusion_binaria(
                segmentar_linea_base_clasica(img, config_actual, mascara_borde_pozo=borde),
                mascara_real,
            )
            for img, mascara_real, borde in zip(imagenes_validacion, mascaras_validacion, bordes_validacion)
        ]
        resumen = resumir_metricas_conjunto(conteos_validacion)
        puntaje_dice = (
            resumen["macro_con_miotubos"]["dice"]
            if resumen["macro_con_miotubos"] is not None
            else resumen["macro"]["dice"]
        )

        if puntaje_dice > mejor_dice:
            mejor_dice = puntaje_dice
            mejor_registro = {
                "configuracion": config_actual,
                "metricas_validacion": resumen,
                "ancho_trabajo": ancho_trabajo,
                "alto_trabajo": alto_trabajo,
                "usar_filtro_otsu": usar_filtro_otsu,
                "criterio_seleccion": "Máximo Dice macro en imágenes de validación con miotubos anotados",
                "candidatos_evaluados": total_candidatos,
            }

    assert mejor_registro is not None
    mejor_registro["candidatos_evaluados"] = total_candidatos
    guardar_json(directorio_experimento / "linea_base.json", mejor_registro)
    return mejor_registro
