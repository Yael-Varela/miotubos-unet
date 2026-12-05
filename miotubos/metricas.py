"""Métricas de evaluación para segmentación binaria (IoU, Dice/F1, Precisión y Recall).

Evita usar exactitud global (accuracy) debido al fuerte desbalance entre fondo y miotubo.
Incluye búsqueda del umbral óptimo exclusivamente sobre el conjunto de validación.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def calcular_matriz_confusion_binaria(
    mascara_predicha: np.ndarray,
    mascara_real: np.ndarray,
) -> np.ndarray:
    """Calcula [verdaderos_positivos, falsos_positivos, falsos_negativos] para una imagen."""
    pred = mascara_predicha.astype(bool)
    real = mascara_real.astype(bool)
    verdaderos_positivos = int(np.sum(pred & real))
    falsos_positivos = int(np.sum(pred & ~real))
    falsos_negativos = int(np.sum(~pred & real))
    return np.array([verdaderos_positivos, falsos_positivos, falsos_negativos], dtype=np.int64)


def calcular_metricas_desde_conteos(conteos_tp_fp_fn: np.ndarray) -> dict[str, float]:
    """Calcula IoU, Dice, Precisión y Recall a partir de [TP, FP, FN]."""
    tp, fp, fn = (int(conteos_tp_fp_fn[0]), int(conteos_tp_fp_fn[1]), int(conteos_tp_fp_fn[2]))
    denominador_iou = tp + fp + fn
    denominador_dice = 2 * tp + fp + fn

    iou = (tp / denominador_iou) if denominador_iou > 0 else 1.0
    dice = ((2 * tp) / denominador_dice) if denominador_dice > 0 else 1.0
    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 1.0 if (tp + fn == 0) else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }


def resumir_metricas_conjunto(lista_conteos: list[np.ndarray]) -> dict[str, Any]:
    """Resume métricas micro (acumulando píxeles) y macro (promedio por imagen).

    También reporta `macro_con_miotubos`, que promedia únicamente las imágenes que tienen
    al menos un píxel anotado para no premiar predicciones completamente vacías.
    """
    conteos_con_miotubos = [c for c in lista_conteos if (c[0] + c[2]) > 0]
    metricas_por_imagen = [calcular_metricas_desde_conteos(c) for c in lista_conteos]
    metricas_positivas = [calcular_metricas_desde_conteos(c) for c in conteos_con_miotubos]
    claves = ("iou", "dice", "precision", "recall")

    return {
        "micro": calcular_metricas_desde_conteos(np.sum(lista_conteos, axis=0)),
        "macro": {clave: float(np.mean([m[clave] for m in metricas_por_imagen])) for clave in claves},
        "macro_con_miotubos": (
            {clave: float(np.mean([m[clave] for m in metricas_positivas])) for clave in claves}
            if metricas_positivas
            else None
        ),
        "imagenes_sin_anotaciones": len(lista_conteos) - len(conteos_con_miotubos),
        "imagenes_vacias_con_falsos_positivos": int(
            sum(1 for c in lista_conteos if (c[0] + c[2]) == 0 and c[1] > 0)
        ),
    }


def buscar_mejor_umbral_validacion(
    mapas_probabilidad: np.ndarray,
    mascaras_reales: np.ndarray,
    mascaras_borde_pozo: np.ndarray | None = None,
    umbrales_candidatos: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> dict[str, Any]:
    """Elige el mejor umbral de binarización usando SOLO el conjunto de validación.

    Maximiza el Dice macro sobre imágenes con anotaciones reales (evita favorecer predicciones vacías).
    """
    mejor_resultado: dict[str, Any] | None = None
    mejor_puntaje = -1.0

    for umbral in umbrales_candidatos:
        lista_conteos: list[np.ndarray] = []
        for indice, (probabilidad, mascara_real) in enumerate(zip(mapas_probabilidad, mascaras_reales)):
            prediccion = probabilidad >= umbral
            if mascaras_borde_pozo is not None:
                prediccion = prediccion & (~mascaras_borde_pozo[indice])
            lista_conteos.append(calcular_matriz_confusion_binaria(prediccion, mascara_real))

        resumen = resumir_metricas_conjunto(lista_conteos)
        puntaje = (
            resumen["macro_con_miotubos"]["dice"]
            if resumen["macro_con_miotubos"] is not None
            else resumen["macro"]["dice"]
        )
        if puntaje > mejor_puntaje:
            mejor_puntaje = puntaje
            mejor_resultado = {
                "umbral": float(umbral),
                "metricas": resumen,
            }

    assert mejor_resultado is not None
    return mejor_resultado
