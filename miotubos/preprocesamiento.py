"""Preprocesamiento de imágenes de microscopía y filtro de borde de pozo (Otsu + dilatación).

Implementa el procedimiento de la Sección VIII del reporte:
1. Parte de la imagen en escala de grises de 8 bits.
2. Calcula el umbral automático de Otsu y lo acota superiormente a 0.25 * percentil_99
   para no recortar fondo ni miotubos en imágenes del centro del pozo sin pared oscura.
3. Marca píxeles candidatos oscuros por debajo del umbral acotado.
4. Conserva únicamente componentes conectados oscuros grandes (>= 1% de la foto)
   que tocan alguno de los cuatro bordes de la imagen.
5. Aplica cierre morfológico y dilatación para cubrir también el halo de transición
   alrededor de la orilla del pozo, sin afectar los miotubos internos.
6. Normaliza la imagen usando los percentiles 1 y 99 calculados EXCLUSIVAMENTE
   sobre los píxeles válidos dentro del pozo y asigna 0 a la región del borde.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from miotubos.configuracion import (
    FACTOR_TOPE_OTSU_BORDE,
    FRACCION_AREA_MINIMA_BORDE,
    FRACCION_KERNEL_CIERRE_BORDE,
    FRACCION_KERNEL_DILATACION_BORDE,
    ITERACIONES_DILATACION_BORDE,
)


@dataclass
class ResultadoFiltroBordePozo:
    """Almacena todos los resultados del filtro de borde del pozo para análisis y visualización."""

    imagen_filtrada_float: np.ndarray        # Imagen normalizada en [0, 1] con borde del pozo en 0
    imagen_filtrada_uint8: np.ndarray        # Versión en 0..255 de la imagen filtrada
    mascara_borde_pozo: np.ndarray           # Booleana (True = borde del pozo eliminado)
    mascara_oscuros_cruda: np.ndarray        # Booleana (True = píxeles por debajo del umbral Otsu acotado)
    umbral_otsu: float                       # Umbral automático original de Otsu
    umbral_acotado: float                    # Tope superior (0.25 * percentil_99)
    umbral_aplicado: float                   # min(umbral_otsu, umbral_acotado)
    percentil_99_original: float             # Percentil 99 de la imagen sin filtrar
    porcentaje_borde_pozo: float             # Porcentaje de la imagen cubierto por el borde detectado
    tiene_borde_pozo: bool                   # True si se detectó pared/orilla del pozo

    def resumen_diccionario(self) -> dict[str, Any]:
        """Devuelve un resumen serializable a JSON/CSV."""
        return {
            "umbral_otsu": round(self.umbral_otsu, 2),
            "umbral_acotado": round(self.umbral_acotado, 2),
            "umbral_aplicado": round(self.umbral_aplicado, 2),
            "percentil_99_original": round(self.percentil_99_original, 2),
            "porcentaje_borde_pozo": round(self.porcentaje_borde_pozo, 4),
            "tiene_borde_pozo": self.tiene_borde_pozo,
        }


def convertir_a_8bits(imagen_gris: np.ndarray) -> np.ndarray:
    """Convierte cualquier imagen 2D en escala de grises a formato uint8 (0..255)."""
    if imagen_gris.dtype == np.uint8:
        return imagen_gris
    valor_minimo = float(np.min(imagen_gris))
    valor_maximo = float(np.max(imagen_gris))
    if valor_maximo <= valor_minimo:
        return np.zeros(imagen_gris.shape, dtype=np.uint8)
    escalada = (imagen_gris.astype(np.float32) - valor_minimo) / (valor_maximo - valor_minimo)
    return np.round(np.clip(escalada, 0.0, 1.0) * 255.0).astype(np.uint8)


def normalizar_percentiles_sin_filtro(imagen_gris: np.ndarray) -> np.ndarray:
    """Normaliza una imagen con sus percentiles 1 y 99 sobre TODOS los píxeles (sin filtrar borde).

    Útil para comparar el contraste antes y después del filtro de Otsu + dilatación.
    """
    percentil_bajo, percentil_alto = np.percentile(imagen_gris, (1, 99))
    rango_intensidad = max(float(percentil_alto - percentil_bajo), 1.0)
    imagen_normalizada = (imagen_gris.astype(np.float32) - float(percentil_bajo)) / rango_intensidad
    return np.clip(imagen_normalizada, 0.0, 1.0)


def detectar_mascara_borde_pozo_otsu(
    imagen_gris: np.ndarray,
    factor_tope_otsu: float = FACTOR_TOPE_OTSU_BORDE,
    fraccion_area_minima: float = FRACCION_AREA_MINIMA_BORDE,
    fraccion_kernel_cierre: float = FRACCION_KERNEL_CIERRE_BORDE,
    fraccion_kernel_dilatacion: float = FRACCION_KERNEL_DILATACION_BORDE,
    iteraciones_dilatacion: int = ITERACIONES_DILATACION_BORDE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Detecta la máscara booleana del borde del pozo usando Otsu acotado + cierre + dilatación.

    Retorna:
        mascara_borde_pozo: Arreglo booleano (True en la orilla del pozo que debe excluirse).
        mascara_oscuros_cruda: Arreglo booleano de todos los píxeles bajo el umbral acotado.
        detalles: Diccionario con umbral_otsu, umbral_acotado, umbral_aplicado y percentil_99.
    """
    imagen_8bits = convertir_a_8bits(imagen_gris)
    alto, ancho = imagen_8bits.shape

    # Paso 1: Umbral automático de Otsu sobre el histograma completo.
    umbral_otsu, _ = cv2.threshold(
        imagen_8bits,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    # Paso 2: Acotar superiormente el umbral a valores realmente oscuros (0.25 * p99).
    # Esto protege las fotos tomadas en el centro del pozo (donde no existe pared negra).
    percentil_99 = float(np.percentile(imagen_8bits, 99))
    umbral_acotado = factor_tope_otsu * percentil_99
    umbral_aplicado = min(float(umbral_otsu), umbral_acotado)

    # Paso 3: Selección de píxeles candidatos oscuros (en OpenCV Otsu la clase oscura es <= umbral).
    if umbral_aplicado > 0.0 and percentil_99 > 0.0:
        mascara_oscuros_cruda = imagen_8bits <= umbral_aplicado
    else:
        mascara_oscuros_cruda = np.zeros((alto, ancho), dtype=bool)

    # Paso 4: Conservar solo regiones oscuras grandes (>= 1% de la foto) que tocan el borde.
    cantidad_componentes, mapa_etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(
        mascara_oscuros_cruda.astype(np.uint8),
        connectivity=8,
    )
    area_minima_pixeles = max(1, int(round(fraccion_area_minima * alto * ancho)))
    mascara_borde = np.zeros((alto, ancho), dtype=np.uint8)

    for id_componente in range(1, cantidad_componentes):
        area_componente = int(estadisticas[id_componente, cv2.CC_STAT_AREA])
        if area_componente < area_minima_pixeles:
            continue

        izquierda = int(estadisticas[id_componente, cv2.CC_STAT_LEFT])
        arriba = int(estadisticas[id_componente, cv2.CC_STAT_TOP])
        ancho_caja = int(estadisticas[id_componente, cv2.CC_STAT_WIDTH])
        alto_caja = int(estadisticas[id_componente, cv2.CC_STAT_HEIGHT])

        toca_orilla_imagen = (
            izquierda == 0
            or arriba == 0
            or (izquierda + ancho_caja) >= ancho
            or (arriba + alto_caja) >= alto
        )
        if toca_orilla_imagen:
            mascara_borde[mapa_etiquetas == id_componente] = 1

    # Paso 5: Cierre morfológico + dilatación para cubrir huecos y el halo alrededor de la pared.
    if np.any(mascara_borde):
        lado_menor = min(alto, ancho)
        tamano_cierre = max(3, int(round(lado_menor * fraccion_kernel_cierre)) | 1)
        tamano_dilatacion = max(3, int(round(lado_menor * fraccion_kernel_dilatacion)) | 1)

        kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamano_cierre, tamano_cierre))
        kernel_dilatacion = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (tamano_dilatacion, tamano_dilatacion),
        )

        mascara_borde = cv2.morphologyEx(mascara_borde, cv2.MORPH_CLOSE, kernel_cierre)
        if iteraciones_dilatacion > 0:
            mascara_borde = cv2.dilate(
                mascara_borde,
                kernel_dilatacion,
                iterations=iteraciones_dilatacion,
            )

    detalles = {
        "umbral_otsu": float(umbral_otsu),
        "umbral_acotado": float(umbral_acotado),
        "umbral_aplicado": float(umbral_aplicado),
        "percentil_99_original": float(percentil_99),
    }
    return mascara_borde.astype(bool), mascara_oscuros_cruda, detalles


def aplicar_filtro_borde_pozo_y_normalizar(
    imagen_gris: np.ndarray,
    usar_filtro_otsu: bool = True,
    factor_tope_otsu: float = FACTOR_TOPE_OTSU_BORDE,
    fraccion_area_minima: float = FRACCION_AREA_MINIMA_BORDE,
    fraccion_kernel_cierre: float = FRACCION_KERNEL_CIERRE_BORDE,
    fraccion_kernel_dilatacion: float = FRACCION_KERNEL_DILATACION_BORDE,
    iteraciones_dilatacion: int = ITERACIONES_DILATACION_BORDE,
) -> ResultadoFiltroBordePozo:
    """Aplica el filtro de borde de pozo (Otsu + dilatación) y normaliza solo la región válida.

    Si `usar_filtro_otsu=False`, realiza únicamente la normalización por percentiles 1 y 99
    sin excluir ninguna región (útil para experimentos comparativos).
    """
    imagen_8bits = convertir_a_8bits(imagen_gris)

    if usar_filtro_otsu:
        mascara_borde, mascara_oscuros, detalles = detectar_mascara_borde_pozo_otsu(
            imagen_8bits,
            factor_tope_otsu=factor_tope_otsu,
            fraccion_area_minima=fraccion_area_minima,
            fraccion_kernel_cierre=fraccion_kernel_cierre,
            fraccion_kernel_dilatacion=fraccion_kernel_dilatacion,
            iteraciones_dilatacion=iteraciones_dilatacion,
        )
    else:
        mascara_borde = np.zeros(imagen_8bits.shape, dtype=bool)
        mascara_oscuros = np.zeros(imagen_8bits.shape, dtype=bool)
        percentil_99 = float(np.percentile(imagen_8bits, 99))
        detalles = {
            "umbral_otsu": 0.0,
            "umbral_acotado": factor_tope_otsu * percentil_99,
            "umbral_aplicado": 0.0,
            "percentil_99_original": percentil_99,
        }

    # Normalización calculando percentiles 1 y 99 EXCLUSIVAMENTE sobre píxeles válidos.
    pixeles_validos = imagen_8bits[~mascara_borde]
    if pixeles_validos.size < 10:
        imagen_filtrada_float = np.zeros(imagen_8bits.shape, dtype=np.float32)
    else:
        percentil_bajo, percentil_alto = np.percentile(pixeles_validos, (1, 99))
        rango_intensidad = max(float(percentil_alto - percentil_bajo), 1.0)
        imagen_filtrada_float = np.clip(
            (imagen_8bits.astype(np.float32) - float(percentil_bajo)) / rango_intensidad,
            0.0,
            1.0,
        )
        imagen_filtrada_float[mascara_borde] = 0.0

    imagen_filtrada_uint8 = np.round(imagen_filtrada_float * 255.0).astype(np.uint8)
    porcentaje_borde = float(mascara_borde.mean() * 100.0)

    return ResultadoFiltroBordePozo(
        imagen_filtrada_float=imagen_filtrada_float,
        imagen_filtrada_uint8=imagen_filtrada_uint8,
        mascara_borde_pozo=mascara_borde,
        mascara_oscuros_cruda=mascara_oscuros,
        umbral_otsu=detalles["umbral_otsu"],
        umbral_acotado=detalles["umbral_acotado"],
        umbral_aplicado=detalles["umbral_aplicado"],
        percentil_99_original=detalles["percentil_99_original"],
        porcentaje_borde_pozo=porcentaje_borde,
        tiene_borde_pozo=bool(np.any(mascara_borde)),
    )


def preparar_entrada_modelo(
    imagen_gris: np.ndarray,
    ancho_trabajo: int,
    alto_trabajo: int,
    usar_filtro_otsu: bool = True,
) -> tuple[np.ndarray, np.ndarray, ResultadoFiltroBordePozo]:
    """Aplica el filtro Otsu + normalización y redimensiona imagen y máscara de borde al tamaño de trabajo.

    Usa interpolación INTER_AREA para la imagen (reduce aliasing) e INTER_NEAREST para la máscara
    binaria del borde del pozo (preserva valores discretos 0/1).
    """
    resultado_filtro = aplicar_filtro_borde_pozo_y_normalizar(
        imagen_gris,
        usar_filtro_otsu=usar_filtro_otsu,
    )
    imagen_reducida = cv2.resize(
        resultado_filtro.imagen_filtrada_uint8,
        (ancho_trabajo, alto_trabajo),
        interpolation=cv2.INTER_AREA,
    )
    mascara_borde_reducida = cv2.resize(
        resultado_filtro.mascara_borde_pozo.astype(np.uint8),
        (ancho_trabajo, alto_trabajo),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    imagen_reducida[mascara_borde_reducida] = 0
    return imagen_reducida, mascara_borde_reducida, resultado_filtro


def calcular_mapa_contraste_local(
    imagen_float_01: np.ndarray,
    mascara_borde_pozo: np.ndarray | None = None,
    escala_contraste: float = 0.16,
) -> np.ndarray:
    """Calcula un segundo canal que resalta estructuras tubulares más oscuras que su fondo local.

    Entrega a la U-Net directamente la misma señal física que permite a la línea base trazar
    caminos continuos alrededor de los lagos, dejando que la red aprenda a distinguir
    miotubos reales de burbujas o polvo.

    Entradas:
        imagen_float_01: Imagen 2D normalizada en [0, 1] (float32).
        mascara_borde_pozo: Máscara booleana opcional del borde del pozo (se fuerza a 0).
        escala_contraste: Diferencia en [0, 1] que satura el canal en 1.0 (0.16 ≈ 40 niveles de 255).

    Retorna:
        Mapa float32 2D en [0, 1] (valores altos en caminos oscuros respecto al entorno local).
    """
    alto, ancho = imagen_float_01.shape
    imagen_f32 = imagen_float_01.astype(np.float32)

    suavizada = cv2.GaussianBlur(imagen_f32, (3, 3), sigmaX=0)
    sigma_fondo = max(5.0, round(ancho * 18.0 / 1024.0, 1))
    fondo_local = cv2.GaussianBlur(suavizada, (0, 0), sigmaX=sigma_fondo)

    contraste_oscuro = np.clip((fondo_local - suavizada) / max(escala_contraste, 1e-4), 0.0, 1.0)
    if mascara_borde_pozo is not None:
        borde = mascara_borde_pozo.astype(bool)
        if borde.shape != (alto, ancho):
            borde = (
                cv2.resize(borde.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST) > 0
            )
        contraste_oscuro[borde] = 0.0
    return contraste_oscuro.astype(np.float32)
