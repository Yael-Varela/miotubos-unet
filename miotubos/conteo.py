"""Post-procesamiento morfológico (histéresis + forma de tubo) y conteo aproximado de miotubos.

Atiende los tres problemas comunes al pasar de mapas de probabilidad a miotubos detectados:
1. Puntos y manchas redondas (células sueltas, burbujas, polvo):
   Se filtran exigiendo área mínima, largo mínimo del eje mayor y elongación (largo/ancho >= 1.9),
   excepto en regiones muy grandes que suelen corresponder a cruces de varios miotubos.
2. Miotubos cortados a la mitad:
   Se aplica binarización con histéresis (doble umbral): un umbral alto selecciona semillas muy
   seguras y un umbral bajo conserva píxeles conectados a esas semillas, reconectando tramos
   rotos sin encender ruido aislado.
3. Desbordes ligeros hacia el fondo:
   El umbral alto controla el inicio de las regiones y se suprime siempre el borde del pozo.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from miotubos.configuracion import (
    ELONGACION_MINIMA_MIOTUBO,
    FACTOR_UMBRAL_BAJO_HISTERESIS,
    FRACCION_AREA_CRUCE_EXENTO,
    FRACCION_AREA_MINIMA_MIOTUBO,
    FRACCION_LARGO_MINIMO_MIOTUBO,
    TAMANO_CIERRE_CONTEO_RELATIVO,
)


@dataclass
class ResultadoConteoMiotubos:
    """Resultado de filtrar, separar y contar las regiones de miotubos detectadas en una imagen."""

    conteo_aproximado: int                     # Número aproximado de miotubos (regiones o ramas de esqueleto)
    mascara_miotubos_limpia: np.ndarray        # Máscara binaria (uint8 0/1) ya filtrada por área y forma
    mapa_etiquetas: np.ndarray                 # Arreglo int32 donde cada miotubo tiene ID 1..N
    centros_miotubos: list[tuple[int, int]]    # Coordenadas (x, y) de cada miotubo para etiquetar
    porcentaje_cobertura: float                # Porcentaje de píxeles cubiertos por miotubos
    regiones_descartadas_ruido: int = 0        # Cuántas manchas pequeñas/redondas fueron eliminadas
    conteo_regiones_conectadas: int = 0        # Regiones conectadas puras (sin separar uniones)
    conteo_ramas_esqueleto: int = 0            # Tramos tubulares estimados al separar uniones en "Y"
    uso_conteo_esqueleto: bool = False         # True si `conteo_aproximado` usa ramas de esqueleto


def binarizar_con_histeresis(
    mapa_probabilidad: np.ndarray,
    umbral_alto: float,
    umbral_bajo: float | None = None,
    mascara_borde_pozo: np.ndarray | None = None,
) -> np.ndarray:
    """Binariza un mapa de probabilidad usando doble umbral con histéresis.

    Conserva únicamente las regiones de `mapa_probabilidad >= umbral_bajo` que contienen al menos
    una semilla segura (`mapa_probabilidad >= umbral_alto`). Esto une tramos cortados de un mismo
    miotubo sin activar puntos aislados de baja probabilidad.
    """
    if umbral_bajo is None:
        umbral_bajo = max(0.15, float(umbral_alto) * FACTOR_UMBRAL_BAJO_HISTERESIS)
    umbral_bajo = min(float(umbral_bajo), float(umbral_alto))

    mascara_semillas = mapa_probabilidad >= umbral_alto
    mascara_debiles = mapa_probabilidad >= umbral_bajo

    if mascara_borde_pozo is not None:
        borde = mascara_borde_pozo.astype(bool)
        if borde.shape != mapa_probabilidad.shape:
            borde = (
                cv2.resize(
                    borde.astype(np.uint8),
                    (mapa_probabilidad.shape[1], mapa_probabilidad.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        mascara_semillas = mascara_semillas & (~borde)
        mascara_debiles = mascara_debiles & (~borde)

    if not np.any(mascara_semillas):
        return np.zeros(mapa_probabilidad.shape, dtype=np.uint8)

    cantidad_comp, mapa_etiquetas = cv2.connectedComponents(
        mascara_debiles.astype(np.uint8),
        connectivity=8,
    )
    if cantidad_comp <= 1:
        return np.zeros(mapa_probabilidad.shape, dtype=np.uint8)

    # Identificar qué componentes conectados de la máscara débil tocan alguna semilla segura.
    etiquetas_con_semilla = np.unique(mapa_etiquetas[mascara_semillas])
    etiquetas_validas = etiquetas_con_semilla[etiquetas_con_semilla > 0]
    mascara_histeresis = np.isin(mapa_etiquetas, etiquetas_validas).astype(np.uint8)
    return mascara_histeresis


def reconstruir_hibrido_unet_y_linea_base(
    mascara_semillas_unet: np.ndarray,
    mascara_caminos_linea_base: np.ndarray,
    mascara_borde_pozo: np.ndarray | None = None,
    fraccion_cierre_puente: float = 0.005,
) -> np.ndarray:
    """Combina lo mejor de U-Net (cero ruido) y la línea base clásica (caminos continuos).

    Aplica reconstrucción morfológica guiada por semillas:
    - `mascara_semillas_unet` actúa como marcador seguro de dónde SÍ hay miotubos reales.
    - `mascara_caminos_linea_base | mascara_semillas_unet` aporta los caminos oscuros continuos
      alrededor de las lagunas (incluyendo uniones y tramos que la U-Net corta por el sesgo de
      etiquetas parciales).
    - Solo se conservan los caminos conectados que tocan al menos una semilla de la U-Net,
      descartando automáticamente manchas, burbujas y falsos positivos aislados de la línea base.
    """
    semillas = (mascara_semillas_unet > 0).astype(np.uint8)
    caminos = (mascara_caminos_linea_base > 0).astype(np.uint8)
    alto, ancho = semillas.shape

    if caminos.shape != (alto, ancho):
        caminos = cv2.resize(caminos, (ancho, alto), interpolation=cv2.INTER_NEAREST)

    borde_bool: np.ndarray | None = None
    if mascara_borde_pozo is not None:
        borde_bool = mascara_borde_pozo.astype(bool)
        if borde_bool.shape != (alto, ancho):
            borde_bool = (
                cv2.resize(borde_bool.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST) > 0
            )
        semillas[borde_bool] = 0
        caminos[borde_bool] = 0

    if not np.any(semillas):
        return np.zeros((alto, ancho), dtype=np.uint8)

    # Unir ambas máscaras y aplicar un cierre muy suave para conectar brechas mínimas de 2-5 px
    # entre la detección de U-Net y el camino continuo de la línea base.
    union_candidata = np.maximum(semillas, caminos)
    lado_menor = min(alto, ancho)
    tamano_puente = max(3, int(round(lado_menor * fraccion_cierre_puente)) | 1)
    kernel_puente = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamano_puente, tamano_puente))
    union_conectada = cv2.morphologyEx(union_candidata, cv2.MORPH_CLOSE, kernel_puente)
    if borde_bool is not None:
        union_conectada[borde_bool] = 0

    cantidad_comp, mapa_etiquetas = cv2.connectedComponents(union_conectada, connectivity=8)
    if cantidad_comp <= 1:
        return np.zeros((alto, ancho), dtype=np.uint8)

    # Conservar ÚNICAMENTE los componentes conectados que tocan alguna semilla de la U-Net.
    etiquetas_confirmadas = np.unique(mapa_etiquetas[semillas > 0])
    etiquetas_confirmadas = etiquetas_confirmadas[etiquetas_confirmadas > 0]
    mascara_hibrida = np.isin(mapa_etiquetas, etiquetas_confirmadas).astype(np.uint8)

    if borde_bool is not None:
        mascara_hibrida[borde_bool] = 0

    return mascara_hibrida


def esqueletizar_zhang_suen(mascara_binaria: np.ndarray, max_iteraciones: int = 80) -> np.ndarray:
    """Adelgaza una máscara binaria a un esqueleto de 1 píxel usando el algoritmo Zhang-Suen.

    Implementación vectorizada en NumPy puro (no requiere scikit-image).
    """
    imagen = (mascara_binaria > 0).astype(np.uint8)
    if not np.any(imagen):
        return imagen

    # Agregar 1 píxel de borde cero para evaluar los 8 vecinos sin desbordar índices.
    img = np.pad(imagen, 1, mode="constant", constant_values=0)

    for _ in range(max_iteraciones):
        cambiado = False
        for paso in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            centro = img[1:-1, 1:-1]

            vecinos_activos = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transiciones_01 = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if paso == 0:
                cond_borde = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond_borde = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            eliminar = (
                (centro == 1)
                & (vecinos_activos >= 2)
                & (vecinos_activos <= 6)
                & (transiciones_01 == 1)
                & cond_borde
            )
            if np.any(eliminar):
                img[1:-1, 1:-1][eliminar] = 0
                cambiado = True
        if not cambiado:
            break

    return img[1:-1, 1:-1]


def _rellenar_huecos_internos_pequenos(
    mascara_binaria: np.ndarray,
    fraccion_area_max_hueco: float = 0.012,
    fraccion_radio_max_hueco: float = 0.032,
) -> np.ndarray:
    """Rellena huecos encerrados dentro de miotubos gruesos sin rellenar lagos grandes.

    Un miotubo grueso suele tener bordes oscuros y centro gris claro, generando un hueco
    interno alargado que haría que el esqueleto se duplique en dos líneas paralelas (izq. y der.).
    Rellena cavidades cerradas que NO tocan los bordes de la foto cuando:
      - su área es pequeña (`<= fraccion_area_max_hueco`), O
      - son cavidades estrechas (radio máximo interior `<= fraccion_radio_max_hueco * lado_menor`,
        típico del interior hueco de un miotubo, mientras que los lagos reales son mucho más anchos).
    """
    mascara_rellena = (mascara_binaria > 0).astype(np.uint8)
    alto, ancho = mascara_rellena.shape
    lado_menor = min(alto, ancho)
    area_max_hueco = max(20, int(round(fraccion_area_max_hueco * alto * ancho)))
    radio_max_hueco = max(4.0, float(fraccion_radio_max_hueco * lado_menor))

    fondo = (mascara_rellena == 0).astype(np.uint8)
    cant_bg, etiq_bg, stats_bg, _ = cv2.connectedComponentsWithStats(fondo, connectivity=4)
    if cant_bg <= 1:
        return mascara_rellena

    dist_fondo = cv2.distanceTransform(fondo, cv2.DIST_L2, 3)

    for id_bg in range(1, cant_bg):
        x0 = int(stats_bg[id_bg, cv2.CC_STAT_LEFT])
        y0 = int(stats_bg[id_bg, cv2.CC_STAT_TOP])
        w0 = int(stats_bg[id_bg, cv2.CC_STAT_WIDTH])
        h0 = int(stats_bg[id_bg, cv2.CC_STAT_HEIGHT])
        toca_borde = (x0 == 0) or (y0 == 0) or (x0 + w0 >= ancho) or (y0 + h0 >= alto)
        if toca_borde:
            continue

        area = int(stats_bg[id_bg, cv2.CC_STAT_AREA])
        recorte_bg = etiq_bg[y0 : y0 + h0, x0 : x0 + w0] == id_bg
        radio_interno_max = float(dist_fondo[y0 : y0 + h0, x0 : x0 + w0][recorte_bg].max())

        if area <= area_max_hueco or radio_interno_max <= radio_max_hueco:
            mascara_rellena[y0 : y0 + h0, x0 : x0 + w0][recorte_bg] = 1

    return mascara_rellena


def _calcular_cruces_esqueleto(esqueleto: np.ndarray) -> np.ndarray:
    """Calcula el número de cruces de Rutovitz (transiciones 0->1 en el anillo de 8 vecinos).

    A diferencia de contar simplemente `vecinos >= 3`, las curvas o escalones diagonales
    tienen exactamente 2 transiciones (no generan falsas uniones en medio de un miotubo curvo):
      - cruces == 1: extremo libre de un miotubo.
      - cruces == 2: punto intermedio normal (recto o diagonal).
      - cruces >= 3: verdadera bifurcación / unión en 'Y' o cruce.
    """
    skel = (esqueleto > 0).astype(np.uint8)
    img = np.pad(skel, 1, mode="constant", constant_values=0)
    p2 = img[:-2, 1:-1]
    p3 = img[:-2, 2:]
    p4 = img[1:-1, 2:]
    p5 = img[2:, 2:]
    p6 = img[2:, 1:-1]
    p7 = img[2:, :-2]
    p8 = img[1:-1, :-2]
    p9 = img[:-2, :-2]

    transiciones = (
        ((p2 == 0) & (p3 == 1)).astype(np.uint8)
        + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
        + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
        + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
        + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
        + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
        + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
        + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
    )
    return transiciones * skel


def _podar_espuelas_cortas(
    esqueleto: np.ndarray,
    longitud_max_espuela_px: int,
    max_rondas: int = 8,
) -> np.ndarray:
    """Elimina espuelas cortas causadas por ondulaciones del borde antes de cortar uniones.

    Evita que una pequeña protuberancia en un miotubo recto cree una falsa unión en 'T'
    que partiría un solo miotubo en dos segmentos numerados.
    """
    skel = (esqueleto > 0).astype(np.uint8)

    kernel_cruz = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    kernel_3x3 = np.ones((3, 3), dtype=np.uint8)

    for _ in range(max_rondas):
        if not np.any(skel):
            break
        cruces = _calcular_cruces_esqueleto(skel)
        nodos_union = (skel == 1) & (cruces >= 3)
        extremos = (skel == 1) & (cruces == 1)
        if not np.any(nodos_union) or not np.any(extremos):
            break

        # En vecindad 8, quitar solo el píxel central deja conectadas en diagonal las ramas
        # de una unión en 'T'; quitar una cruz 3x3 alrededor del nodo sí las separa limpiamente.
        zona_corte = cv2.dilate(nodos_union.astype(np.uint8), kernel_cruz) > 0
        sin_uniones = np.where(zona_corte, 0, skel).astype(np.uint8)
        cant_seg, etiq_seg, stats_seg, _ = cv2.connectedComponentsWithStats(sin_uniones, connectivity=8)

        zona_adyacente = cv2.dilate(zona_corte.astype(np.uint8), kernel_3x3) > 0
        etiquetas_con_extremo = set(np.unique(etiq_seg[extremos])) - {0}
        etiquetas_junto_a_union = set(np.unique(etiq_seg[zona_adyacente])) - {0}
        candidatas_espuela = etiquetas_con_extremo & etiquetas_junto_a_union

        se_podo = False
        for id_seg in candidatas_espuela:
            longitud_seg = int(stats_seg[id_seg, cv2.CC_STAT_AREA])
            if longitud_seg < longitud_max_espuela_px:
                mascara_seg = (etiq_seg == id_seg).astype(np.uint8)
                # Borrar la espuela y el píxel puente que la unía al nodo (sin borrar el nodo).
                puente = (cv2.dilate(mascara_seg, kernel_3x3) > 0) & zona_corte & (~nodos_union)
                skel[(mascara_seg > 0) | puente] = 0
                se_podo = True

        if not se_podo:
            break
        skel = esqueletizar_zhang_suen(skel, max_iteraciones=5)

    return skel


def contar_ramas_esqueleto(
    mascara_limpia: np.ndarray,
    ancho_esqueleto: int = 512,
    longitud_minima_rama_px: int = 20,
) -> tuple[int, list[tuple[int, int]]]:
    """Estima cuántos tramos de miotubo componen una red separando solo uniones reales en 'Y'.

    Pasos:
    1. Rellena huecos internos pequeños/medianos dentro de miotubos gruesos (evita líneas dobles).
    2. Suaviza ligeramente el contorno antes de esqueletizar (reduce protuberancias falsas).
    3. Extrae el esqueleto de 1 píxel (Zhang-Suen) y poda espuelas laterales cortas para que
       las ondulaciones del borde no partan un miotubo recto en dos.
    4. Corta únicamente en las uniones reales que sobreviven tras la poda y cuenta ramas largas.

    Retorna:
        (cantidad_ramas, lista_de_centros_xy_en_resolucion_original)
    """
    mascara_u8 = (mascara_limpia > 0).astype(np.uint8)
    alto_orig, ancho_orig = mascara_u8.shape
    if not np.any(mascara_u8):
        return 0, []

    escala = min(1.0, float(ancho_esqueleto) / max(ancho_orig, 1))
    ancho_trabajo = max(32, int(round(ancho_orig * escala)))
    alto_trabajo = max(32, int(round(alto_orig * escala)))

    if escala < 1.0:
        mascara_red = cv2.resize(mascara_u8, (ancho_trabajo, alto_trabajo), interpolation=cv2.INTER_NEAREST)
    else:
        mascara_red = mascara_u8.copy()

    # 1. Rellenar huecos internos de miotubos gruesos (sin rellenar lagos grandes).
    mascara_solida = _rellenar_huecos_internos_pequenos(mascara_red)

    # 2. Suavizado morfológico leve para alisar bordes ondulados antes de esqueletizar.
    kernel_suave = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mascara_solida = cv2.morphologyEx(mascara_solida, cv2.MORPH_CLOSE, kernel_suave)

    # 3. Esqueleto de 1 píxel + poda topológica de espuelas laterales cortas.
    esqueleto = esqueletizar_zhang_suen(mascara_solida)
    if not np.any(esqueleto):
        return 0, []

    largo_min = max(6, int(round(longitud_minima_rama_px * (ancho_trabajo / 512.0))))
    largo_max_espuela = max(int(round(largo_min * 1.4)), 18)
    esqueleto = _podar_espuelas_cortas(esqueleto, longitud_max_espuela_px=largo_max_espuela)
    if not np.any(esqueleto):
        return 0, []

    # 4. Identificar uniones reales restantes (cruces de Rutovitz >= 3 tras la poda).
    cruces = _calcular_cruces_esqueleto(esqueleto)
    nodos_union = ((esqueleto == 1) & (cruces >= 3)).astype(np.uint8)

    if np.any(nodos_union):
        kernel_corte = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        zona_corte = cv2.dilate(nodos_union, kernel_corte, iterations=1)
        ramas_separadas = np.where(zona_corte > 0, 0, esqueleto).astype(np.uint8)
    else:
        ramas_separadas = esqueleto

    cant_ramas, etiq_ramas, stats_ramas, _ = cv2.connectedComponentsWithStats(ramas_separadas, connectivity=8)

    factor_x = ancho_orig / max(ancho_trabajo, 1)
    factor_y = alto_orig / max(alto_trabajo, 1)

    centros_ramas: list[tuple[int, int]] = []
    regiones_cubiertas_por_ramas: set[int] = set()
    _, mapa_regiones_red, _, centroides_reg_red = cv2.connectedComponentsWithStats(mascara_solida, connectivity=8)

    for id_rama in range(1, cant_ramas):
        longitud = int(stats_ramas[id_rama, cv2.CC_STAT_AREA])
        if longitud < largo_min:
            continue
        ys, xs = np.where(etiq_ramas == id_rama)
        indice_medio = len(xs) // 2
        cx_red, cy_red = int(xs[indice_medio]), int(ys[indice_medio])
        reg_id = int(mapa_regiones_red[cy_red, cx_red])
        if reg_id > 0:
            regiones_cubiertas_por_ramas.add(reg_id)
        centros_ramas.append((int(round(cx_red * factor_x)), int(round(cy_red * factor_y))))

    # Garantizar que cualquier región válida de miotubo sin rama larga cuente al menos 1.
    total_regiones_red = int(mapa_regiones_red.max())
    for reg_id in range(1, total_regiones_red + 1):
        if reg_id not in regiones_cubiertas_por_ramas:
            cx = int(round(float(centroides_reg_red[reg_id][0]) * factor_x))
            cy = int(round(float(centroides_reg_red[reg_id][1]) * factor_y))
            centros_ramas.append((cx, cy))

    return len(centros_ramas), centros_ramas


def contar_miotubos_aproximado(
    mascara_predicha: np.ndarray,
    mascara_borde_pozo: np.ndarray | None = None,
    fraccion_area_minima: float = FRACCION_AREA_MINIMA_MIOTUBO,
    aplicar_cierre_suave: bool = True,
    filtrar_por_forma: bool = True,
    elongacion_minima: float = ELONGACION_MINIMA_MIOTUBO,
    fraccion_largo_minimo: float = FRACCION_LARGO_MINIMO_MIOTUBO,
    fraccion_area_cruce_exento: float = FRACCION_AREA_CRUCE_EXENTO,
    usar_conteo_esqueleto: bool = True,
) -> ResultadoConteoMiotubos:
    """Filtra puntos/manchas que no son miotubos y cuenta aproximadamente cuántos miotubos hay.

    Pasos:
    1. Suprime cualquier píxel positivo sobre `mascara_borde_pozo`.
    2. Aplica cierre morfológico suave opcional para evitar contar cortes diminutos como dos objetos.
    3. Separa regiones conectadas y descarta:
       - Regiones más pequeñas que `fraccion_area_minima` del área total.
       - Si `filtrar_por_forma=True`: regiones compactas/redondas (elongación < `elongacion_minima`)
         o demasiado cortas (`largo < fraccion_largo_minimo * lado_menor`), salvo que sean regiones
         muy grandes (>= `fraccion_area_cruce_exento`) que suelen ser cruces de varios miotubos.
    4. Devuelve el conteo aproximado, la máscara limpia y los centros para resaltado visual.
    """
    mascara_binaria = (mascara_predicha > 0).astype(np.uint8)
    alto, ancho = mascara_binaria.shape
    area_total_imagen = alto * ancho
    lado_menor = min(alto, ancho)

    borde_ajustado: np.ndarray | None = None
    if mascara_borde_pozo is not None:
        if mascara_borde_pozo.shape != mascara_binaria.shape:
            borde_ajustado = cv2.resize(
                mascara_borde_pozo.astype(np.uint8),
                (ancho, alto),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            borde_ajustado = mascara_borde_pozo.astype(bool)
        mascara_binaria[borde_ajustado] = 0

    if aplicar_cierre_suave and np.any(mascara_binaria):
        tamano_kernel = max(3, int(round(lado_menor * TAMANO_CIERRE_CONTEO_RELATIVO)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamano_kernel, tamano_kernel))
        mascara_procesada = cv2.morphologyEx(mascara_binaria, cv2.MORPH_CLOSE, kernel)
        if borde_ajustado is not None:
            mascara_procesada[borde_ajustado] = 0
    else:
        mascara_procesada = mascara_binaria

    cantidad_componentes, etiquetas_crudas, estadisticas, centroides = cv2.connectedComponentsWithStats(
        mascara_procesada,
        connectivity=8,
    )

    area_minima_pixeles = max(10, int(round(fraccion_area_minima * area_total_imagen)))
    area_cruce_exento = max(area_minima_pixeles * 2, int(round(fraccion_area_cruce_exento * area_total_imagen)))
    largo_minimo_pixeles = max(8.0, float(fraccion_largo_minimo * lado_menor))

    mascara_limpia = np.zeros((alto, ancho), dtype=np.uint8)
    mapa_etiquetas_limpio = np.zeros((alto, ancho), dtype=np.int32)
    centros_validos: list[tuple[int, int]] = []
    nuevo_id = 0
    descartadas = 0

    for id_componente in range(1, cantidad_componentes):
        area = int(estadisticas[id_componente, cv2.CC_STAT_AREA])
        if area < area_minima_pixeles:
            descartadas += 1
            continue

        if filtrar_por_forma and area < area_cruce_exento:
            # Calcular el rectángulo rotado mínimo sobre el contorno (mucho más rápido que np.where).
            x0 = int(estadisticas[id_componente, cv2.CC_STAT_LEFT])
            y0 = int(estadisticas[id_componente, cv2.CC_STAT_TOP])
            w0 = int(estadisticas[id_componente, cv2.CC_STAT_WIDTH])
            h0 = int(estadisticas[id_componente, cv2.CC_STAT_HEIGHT])
            recorte = (etiquetas_crudas[y0 : y0 + h0, x0 : x0 + w0] == id_componente).astype(np.uint8)
            contornos, _ = cv2.findContours(recorte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contornos:
                descartadas += 1
                continue
            contorno_principal = max(contornos, key=cv2.contourArea)
            (_, _), (ancho_rect, alto_rect), _ = cv2.minAreaRect(contorno_principal)
            largo_rect = float(max(ancho_rect, alto_rect))
            grosor_rect = float(max(min(ancho_rect, alto_rect), 1.0))
            elongacion = largo_rect / grosor_rect

            if elongacion < elongacion_minima or largo_rect < largo_minimo_pixeles:
                descartadas += 1
                continue

        nuevo_id += 1
        region = etiquetas_crudas == id_componente
        mascara_limpia[region] = 1
        mapa_etiquetas_limpio[region] = nuevo_id
        centro_x = int(round(float(centroides[id_componente][0])))
        centro_y = int(round(float(centroides[id_componente][1])))
        centros_validos.append((centro_x, centro_y))

    conteo_ramas = nuevo_id
    centros_finales = centros_validos
    if usar_conteo_esqueleto and nuevo_id > 0:
        conteo_ramas, centros_ramas = contar_ramas_esqueleto(mascara_limpia)
        if conteo_ramas > 0:
            centros_finales = centros_ramas

    return ResultadoConteoMiotubos(
        conteo_aproximado=conteo_ramas if usar_conteo_esqueleto else nuevo_id,
        mascara_miotubos_limpia=mascara_limpia,
        mapa_etiquetas=mapa_etiquetas_limpio,
        centros_miotubos=centros_finales,
        porcentaje_cobertura=round(float(mascara_limpia.mean() * 100.0), 4),
        regiones_descartadas_ruido=descartadas,
        conteo_regiones_conectadas=nuevo_id,
        conteo_ramas_esqueleto=conteo_ramas,
        uso_conteo_esqueleto=usar_conteo_esqueleto,
    )
