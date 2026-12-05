"""Generación de imágenes ordenadas, paneles comparativos, curvas y reporte HTML interactivo.

Produce una carpeta limpia y ordenada donde cada imagen tiene el mismo prefijo numérico
(001_, 002_, ...) en todas las subcarpetas para comparar fácilmente:
  - 01_original/
  - 02_filtrada_otsu/
  - 03_borde_pozo_otsu/
  - 04_resaltado_baseline/   (cuando se evalúa línea base)
  - 05_resaltado_unet/       (miotubos resaltados + contornos + numeración + conteo aproximado)
  - 06_panel_comparativo/    (todas las vistas juntas lado a lado con títulos claros)
  - 07_detalle_filtro_otsu/  (proceso de 6 pasos del filtro de Otsu + dilatación)
  - resumen_conteos.csv
  - reporte_visual.html      (visor interactivo ordenable y filtrable en el navegador)
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

import cv2

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_miotubos")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from miotubos.conteo import ResultadoConteoMiotubos
from miotubos.preprocesamiento import (
    ResultadoFiltroBordePozo,
    convertir_a_8bits,
    normalizar_percentiles_sin_filtro,
)
from miotubos.utilidades import guardar_csv


def _redimensionar_rgb(imagen_rgb: np.ndarray, ancho_vista: int, alto_vista: int) -> np.ndarray:
    """Redimensiona una imagen RGB conservando nitidez para paneles comparativos."""
    if imagen_rgb.shape[1] == ancho_vista and imagen_rgb.shape[0] == alto_vista:
        return imagen_rgb
    return cv2.resize(imagen_rgb, (ancho_vista, alto_vista), interpolation=cv2.INTER_AREA)


def _gris_a_rgb(imagen_gris: np.ndarray) -> np.ndarray:
    """Convierte una imagen 2D en escala de grises (uint8) a RGB de 3 canales."""
    gris_8bits = convertir_a_8bits(imagen_gris)
    return cv2.cvtColor(gris_8bits, cv2.COLOR_GRAY2RGB)


def crear_superposicion_resaltada(
    imagen_base_gris: np.ndarray,
    mascara_binaria: np.ndarray,
    color_relleno_rgb: tuple[int, int, int] = (0, 230, 180),
    color_contorno_rgb: tuple[int, int, int] = (0, 255, 220),
    opacidad_relleno: float = 0.38,
    mascara_borde_pozo: np.ndarray | None = None,
    centros_numerados: list[tuple[int, int]] | None = None,
    grosor_contorno: int = 2,
) -> np.ndarray:
    """Dibuja los miotubos resaltados sobre la imagen con relleno semitransparente y contornos."""
    base_rgb = _gris_a_rgb(imagen_base_gris).astype(np.float32)
    alto, ancho = base_rgb.shape[:2]

    mascara_bool = mascara_binaria.astype(bool)
    if mascara_bool.shape != (alto, ancho):
        mascara_bool = (
            cv2.resize(mascara_bool.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST) > 0
        )

    # Si hay borde del pozo detectado, pintarlo tenuemente en rojo para dar contexto.
    if mascara_borde_pozo is not None:
        borde_bool = mascara_borde_pozo.astype(bool)
        if borde_bool.shape != (alto, ancho):
            borde_bool = (
                cv2.resize(borde_bool.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST) > 0
            )
        if np.any(borde_bool):
            color_borde = np.array([220.0, 50.0, 50.0], dtype=np.float32)
            base_rgb[borde_bool] = base_rgb[borde_bool] * 0.55 + color_borde * 0.45

    # Relleno semitransparente sobre los miotubos detectados.
    if np.any(mascara_bool):
        color_arr = np.array(color_relleno_rgb, dtype=np.float32)
        base_rgb[mascara_bool] = (
            base_rgb[mascara_bool] * (1.0 - opacidad_relleno) + color_arr * opacidad_relleno
        )

    resultado = np.clip(base_rgb, 0, 255).astype(np.uint8)

    # Contornos exteriores bien visibles alrededor de cada miotubo.
    if np.any(mascara_bool):
        contornos, _ = cv2.findContours(
            mascara_bool.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(resultado, contornos, -1, color_contorno_rgb, thickness=grosor_contorno)

    # Numeración opcional (#1, #2, ...) en el centro de cada miotubo contado.
    if centros_numerados:
        escala_fuente = max(0.45, min(ancho, alto) / 900.0)
        grosor_texto = max(1, int(round(escala_fuente * 2)))
        for numero, (cx, cy) in enumerate(centros_numerados, start=1):
            etiqueta = str(numero)
            # Sombra negra para que el número siempre sea legible sobre cualquier fondo.
            cv2.putText(
                resultado,
                etiqueta,
                (cx - 6, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_fuente,
                (0, 0, 0),
                grosor_texto + 2,
                cv2.LINE_AA,
            )
            cv2.putText(
                resultado,
                etiqueta,
                (cx - 6, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_fuente,
                (255, 255, 90),
                grosor_texto,
                cv2.LINE_AA,
            )

    return resultado


def crear_mapa_calor_probabilidad(mapa_probabilidad: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    """Convierte un mapa de probabilidad [0, 1] a un mapa de calor RGB legible (Turbo/Inferno)."""
    prob_uint8 = np.round(np.clip(mapa_probabilidad, 0.0, 1.0) * 255.0).astype(np.uint8)
    prob_red = cv2.resize(prob_uint8, (ancho, alto), interpolation=cv2.INTER_LINEAR)
    mapa_bgr = cv2.applyColorMap(prob_red, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(mapa_bgr, cv2.COLOR_BGR2RGB)


def _agregar_encabezado_panel(
    imagen_rgb: np.ndarray,
    titulo: str,
    color_fondo: tuple[int, int, int] = (24, 28, 36),
    color_texto: tuple[int, int, int] = (240, 244, 248),
) -> np.ndarray:
    """Coloca una barra superior limpia con un título legible sobre cada celda del panel."""
    alto_barra = 34
    ancho = imagen_rgb.shape[1]
    barra = np.full((alto_barra, ancho, 3), color_fondo, dtype=np.uint8)
    cv2.putText(
        barra,
        titulo,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color_texto,
        1,
        cv2.LINE_AA,
    )
    return np.vstack([barra, imagen_rgb])


def _guardar_rgb(ruta_destino: Path, imagen_rgb: np.ndarray, calidad_jpg: int = 92) -> None:
    """Guarda una imagen RGB en disco (convirtiendo internamente a BGR para OpenCV)."""
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    imagen_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)
    if ruta_destino.suffix.lower() in {".jpg", ".jpeg"}:
        cv2.imwrite(str(ruta_destino), imagen_bgr, [cv2.IMWRITE_JPEG_QUALITY, calidad_jpg])
    else:
        cv2.imwrite(str(ruta_destino), imagen_bgr)


def guardar_panel_detalle_otsu(
    ruta_destino: Path,
    nombre_archivo: str,
    imagen_original: np.ndarray,
    resultado_filtro: ResultadoFiltroBordePozo,
    mascara_miotubos_unet: np.ndarray | None = None,
) -> None:
    """Genera una figura de 6 pasos que ilustra el efecto del filtro Otsu + dilatación.

    Reproduce y mejora la Figura 4 del reporte:
      1. Imagen original
      2. Histograma de intensidades con umbral de Otsu y tope 0.25 * p99
      3. Píxeles oscuros candidatos (umbral crudo)
      4. Máscara final del borde del pozo (rojo) frente a miotubos detectados (verde)
      5. Normalización SIN filtro de borde
      6. Normalización CON filtro de borde (Otsu + dilatación)
    """
    imagen_8bits = convertir_a_8bits(imagen_original)
    norm_sin_filtro = normalizar_percentiles_sin_filtro(imagen_8bits)

    fig, ejes = plt.subplots(2, 3, figsize=(15, 9), dpi=130)
    fig.suptitle(
        f"Proceso del filtro de borde del pozo (Otsu + dilatación) — {nombre_archivo}",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Original
    ejes[0, 0].imshow(imagen_8bits, cmap="gray", vmin=0, vmax=255)
    ejes[0, 0].set_title("1. Imagen original (8 bits)")
    ejes[0, 0].axis("off")

    # 2. Histograma + umbrales
    ejes[0, 1].hist(imagen_8bits.ravel(), bins=64, range=(0, 255), color="#4c78a8", alpha=0.85)
    ejes[0, 1].axvline(
        resultado_filtro.umbral_otsu,
        color="#f58518",
        linestyle="--",
        linewidth=1.8,
        label=f"Otsu puro ({resultado_filtro.umbral_otsu:.1f})",
    )
    ejes[0, 1].axvline(
        resultado_filtro.umbral_acotado,
        color="#e45756",
        linestyle=":",
        linewidth=1.8,
        label=f"Tope 0.25*p99 ({resultado_filtro.umbral_acotado:.1f})",
    )
    ejes[0, 1].axvline(
        resultado_filtro.umbral_aplicado,
        color="#111111",
        linestyle="-",
        linewidth=2.0,
        label=f"Umbral aplicado ({resultado_filtro.umbral_aplicado:.1f})",
    )
    ejes[0, 1].axvspan(0, resultado_filtro.umbral_aplicado, color="#e45756", alpha=0.14)
    ejes[0, 1].set_title("2. Histograma y umbral Otsu acotado")
    ejes[0, 1].set_xlabel("Intensidad (0=negro, 255=blanco)")
    ejes[0, 1].set_ylabel("Cantidad de píxeles")
    ejes[0, 1].legend(fontsize=8, loc="upper left")

    # 3. Píxeles oscuros candidatos
    ejes[0, 2].imshow(resultado_filtro.mascara_oscuros_cruda, cmap="gray")
    ejes[0, 2].set_title("3. Píxeles oscuros candidatos (crudo)")
    ejes[0, 2].axis("off")

    # 4. Máscara final del borde (rojo) + miotubos (verde)
    superposicion = _gris_a_rgb(imagen_8bits).astype(np.float32)
    borde = resultado_filtro.mascara_borde_pozo
    if np.any(borde):
        superposicion[borde] = superposicion[borde] * 0.35 + np.array([235, 45, 45]) * 0.65
    if mascara_miotubos_unet is not None:
        miot = mascara_miotubos_unet.astype(bool)
        if miot.shape != borde.shape:
            miot = (
                cv2.resize(miot.astype(np.uint8), (borde.shape[1], borde.shape[0]), interpolation=cv2.INTER_NEAREST)
                > 0
            )
        if np.any(miot):
            superposicion[miot] = superposicion[miot] * 0.4 + np.array([30, 225, 130]) * 0.6
    ejes[1, 0].imshow(np.clip(superposicion, 0, 255).astype(np.uint8))
    ejes[1, 0].set_title(
        f"4. Borde dilatado ({resultado_filtro.porcentaje_borde_pozo:.1f}%) rojo + miotubos verde"
    )
    ejes[1, 0].axis("off")

    # 5. Normalización sin filtro
    ejes[1, 1].imshow(norm_sin_filtro, cmap="gray", vmin=0.0, vmax=1.0)
    ejes[1, 1].set_title("5. Normalización SIN filtro de borde")
    ejes[1, 1].axis("off")

    # 6. Normalización con filtro Otsu + dilatación
    ejes[1, 2].imshow(resultado_filtro.imagen_filtrada_float, cmap="gray", vmin=0.0, vmax=1.0)
    ejes[1, 2].set_title("6. Normalización CON filtro Otsu + dilatación")
    ejes[1, 2].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_destino, dpi=130)
    plt.close(fig)


def guardar_curvas_entrenamiento(historial: list[dict[str, Any]], ruta_destino: Path) -> None:
    """Genera y guarda la gráfica de pérdida de entrenamiento y métricas de validación por época."""
    if not historial:
        return

    epocas = [fila["epoca"] for fila in historial]
    perdidas = [fila["perdida_entrenamiento"] for fila in historial]
    dice_macro = [fila["val_dice_macro_con_miotubos"] for fila in historial]
    dice_micro = [fila["val_dice_micro"] for fila in historial]
    recall_micro = [fila["val_recall_micro"] for fila in historial]

    indice_mejor = int(np.argmax(dice_macro))
    mejor_epoca = epocas[indice_mejor]
    mejor_dice = dice_macro[indice_mejor]

    fig, (eje_perdida, eje_metricas) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=130)
    fig.suptitle("Curvas de entrenamiento y validación — U-Net Miotubos", fontsize=13, fontweight="bold")

    eje_perdida.plot(epocas, perdidas, marker="o", markersize=3.5, color="#2563eb", linewidth=2)
    eje_perdida.axvline(mejor_epoca, color="#16a34a", linestyle="--", label=f"Mejor época ({mejor_epoca})")
    eje_perdida.set_title("Pérdida de entrenamiento (BCE + Dice)")
    eje_perdida.set_xlabel("Época")
    eje_perdida.set_ylabel("Pérdida")
    eje_perdida.grid(alpha=0.25)
    eje_perdida.legend()

    eje_metricas.plot(epocas, dice_macro, marker="o", markersize=3.5, color="#16a34a", linewidth=2, label="Val Dice (con miotubos)")
    eje_metricas.plot(epocas, dice_micro, marker="s", markersize=3, color="#9333ea", linewidth=1.8, label="Val Dice micro")
    eje_metricas.plot(epocas, recall_micro, linestyle="--", color="#ea580c", linewidth=1.6, label="Val Recall micro")
    eje_metricas.axvline(mejor_epoca, color="#16a34a", linestyle=":", alpha=0.8)
    eje_metricas.scatter([mejor_epoca], [mejor_dice], color="#16a34a", s=70, zorder=5)
    eje_metricas.set_title(f"Métricas en validación (mejor Dice={mejor_dice:.3f})")
    eje_metricas.set_xlabel("Época")
    eje_metricas.set_ylabel("Puntaje (0 a 1)")
    eje_metricas.set_ylim(0, 1.02)
    eje_metricas.grid(alpha=0.25)
    eje_metricas.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_destino, dpi=130)
    plt.close(fig)


def guardar_comparacion_imagen_ordenada(
    indice_orden: int,
    carpeta_comparaciones: Path,
    nombre_archivo: str,
    imagen_original: np.ndarray,
    resultado_filtro: ResultadoFiltroBordePozo,
    mapa_probabilidad_unet: np.ndarray,
    resultado_conteo_unet: ResultadoConteoMiotubos,
    resultado_conteo_baseline: ResultadoConteoMiotubos | None = None,
    mascara_real: np.ndarray | None = None,
    conteo_anotaciones_reales: int | None = None,
    metricas_unet_imagen: dict[str, float] | None = None,
    metricas_baseline_imagen: dict[str, float] | None = None,
    placa: str = "",
    pozo: str = "",
    uso_labelme: bool = False,
    nombre_metodo_principal: str = "U-Net",
    ancho_vista: int = 640,
    alto_vista: int = 480,
) -> dict[str, Any]:
    """Guarda todas las versiones ordenadas de una imagen y construye su panel comparativo.

    Todas las carpetas reciben exactamente el mismo nombre prefijado (`001_<nombre>`),
    para que al abrir cualquier carpeta el orden coincida uno a uno.
    """
    nombre_limpio = Path(nombre_archivo).stem
    prefijo = f"{indice_orden:03d}_{nombre_limpio}"

    # 1. Imagen original en RGB redimensionada para visualización clara.
    original_rgb = _redimensionar_rgb(_gris_a_rgb(imagen_original), ancho_vista, alto_vista)

    # 2. Imagen filtrada con Otsu + dilatación y normalizada en región válida.
    filtrada_rgb = _redimensionar_rgb(
        _gris_a_rgb(resultado_filtro.imagen_filtrada_uint8), ancho_vista, alto_vista
    )

    # 3. Visualización del borde del pozo detectado (rojo sobre original).
    borde_rgb = crear_superposicion_resaltada(
        imagen_base_gris=cv2.resize(convertir_a_8bits(imagen_original), (ancho_vista, alto_vista), interpolation=cv2.INTER_AREA),
        mascara_binaria=resultado_filtro.mascara_borde_pozo,
        color_relleno_rgb=(235, 50, 50),
        color_contorno_rgb=(255, 90, 90),
        opacidad_relleno=0.48,
        grosor_contorno=2,
    )

    # Reescalar centros de miotubos U-Net al tamaño de vista para dibujar números nítidos.
    alto_orig, ancho_orig = resultado_conteo_unet.mascara_miotubos_limpia.shape
    escala_x = ancho_vista / max(ancho_orig, 1)
    escala_y = alto_vista / max(alto_orig, 1)
    centros_unet_vista = [
        (int(round(cx * escala_x)), int(round(cy * escala_y)))
        for cx, cy in resultado_conteo_unet.centros_miotubos
    ]

    # 4. Miotubos resaltados por U-Net sobre la imagen filtrada + numeración aproximada.
    resaltado_unet_rgb = crear_superposicion_resaltada(
        imagen_base_gris=cv2.resize(resultado_filtro.imagen_filtrada_uint8, (ancho_vista, alto_vista), interpolation=cv2.INTER_AREA),
        mascara_binaria=resultado_conteo_unet.mascara_miotubos_limpia,
        color_relleno_rgb=(0, 220, 175),
        color_contorno_rgb=(0, 255, 225),
        opacidad_relleno=0.38,
        mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
        centros_numerados=centros_unet_vista,
        grosor_contorno=2,
    )

    # 5. Mapa de probabilidad de la U-Net.
    prob_rgb = crear_mapa_calor_probabilidad(mapa_probabilidad_unet, ancho_vista, alto_vista)

    # Guardar archivos individuales ordenados en sus subcarpetas.
    ruta_orig = f"01_original/{prefijo}.jpg"
    ruta_filt = f"02_filtrada_otsu/{prefijo}.jpg"
    ruta_borde = f"03_borde_pozo_otsu/{prefijo}.jpg"
    ruta_unet = f"05_resaltado_unet/{prefijo}.jpg"
    ruta_panel = f"06_panel_comparativo/{prefijo}.jpg"

    _guardar_rgb(carpeta_comparaciones / ruta_orig, original_rgb)
    _guardar_rgb(carpeta_comparaciones / ruta_filt, filtrada_rgb)
    _guardar_rgb(carpeta_comparaciones / ruta_borde, borde_rgb)
    _guardar_rgb(carpeta_comparaciones / ruta_unet, resaltado_unet_rgb)

    ruta_baseline: str | None = None
    resaltado_baseline_rgb: np.ndarray | None = None
    if resultado_conteo_baseline is not None:
        resaltado_baseline_rgb = crear_superposicion_resaltada(
            imagen_base_gris=cv2.resize(resultado_filtro.imagen_filtrada_uint8, (ancho_vista, alto_vista), interpolation=cv2.INTER_AREA),
            mascara_binaria=resultado_conteo_baseline.mascara_miotubos_limpia,
            color_relleno_rgb=(255, 145, 30),
            color_contorno_rgb=(255, 195, 60),
            opacidad_relleno=0.40,
            mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
            grosor_contorno=2,
        )
        ruta_baseline = f"04_resaltado_baseline/{prefijo}.jpg"
        _guardar_rgb(carpeta_comparaciones / ruta_baseline, resaltado_baseline_rgb)

    # 6. Construir el panel comparativo lado a lado (2x3 en evaluación, 2x2 en predicción).
    etiqueta_borde = (
        f"2. Filtro Otsu (borde: {resultado_filtro.porcentaje_borde_pozo:.1f}%)"
        if resultado_filtro.tiene_borde_pozo
        else "2. Filtrada Otsu (sin borde de pozo)"
    )
    celda_original = _agregar_encabezado_panel(original_rgb, "1. Imagen original")
    celda_filtrada = _agregar_encabezado_panel(
        borde_rgb if resultado_filtro.tiene_borde_pozo else filtrada_rgb,
        etiqueta_borde,
    )
    celda_prob = _agregar_encabezado_panel(prob_rgb, "Probabilidad U-Net (0=fondo, 1=miotubo)")
    celda_unet = _agregar_encabezado_panel(
        resaltado_unet_rgb,
        f"{nombre_metodo_principal} resaltado (~{resultado_conteo_unet.conteo_aproximado} miotubos)",
        color_fondo=(12, 54, 48),
    )

    if mascara_real is not None and resaltado_baseline_rgb is not None:
        resaltado_real_rgb = crear_superposicion_resaltada(
            imagen_base_gris=cv2.resize(resultado_filtro.imagen_filtrada_uint8, (ancho_vista, alto_vista), interpolation=cv2.INTER_AREA),
            mascara_binaria=mascara_real,
            color_relleno_rgb=(245, 70, 140),
            color_contorno_rgb=(255, 120, 180),
            opacidad_relleno=0.42,
            grosor_contorno=2,
        )
        texto_real = (
            f"3. Anotacion real ({conteo_anotaciones_reales} marcas)"
            if conteo_anotaciones_reales is not None
            else "3. Anotacion real"
        )
        celda_real = _agregar_encabezado_panel(resaltado_real_rgb, texto_real)
        celda_baseline = _agregar_encabezado_panel(
            resaltado_baseline_rgb,
            f"4. Linea base clasica (~{resultado_conteo_baseline.conteo_aproximado} miotubos)",
        )
        fila_superior = np.hstack([celda_original, celda_filtrada, celda_real])
        fila_inferior = np.hstack([celda_baseline, celda_prob, celda_unet])
        panel_completo = np.vstack([fila_superior, fila_inferior])
    else:
        fila_superior = np.hstack([celda_original, celda_filtrada])
        fila_inferior = np.hstack([celda_prob, celda_unet])
        panel_completo = np.vstack([fila_superior, fila_inferior])

    # Banda informativa superior del panel completo.
    ancho_panel = panel_completo.shape[1]
    banda_info = np.full((42, ancho_panel, 3), (15, 23, 42), dtype=np.uint8)
    resumen_linea = f"#{indice_orden:03d} | {nombre_archivo}"
    if placa or pozo:
        resumen_linea += f" | {placa} - Pozo {pozo}"
    if uso_labelme:
        resumen_linea += " | [LabelMe]"
    if metricas_unet_imagen is not None:
        resumen_linea += (
            f" | U-Net Dice={metricas_unet_imagen['dice']:.3f} Recall={metricas_unet_imagen['recall']:.3f}"
        )
    if metricas_baseline_imagen is not None:
        resumen_linea += f" | Baseline Dice={metricas_baseline_imagen['dice']:.3f}"
    cv2.putText(
        banda_info,
        resumen_linea,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    panel_final = np.vstack([banda_info, panel_completo])
    _guardar_rgb(carpeta_comparaciones / ruta_panel, panel_final, calidad_jpg=90)

    registro = {
        "orden": indice_orden,
        "archivo": nombre_archivo,
        "placa": placa,
        "pozo": pozo,
        "uso_labelme": uso_labelme,
        "tiene_borde_pozo": resultado_filtro.tiene_borde_pozo,
        "porcentaje_borde_pozo": round(resultado_filtro.porcentaje_borde_pozo, 3),
        "umbral_otsu_aplicado": round(resultado_filtro.umbral_aplicado, 2),
        "conteo_anotaciones_reales": conteo_anotaciones_reales,
        "conteo_baseline": resultado_conteo_baseline.conteo_aproximado if resultado_conteo_baseline else None,
        "conteo_unet": resultado_conteo_unet.conteo_aproximado,
        "conteo_regiones_conectadas": resultado_conteo_unet.conteo_regiones_conectadas,
        "conteo_ramas_esqueleto": resultado_conteo_unet.conteo_ramas_esqueleto,
        "cobertura_unet_porciento": resultado_conteo_unet.porcentaje_cobertura,
        "dice_unet": round(metricas_unet_imagen["dice"], 4) if metricas_unet_imagen else None,
        "iou_unet": round(metricas_unet_imagen["iou"], 4) if metricas_unet_imagen else None,
        "precision_unet": round(metricas_unet_imagen["precision"], 4) if metricas_unet_imagen else None,
        "recall_unet": round(metricas_unet_imagen["recall"], 4) if metricas_unet_imagen else None,
        "dice_baseline": round(metricas_baseline_imagen["dice"], 4) if metricas_baseline_imagen else None,
        "ruta_original": ruta_orig,
        "ruta_filtrada": ruta_filt,
        "ruta_borde_pozo": ruta_borde,
        "ruta_baseline": ruta_baseline,
        "ruta_unet": ruta_unet,
        "ruta_panel": ruta_panel,
    }
    return registro


def generar_reporte_html_comparativo(
    carpeta_comparaciones: Path,
    registros_imagenes: list[dict[str, Any]],
    titulo_reporte: str,
    resumen_global: dict[str, Any] | None = None,
    rutas_detalle_otsu: list[str] | None = None,
) -> Path:
    """Genera un archivo `reporte_visual.html` y `resumen_conteos.csv` para comparar fácilmente.

    El HTML funciona sin internet ni servidor: basta abrirlo en cualquier navegador para
    ordenar, filtrar y comparar Original vs. Filtrada Otsu vs. Baseline vs. U-Net resaltado.
    """
    # Guardar tabla CSV ordenada (sin columnas internas de rutas HTML).
    filas_csv = [
        {k: v for k, v in fila.items() if not k.startswith("ruta_")}
        for fila in registros_imagenes
    ]
    guardar_csv(carpeta_comparaciones / "resumen_conteos.csv", filas_csv)

    total_fotos = len(registros_imagenes)
    total_con_borde = sum(1 for r in registros_imagenes if r["tiene_borde_pozo"])
    promedio_conteo_unet = (
        float(np.mean([r["conteo_unet"] for r in registros_imagenes])) if registros_imagenes else 0.0
    )
    hay_baseline = any(r.get("ruta_baseline") for r in registros_imagenes)
    hay_metricas = any(r.get("dice_unet") is not None for r in registros_imagenes)

    tarjetas_resumen = [
        ("Imágenes analizadas", str(total_fotos)),
        ("Conteo promedio U-Net", f"~{promedio_conteo_unet:.1f} miotubos/foto"),
        ("Fotos con borde de pozo (Otsu)", f"{total_con_borde} / {total_fotos}"),
    ]
    if resumen_global:
        if "unet_dice_micro" in resumen_global:
            tarjetas_resumen.append(("U-Net Dice (micro)", f"{resumen_global['unet_dice_micro']:.4f}"))
        if "unet_recall_micro" in resumen_global:
            tarjetas_resumen.append(("U-Net Recall (micro)", f"{resumen_global['unet_recall_micro']:.4f}"))
        if "baseline_dice_micro" in resumen_global:
            tarjetas_resumen.append(("Baseline Dice (micro)", f"{resumen_global['baseline_dice_micro']:.4f}"))

    html_tarjetas = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(etiqueta)}</div>'
        f'<div class="kpi-value">{html.escape(valor)}</div></div>'
        for etiqueta, valor in tarjetas_resumen
    )

    seccion_otsu = ""
    if rutas_detalle_otsu:
        imgs_otsu = "".join(
            f'<div class="otsu-card"><a href="{html.escape(r)}" target="_blank">'
            f'<img src="{html.escape(r)}" loading="lazy" alt="Detalle Otsu"></a></div>'
            for r in rutas_detalle_otsu
        )
        seccion_otsu = f"""
        <section class="bloque">
          <h2>Detalle paso a paso del filtro Otsu + dilatación</h2>
          <p class="sub">Haz clic en cualquier gráfica para verla en tamaño completo.</p>
          <div class="otsu-grid">{imgs_otsu}</div>
        </section>
        """

    datos_json_seguro = json.dumps(registros_imagenes, ensure_ascii=False).replace("</", "<\\/")

    contenido_html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html.escape(titulo_reporte)}</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #14b8a6;
      --warn: #f97316;
      --danger: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header {{
      max-width: 1600px;
      margin: 0 auto 20px auto;
    }}
    h1 {{ margin: 0 0 8px 0; font-size: 1.7rem; }}
    h2 {{ margin: 0 0 8px 0; font-size: 1.25rem; }}
    .sub {{ color: var(--muted); margin: 0 0 14px 0; font-size: 0.92rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin: 16px 0 22px 0;
    }}
    .kpi {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
    }}
    .kpi-label {{ font-size: 0.8rem; color: var(--muted); }}
    .kpi-value {{ font-size: 1.35rem; font-weight: 700; color: var(--accent); margin-top: 4px; }}
    .controles {{
      max-width: 1600px;
      margin: 0 auto 20px auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }}
    .controles input, .controles select {{
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 0.9rem;
    }}
    .controles label {{ font-size: 0.88rem; color: var(--muted); display: flex; align-items: center; gap: 6px; }}
    .lista {{
      max-width: 1600px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .tarjeta {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
    }}
    .tarjeta-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }}
    .titulo-img {{ font-weight: 600; font-size: 0.98rem; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .badge {{
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: #0f172a;
      border: 1px solid var(--border);
    }}
    .badge.unet {{ border-color: var(--accent); color: #5eead4; }}
    .badge.base {{ border-color: var(--warn); color: #fdba74; }}
    .badge.borde {{ border-color: var(--danger); color: #fca5a5; }}
    .badge.lm {{ border-color: #a855f7; color: #d8b4fe; }}
    .grid-vistas {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
      gap: 10px;
    }}
    .vista {{
      background: #0b1220;
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid var(--border);
    }}
    .vista-titulo {{
      padding: 6px 10px;
      font-size: 0.8rem;
      color: var(--muted);
      background: #111c33;
      border-bottom: 1px solid var(--border);
    }}
    .vista img {{
      width: 100%;
      display: block;
      cursor: zoom-in;
    }}
    .panel-unico img {{
      width: 100%;
      border-radius: 8px;
      display: block;
    }}
    .bloque {{
      max-width: 1600px;
      margin: 0 auto 24px auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }}
    .otsu-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 12px;
    }}
    .otsu-card img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); }}
    .contador-visible {{ margin-left: auto; font-size: 0.85rem; color: var(--muted); }}
  </style>
</head>
<body>
  <header>
    <h1>{html.escape(titulo_reporte)}</h1>
    <p class="sub">Comparación ordenada: imagen original, filtrada con Otsu + dilatación, borde detectado y miotubos resaltados con conteo aproximado. Haz clic en cualquier imagen para abrirla a tamaño completo.</p>
    <div class="kpi-grid">{html_tarjetas}</div>
  </header>

  {seccion_otsu}

  <div class="controles">
    <input type="text" id="busqueda" placeholder="Buscar por nombre, placa o pozo..." style="min-width: 240px;">
    <label>Ordenar por:
      <select id="ordenar">
        <option value="orden">Orden numérico original (001..N)</option>
        <option value="conteo_desc">Mayor conteo de miotubos (U-Net)</option>
        <option value="conteo_asc">Menor conteo de miotubos (U-Net)</option>
        {"<option value='dice_desc'>Mejor Dice U-Net</option><option value='dice_asc'>Menor Dice U-Net (analizar fallos)</option>" if hay_metricas else ""}
        <option value="borde_desc">Mayor porcentaje de borde del pozo</option>
      </select>
    </label>
    <label>Modo de vista:
      <select id="modoVista">
        <option value="columnas">Vistas individuales lado a lado</option>
        <option value="panel">Panel comparativo completo</option>
      </select>
    </label>
    <label><input type="checkbox" id="soloBorde"> Solo fotos con borde de pozo</label>
    <span class="contador-visible" id="contadorVisible"></span>
  </div>

  <main class="lista" id="contenedorLista"></main>

  <script>
    const DATOS = {datos_json_seguro};
    const HAY_BASELINE = {"true" if hay_baseline else "false"};

    const elBusqueda = document.getElementById('busqueda');
    const elOrden = document.getElementById('ordenar');
    const elModo = document.getElementById('modoVista');
    const elSoloBorde = document.getElementById('soloBorde');
    const elLista = document.getElementById('contenedorLista');
    const elContador = document.getElementById('contadorVisible');

    function renderizar() {{
      const texto = elBusqueda.value.trim().toLowerCase();
      const soloBorde = elSoloBorde.checked;
      const orden = elOrden.value;
      const modo = elModo.value;

      let filtrados = DATOS.filter(item => {{
        if (soloBorde && !item.tiene_borde_pozo) return false;
        if (!texto) return true;
        const cadena = `${{item.archivo}} ${{item.placa || ''}} ${{item.pozo || ''}}`.toLowerCase();
        return cadena.includes(texto);
      }});

      filtrados.sort((a, b) => {{
        if (orden === 'conteo_desc') return (b.conteo_unet ?? -1) - (a.conteo_unet ?? -1);
        if (orden === 'conteo_asc') return (a.conteo_unet ?? 9999) - (b.conteo_unet ?? 9999);
        if (orden === 'dice_desc') return (b.dice_unet ?? -1) - (a.dice_unet ?? -1);
        if (orden === 'dice_asc') return (a.dice_unet ?? 9999) - (b.dice_unet ?? 9999);
        if (orden === 'borde_desc') return (b.porcentaje_borde_pozo ?? 0) - (a.porcentaje_borde_pozo ?? 0);
        return a.orden - b.orden;
      }});

      elContador.textContent = `Mostrando ${{filtrados.length}} de ${{DATOS.length}} imágenes`;

      elLista.innerHTML = filtrados.map(item => {{
        const ubicacion = (item.placa || item.pozo) ? ` • ${{item.placa}} (${{item.pozo}})` : '';
        const badges = [];
        badges.push(`<span class="badge unet">U-Net: ~${{item.conteo_unet}} miotubos</span>`);
        if (item.conteo_baseline !== null && item.conteo_baseline !== undefined) {{
          badges.push(`<span class="badge base">Baseline: ~${{item.conteo_baseline}}</span>`);
        }}
        if (item.conteo_anotaciones_reales !== null && item.conteo_anotaciones_reales !== undefined) {{
          badges.push(`<span class="badge">Anotaciones reales: ${{item.conteo_anotaciones_reales}}</span>`);
        }}
        if (item.dice_unet !== null && item.dice_unet !== undefined) {{
          badges.push(`<span class="badge unet">Dice U-Net: ${{item.dice_unet.toFixed(3)}} | Recall: ${{item.recall_unet.toFixed(3)}}</span>`);
        }}
        if (item.tiene_borde_pozo) {{
          badges.push(`<span class="badge borde">Borde pozo Otsu: ${{item.porcentaje_borde_pozo}}%</span>`);
        }}
        if (item.uso_labelme) {{
          badges.push(`<span class="badge lm">LabelMe</span>`);
        }}

        let cuerpo = '';
        if (modo === 'panel') {{
          cuerpo = `<div class="panel-unico"><a href="${{item.ruta_panel}}" target="_blank"><img src="${{item.ruta_panel}}" loading="lazy"></a></div>`;
        }} else {{
          const vistas = [
            {{ titulo: '1. Original', ruta: item.ruta_original }},
            {{ titulo: '2. Filtrada (Otsu + normalizada)', ruta: item.ruta_filtrada }},
            {{ titulo: item.tiene_borde_pozo ? `3. Borde de pozo (${{item.porcentaje_borde_pozo}}%)` : '3. Borde de pozo (ninguno)', ruta: item.ruta_borde_pozo }},
          ];
          if (HAY_BASELINE && item.ruta_baseline) {{
            vistas.push({{ titulo: `4. Línea base (~${{item.conteo_baseline}} miotubos)`, ruta: item.ruta_baseline }});
          }}
          vistas.push({{ titulo: `5. U-Net resaltado (~${{item.conteo_unet}} miotubos)`, ruta: item.ruta_unet }});

          cuerpo = `<div class="grid-vistas">` + vistas.map(v => `
            <div class="vista">
              <div class="vista-titulo">${{v.titulo}}</div>
              <a href="${{v.ruta}}" target="_blank"><img src="${{v.ruta}}" loading="lazy"></a>
            </div>
          `).join('') + `</div>`;
        }}

        return `
          <article class="tarjeta">
            <div class="tarjeta-header">
              <div class="titulo-img">#${{String(item.orden).padStart(3, '0')}} — ${{item.archivo}}${{ubicacion}}</div>
              <div class="badges">${{badges.join('')}}</div>
            </div>
            ${{cuerpo}}
          </article>
        `;
      }}).join('');
    }}

    elBusqueda.addEventListener('input', renderizar);
    elOrden.addEventListener('change', renderizar);
    elModo.addEventListener('change', renderizar);
    elSoloBorde.addEventListener('change', renderizar);
    renderizar();
  </script>
</body>
</html>
"""
    ruta_html = carpeta_comparaciones / "reporte_visual.html"
    ruta_html.write_text(contenido_html, encoding="utf-8")
    return ruta_html
