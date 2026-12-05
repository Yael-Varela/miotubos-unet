"""Utilidad para preparar archivos .json de LabelMe (Experimento 2).

Tal como describe la Sección IX del reporte, facilita el trabajo manual en LabelMe:
- Carga las anotaciones originales de `vt/labels/` (sin modificarlas) y opcionalmente
  agrega las detecciones nuevas propuestas por la U-Net entrenada.
- Guarda un archivo `<nombre_imagen>.json` listo para abrirse directamente en LabelMe
  junto con una copia o referencia a la imagen, para que solo revises, corrijas o agregues
  los miotubos faltantes.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from miotubos.conteo import binarizar_con_histeresis, contar_miotubos_aproximado
from miotubos.modelo_unet import cargar_modelo_unet_entrenado, predecir_probabilidades_lotes
from miotubos.preprocesamiento import preparar_entrada_modelo
from miotubos.utilidades import guardar_json, leer_imagen_grises


def _leer_poligonos_yolo_en_pixeles(
    ruta_yolo: Path,
    alto: int,
    ancho: int,
) -> list[list[list[float]]]:
    """Convierte polígonos YOLO normalizados a listas de puntos [x, y] en píxeles."""
    if not ruta_yolo.exists():
        return []
    poligonos: list[list[list[float]]] = []
    for linea in ruta_yolo.read_text(encoding="utf-8").splitlines():
        tokens = linea.strip().split()
        if len(tokens) < 7:
            continue
        coords = np.clip(np.array(tokens[1:], dtype=np.float64).reshape(-1, 2), 0.0, 1.0)
        puntos = [[round(float(x * (ancho - 1)), 2), round(float(y * (alto - 1)), 2)] for x, y in coords]
        poligonos.append(puntos)
    return poligonos


def _extraer_poligonos_de_mascara(
    mascara_binaria: np.ndarray,
    poligonos_originales: list[list[list[float]]],
) -> list[list[list[float]]]:
    """Convierte contornos de la máscara predicha por U-Net en polígonos editables para LabelMe.

    Evita duplicar regiones que ya se traslapan fuertemente con un polígono original.
    """
    alto, ancho = mascara_binaria.shape
    mascara_original = np.zeros((alto, ancho), dtype=np.uint8)
    for poli in poligonos_originales:
        pts = np.round(np.array(poli)).astype(np.int32)
        cv2.fillPoly(mascara_original, [pts], 1)

    contornos, _ = cv2.findContours(
        mascara_binaria.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    area_minima_propuesta = max(1200, int(0.0004 * alto * ancho))
    propuestas: list[list[list[float]]] = []
    for contorno in contornos:
        if cv2.contourArea(contorno) < area_minima_propuesta:
            continue
        mascara_contorno = np.zeros((alto, ancho), dtype=np.uint8)
        cv2.drawContours(mascara_contorno, [contorno], -1, 1, thickness=-1)
        traslape = float((mascara_contorno & mascara_original).sum()) / max(float(mascara_contorno.sum()), 1.0)
        if traslape > 0.45:
            continue

        # Aproximación poligonal limpia (pocos vértices para editar fácilmente en LabelMe).
        perimetro = cv2.arcLength(contorno, True)
        aprox = cv2.approxPolyDP(contorno, 0.015 * perimetro, True)
        if len(aprox) < 3:
            continue
        puntos = [[round(float(p[0][0]), 2), round(float(p[0][1]), 2)] for p in aprox]
        propuestas.append(puntos)

    return propuestas


def exportar_preanotaciones_labelme(
    directorio_datos: Path,
    carpeta_destino_labelme: Path,
    nombres_imagenes: list[str],
    directorio_experimento: Path | None = None,
    dispositivo: torch.device | None = None,
    incluir_propuestas_unet: bool = True,
) -> dict[str, Any]:
    """Genera archivos .json compatibles con LabelMe para facilitar el etiquetado completo.

    Cada figura original lleva la etiqueta `'miotubo_original'` y cada propuesta nueva de la
    U-Net lleva `'miotubo_propuesto'` (ambas se leen como miotubo al entrenar el Experimento 2).
    """
    carpeta_destino_labelme.mkdir(parents=True, exist_ok=True)

    modelo_unet = None
    checkpoint = None
    if incluir_propuestas_unet and directorio_experimento is not None:
        assert dispositivo is not None
        modelo_unet, checkpoint = cargar_modelo_unet_entrenado(directorio_experimento, dispositivo)

    resumen_archivos: list[dict[str, Any]] = []

    for nombre in nombres_imagenes:
        ruta_imagen = directorio_datos / "images" / nombre
        imagen_original = leer_imagen_grises(ruta_imagen)
        alto, ancho = imagen_original.shape

        ruta_yolo = directorio_datos / "labels" / f"{Path(nombre).stem}.txt"
        poligonos_orig = _leer_poligonos_yolo_en_pixeles(ruta_yolo, alto, ancho)

        shapes: list[dict[str, Any]] = []
        for puntos in poligonos_orig:
            shapes.append(
                {
                    "label": "miotubo",
                    "points": puntos,
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                }
            )

        cantidad_propuestas = 0
        if modelo_unet is not None and checkpoint is not None and dispositivo is not None:
            cfg = checkpoint["configuracion"]
            img_red, borde_red, res_filtro = preparar_entrada_modelo(
                imagen_original,
                ancho_trabajo=int(cfg["ancho_trabajo"]),
                alto_trabajo=int(cfg["alto_trabajo"]),
                usar_filtro_otsu=bool(cfg.get("usar_filtro_otsu", True)),
            )
            prob = predecir_probabilidades_lotes(
                modelo_unet,
                img_red[None],
                dispositivo,
                tamano_lote=1,
                usar_canal_contraste=bool(cfg.get("usar_canal_contraste", False)),
                mascaras_borde_pozo=borde_red[None],
            )[0]
            mascara_red = binarizar_con_histeresis(
                prob,
                umbral_alto=float(checkpoint["mejor_umbral"]),
                mascara_borde_pozo=borde_red,
            )
            mascara_orig = cv2.resize(
                mascara_red.astype(np.uint8),
                (ancho, alto),
                interpolation=cv2.INTER_NEAREST,
            )
            conteo = contar_miotubos_aproximado(
                mascara_orig,
                mascara_borde_pozo=res_filtro.mascara_borde_pozo,
                filtrar_por_forma=True,
            )
            propuestas = _extraer_poligonos_de_mascara(conteo.mascara_miotubos_limpia, poligonos_orig)
            cantidad_propuestas = len(propuestas)
            for puntos in propuestas:
                shapes.append(
                    {
                        "label": "miotubo_propuesto_unet",
                        "points": puntos,
                        "group_id": None,
                        "shape_type": "polygon",
                        "flags": {},
                    }
                )

        # Copiar la imagen (sin tocar vt/images/) para que LabelMe pueda abrir la carpeta
        # directamente con "Open Dir" tanto en Linux como en Windows/WSL.
        ruta_copia_img = carpeta_destino_labelme / nombre
        if not ruta_copia_img.exists():
            shutil.copy2(ruta_imagen, ruta_copia_img)

        contenido_labelme = {
            "version": "5.5.0",
            "flags": {},
            "shapes": shapes,
            "imagePath": nombre,
            "imageData": None,
            "imageHeight": int(alto),
            "imageWidth": int(ancho),
        }
        ruta_json = carpeta_destino_labelme / f"{Path(nombre).stem}.json"
        guardar_json(ruta_json, contenido_labelme)
        resumen_archivos.append(
            {
                "archivo": nombre,
                "json_generado": ruta_json.name,
                "anotaciones_originales": len(poligonos_orig),
                "propuestas_unet_agregadas": cantidad_propuestas,
            }
        )

    return {
        "carpeta_destino": str(carpeta_destino_labelme),
        "archivos_exportados": len(resumen_archivos),
        "detalle": resumen_archivos,
    }
