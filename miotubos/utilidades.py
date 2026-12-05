"""Funciones auxiliares compartidas: lectura de imágenes, EXIF, semillas y JSON/CSV."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


def fijar_semilla_global(semilla: int) -> None:
    """Fija las semillas de Python, NumPy y PyTorch para reproducibilidad."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def seleccionar_dispositivo(solicitud: str = "auto") -> torch.device:
    """Selecciona el dispositivo de cómputo (CUDA, MPS o CPU)."""
    if solicitud != "auto":
        return torch.device(solicitud)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def leer_imagen_grises(ruta_imagen: str | Path) -> np.ndarray:
    """Lee una imagen del disco y garantiza un arreglo 2D en escala de grises."""
    ruta = Path(ruta_imagen)
    imagen = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    if imagen.ndim == 3:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    if imagen.ndim != 2:
        raise ValueError(f"Se esperaba una imagen 2D en escala de grises, pero tiene forma {imagen.shape}: {ruta}")
    return imagen


def leer_metadatos_exif_png(ruta_imagen: str | Path) -> dict[str, Any]:
    """Extrae el bloque JSON incrustado en el chunk eXIf de las fotos PNG del microscopio.

    Devuelve un diccionario con claves como 'placa', 'pozo', 'scan_id' y 'fecha_archivo'.
    Si la imagen no contiene ese bloque EXIF, devuelve valores 'desconocido'.
    """
    resultado = {
        "placa": "desconocida",
        "pozo": "desconocido",
        "scan_id": "desconocido",
        "fecha_archivo": "desconocida",
        "tiene_exif": False,
    }
    ruta = Path(ruta_imagen)
    try:
        datos_crudos = ruta.read_bytes()
    except OSError:
        return resultado

    # Firma estándar de un archivo PNG (8 bytes).
    if len(datos_crudos) < 8 or datos_crudos[:8] != b"\x89PNG\r\n\x1a\n":
        return resultado

    posicion = 8
    while posicion + 12 <= len(datos_crudos):
        longitud = struct.unpack(">I", datos_crudos[posicion : posicion + 4])[0]
        tipo_chunk = datos_crudos[posicion + 4 : posicion + 8].decode("latin1", errors="ignore")
        if tipo_chunk == "eXIf":
            bloque_exif = datos_crudos[posicion + 8 : posicion + 8 + longitud]
            inicio_json = bloque_exif.find(b"{")
            fin_json = bloque_exif.rfind(b"}") + 1
            if inicio_json != -1 and fin_json > inicio_json:
                try:
                    contenido = json.loads(bloque_exif[inicio_json:fin_json].decode("utf-8"))
                    info = contenido.get("Image info", contenido)
                    resultado["placa"] = str(info.get("plate_name", "desconocida"))
                    resultado["pozo"] = str(info.get("well_position", "desconocido"))
                    resultado["scan_id"] = str(info.get("scan_id", "desconocido"))
                    resultado["fecha_archivo"] = str(info.get("File name", "desconocida"))
                    resultado["tiene_exif"] = True
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
            break
        posicion += 12 + longitud
        if tipo_chunk == "IEND":
            break

    return resultado


def calcular_hash_imagen(imagen: np.ndarray) -> str:
    """Calcula el hash SHA-256 del contenido de píxeles para detectar fotos duplicadas."""
    return hashlib.sha256(np.ascontiguousarray(imagen).tobytes()).hexdigest()


def guardar_json(ruta_destino: str | Path, datos: Any) -> None:
    """Guarda un diccionario o lista en formato JSON legible con codificación UTF-8."""
    ruta = Path(ruta_destino)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def leer_json(ruta_origen: str | Path) -> Any:
    """Lee un archivo JSON en UTF-8."""
    return json.loads(Path(ruta_origen).read_text(encoding="utf-8"))


def guardar_csv(ruta_destino: str | Path, filas: list[dict[str, Any]]) -> None:
    """Guarda una lista de diccionarios como tabla CSV con encabezados."""
    if not filas:
        return
    ruta = Path(ruta_destino)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    columnas = list(filas[0].keys())
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def leer_csv(ruta_origen: str | Path) -> list[dict[str, str]]:
    """Lee un archivo CSV y devuelve una lista de diccionarios."""
    with Path(ruta_origen).open("r", newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))
