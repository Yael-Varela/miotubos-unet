"""Carga del dataset, auditoría, particiones sin fuga de datos y soporte para LabelMe.

Principios importantes:
- Nunca modifica los archivos originales dentro de `vt/` (solo lectura).
- Lee los metadatos EXIF de cada foto PNG (placa y pozo) para evitar data leakage:
  - Modo 'pozo' (Opción B del reporte, recomendado):
      * Entrenamiento: Plate 1, pozos A2, A3, B1, B3 (178 imágenes)
      * Validación:    Plate 1, pozo A1 (52 imágenes)
      * Prueba:        Plate 1 pozo B2 (44) + Plate 2 (32) = 76 imágenes
  - Modo 'placa' (Opción A del reporte):
      * Entrenamiento: Plate 1 (274 imágenes)
      * Validación:    Plate 2 (32 imágenes)
      * Prueba:        Plate 2 (32 imágenes, mismo conjunto por falta de una tercera placa)
- Permite regenerar máscaras directamente desde `labels/` (recuperando los 30 rectángulos
  que tocaban el borde y se perdieron en `masks_png/`) o usar `masks_png/` directamente.
- Soporta archivos `.json` de LabelMe en una carpeta separada (`--carpeta-labelme`) para
  el experimento con anotaciones completas de todos los miotubos.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from miotubos.preprocesamiento import preparar_entrada_modelo
from miotubos.utilidades import (
    calcular_hash_imagen,
    guardar_csv,
    guardar_json,
    leer_imagen_grises,
    leer_json,
    leer_metadatos_exif_png,
)

# Pozos asignados por defecto en la Opción B (partición por pozo sin fuga de datos).
POZOS_ENTRENAMIENTO_PLACA1 = {"A2", "A3", "B1", "B3"}
POZOS_VALIDACION_PLACA1 = {"A1"}
POZOS_PRUEBA_PLACA1 = {"B2"}


def construir_mascara_desde_yolo(
    ruta_etiqueta_yolo: Path,
    alto_imagen: int,
    ancho_imagen: int,
) -> tuple[np.ndarray, int]:
    """Genera una máscara binaria (0/1) desde un archivo de polígonos YOLO Segmentation.

    Recorta coordenadas ligeramente fuera de [0, 1] para no perder anotaciones que tocan
    el borde de la imagen (problema documentado en la Tabla III del reporte).
    """
    mascara = np.zeros((alto_imagen, ancho_imagen), dtype=np.uint8)
    if not ruta_etiqueta_yolo.exists():
        return mascara, 0

    lineas_validas = [
        linea.strip().split()
        for linea in ruta_etiqueta_yolo.read_text(encoding="utf-8").splitlines()
        if linea.strip()
    ]

    for tokens in lineas_validas:
        coordenadas = np.array(tokens[1:], dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(coordenadas).all() or len(coordenadas) < 3:
            raise ValueError(f"Anotación YOLO inválida en {ruta_etiqueta_yolo}")
        # Recorte suave a [0, 1] para recuperar los rectángulos que tocan el borde.
        coordenadas = np.clip(coordenadas, 0.0, 1.0)
        puntos_pixeles = np.round(coordenadas * [ancho_imagen - 1, alto_imagen - 1]).astype(np.int32)
        cv2.fillPoly(mascara, [puntos_pixeles], 1)

    return mascara, len(lineas_validas)


def construir_mascara_desde_labelme(
    ruta_json_labelme: Path,
    alto_imagen: int,
    ancho_imagen: int,
    etiquetas_permitidas: set[str] | None = None,
) -> tuple[np.ndarray, int]:
    """Convierte un archivo `.json` de LabelMe en una máscara binaria (0/1).

    Soporta formas tipo 'polygon', 'rectangle', 'circle' y 'linestrip'.
    """
    datos_labelme = leer_json(ruta_json_labelme)
    mascara = np.zeros((alto_imagen, ancho_imagen), dtype=np.uint8)
    cantidad_anotaciones = 0

    for figura in datos_labelme.get("shapes", []):
        nombre_etiqueta = str(figura.get("label", "")).strip()
        if etiquetas_permitidas is not None and nombre_etiqueta not in etiquetas_permitidas:
            continue

        puntos = np.array(figura.get("points", []), dtype=np.float64)
        if len(puntos) == 0:
            continue

        tipo_figura = str(figura.get("shape_type", "polygon")).lower()
        puntos_enteros = np.round(puntos).astype(np.int32)
        puntos_enteros[:, 0] = np.clip(puntos_enteros[:, 0], 0, ancho_imagen - 1)
        puntos_enteros[:, 1] = np.clip(puntos_enteros[:, 1], 0, alto_imagen - 1)

        if tipo_figura == "polygon" and len(puntos_enteros) >= 3:
            cv2.fillPoly(mascara, [puntos_enteros], 1)
            cantidad_anotaciones += 1
        elif tipo_figura == "rectangle" and len(puntos_enteros) >= 2:
            x1, y1 = int(min(puntos_enteros[0, 0], puntos_enteros[1, 0])), int(min(puntos_enteros[0, 1], puntos_enteros[1, 1]))
            x2, y2 = int(max(puntos_enteros[0, 0], puntos_enteros[1, 0])), int(max(puntos_enteros[0, 1], puntos_enteros[1, 1]))
            cv2.rectangle(mascara, (x1, y1), (x2, y2), color=1, thickness=-1)
            cantidad_anotaciones += 1
        elif tipo_figura == "circle" and len(puntos_enteros) >= 2:
            centro = (int(puntos_enteros[0, 0]), int(puntos_enteros[0, 1]))
            radio = int(round(float(np.linalg.norm(puntos[1] - puntos[0]))))
            cv2.circle(mascara, centro, max(1, radio), color=1, thickness=-1)
            cantidad_anotaciones += 1
        elif tipo_figura == "linestrip" and len(puntos_enteros) >= 2:
            cv2.polylines(mascara, [puntos_enteros], isClosed=False, color=1, thickness=6)
            cantidad_anotaciones += 1

    return mascara, cantidad_anotaciones


def _buscar_json_labelme(carpeta_labelme: Path, nombre_base: str) -> Path | None:
    """Busca `<nombre_base>.json` en `carpeta_labelme` o en cualquiera de sus subcarpetas (ej. Migue/, Ale/)."""
    directo = carpeta_labelme / f"{nombre_base}.json"
    if directo.exists():
        return directo
    coincidencias = sorted(carpeta_labelme.rglob(f"{nombre_base}.json"))
    return coincidencias[0] if coincidencias else None


def obtener_mascara_objetivo(
    directorio_datos: Path,
    nombre_archivo: str,
    alto_imagen: int,
    ancho_imagen: int,
    fuente_mascaras: str = "labels",
    carpeta_labelme: Path | None = None,
    modo_labelme: str = "reemplazar",
    carpeta_pseudo_mascaras: Path | None = None,
) -> tuple[np.ndarray, int, bool]:
    """Construye la máscara real (0/1) de una imagen, integrando LabelMe o pseudo-máscaras si existen.

    Parámetros:
        fuente_mascaras: 'labels' (regenera desde YOLO .txt sin perder bordes) o 'masks_png'.
        carpeta_labelme: Carpeta opcional con archivos `<nombre_sin_ext>.json` hechos en LabelMe
                         (también busca automáticamente dentro de subcarpetas como Migue/ y Ale/).
        modo_labelme: 'reemplazar' (usa la máscara de LabelMe como verdad completa) o
                      'combinar' (une los miotubos de LabelMe con la máscara original).
        carpeta_pseudo_mascaras: Carpeta opcional con máscaras PNG continuas generadas por el modo
                                 híbrido ÚNICAMENTE para el conjunto de entrenamiento (nunca val/test).
                                 Siempre se combina por unión lógica con la máscara humana para no
                                 perder ninguna anotación real.

    Retorna:
        (mascara_binaria_uint8, cantidad_anotaciones, uso_labelme)
    """
    nombre_base = Path(nombre_archivo).stem
    ruta_yolo = directorio_datos / "labels" / f"{nombre_base}.txt"

    if fuente_mascaras == "labels":
        mascara_base, num_anotaciones_base = construir_mascara_desde_yolo(
            ruta_yolo, alto_imagen, ancho_imagen
        )
    elif fuente_mascaras == "masks_png":
        ruta_mascara_png = directorio_datos / "masks_png" / nombre_archivo
        mascara_cruda = leer_imagen_grises(ruta_mascara_png)
        if mascara_cruda.shape != (alto_imagen, ancho_imagen):
            raise ValueError(f"Dimensiones inconsistentes entre imagen y máscara para {nombre_archivo}")
        mascara_base = (mascara_cruda > 0).astype(np.uint8)
        _, num_anotaciones_base = construir_mascara_desde_yolo(ruta_yolo, alto_imagen, ancho_imagen)
    else:
        raise ValueError(f"Fuente de máscaras no reconocida: {fuente_mascaras}")

    uso_labelme = False
    mascara_resultado = mascara_base
    conteo_resultado = num_anotaciones_base

    if carpeta_labelme is not None:
        ruta_labelme = _buscar_json_labelme(Path(carpeta_labelme), nombre_base)
        if ruta_labelme is not None:
            mascara_labelme, num_anotaciones_labelme = construir_mascara_desde_labelme(
                ruta_labelme, alto_imagen, ancho_imagen
            )
            uso_labelme = True
            if modo_labelme == "reemplazar":
                mascara_resultado = mascara_labelme
                conteo_resultado = num_anotaciones_labelme
            elif modo_labelme == "combinar":
                mascara_resultado = np.maximum(mascara_base, mascara_labelme)
                conteo_resultado = num_anotaciones_base + num_anotaciones_labelme
            else:
                raise ValueError(f"Modo LabelMe no reconocido: {modo_labelme}")

    if carpeta_pseudo_mascaras is not None:
        ruta_pseudo = Path(carpeta_pseudo_mascaras) / nombre_archivo
        if not ruta_pseudo.exists():
            ruta_pseudo = Path(carpeta_pseudo_mascaras) / f"{nombre_base}.png"
        if ruta_pseudo.exists():
            pseudo_cruda = leer_imagen_grises(ruta_pseudo)
            if pseudo_cruda.shape != (alto_imagen, ancho_imagen):
                pseudo_cruda = cv2.resize(
                    pseudo_cruda,
                    (ancho_imagen, alto_imagen),
                    interpolation=cv2.INTER_NEAREST,
                )
            mascara_pseudo = (pseudo_cruda > 0).astype(np.uint8)
            mascara_resultado = np.maximum(mascara_resultado, mascara_pseudo)

    return mascara_resultado, conteo_resultado, uso_labelme


def _asignar_particion_sin_fuga(
    registros: list[dict[str, Any]],
    estrategia_particion: str,
    semilla: int,
) -> None:
    """Asigna 'train', 'val' o 'test' a cada registro garantizando cero fuga de datos.

    También garantiza que copias idénticas (mismo hash SHA-256) siempre queden juntas.
    """
    if estrategia_particion == "pozo":
        # Opción B del reporte: divide estrictamente por placa y pozo usando EXIF.
        for fila in registros:
            placa = fila["placa"]
            pozo = fila["pozo"]
            if placa == "Plate 1" and pozo in POZOS_ENTRENAMIENTO_PLACA1:
                fila["particion"] = "train"
            elif placa == "Plate 1" and pozo in POZOS_VALIDACION_PLACA1:
                fila["particion"] = "val"
            elif (placa == "Plate 1" and pozo in POZOS_PRUEBA_PLACA1) or placa == "Plate 2":
                fila["particion"] = "test"
            else:
                # Respaldo determinista si aparecieran otras placas/pozos en el futuro.
                fila["particion"] = "train"
    elif estrategia_particion == "placa":
        # Opción A del reporte: entrena en Plate 1 y valida/evalúa en Plate 2.
        for fila in registros:
            if fila["placa"] == "Plate 1":
                fila["particion"] = "train"
            else:
                fila["particion"] = "val"
    elif estrategia_particion == "grupos_auto":
        # Partición automática 70/15/15 agrupando por (placa, pozo) para cualquier dataset.
        grupos_unicos = sorted({fila["grupo_biologico"] for fila in registros})
        conteo_por_grupo = {
            grupo: sum(1 for fila in registros if fila["grupo_biologico"] == grupo)
            for grupo in grupos_unicos
        }
        generador = np.random.default_rng(semilla)
        mejor_asignacion = None
        mejor_error = float("inf")
        total_fotos = len(registros)

        for _ in range(3000):
            mezclados = list(generador.permutation(grupos_unicos))
            num_grupos = len(mezclados)
            corte_train = max(1, round(num_grupos * 0.70))
            corte_val = max(1, round(num_grupos * 0.15))
            if corte_train + corte_val >= num_grupos and num_grupos >= 3:
                corte_val = 1
                corte_train = num_grupos - 2
            candidato = {
                "train": mezclados[:corte_train],
                "val": mezclados[corte_train : corte_train + corte_val],
                "test": mezclados[corte_train + corte_val :],
            }
            error = sum(
                (sum(conteo_por_grupo[g] for g in candidato[k]) / total_fotos - objetivo) ** 2
                for k, objetivo in [("train", 0.70), ("val", 0.15), ("test", 0.15)]
            )
            if error < mejor_error:
                mejor_error = error
                mejor_asignacion = candidato

        mapa_grupo_particion = {
            grupo: particion
            for particion, lista_grupos in mejor_asignacion.items()
            for grupo in lista_grupos
        }
        for fila in registros:
            fila["particion"] = mapa_grupo_particion[fila["grupo_biologico"]]
    else:
        raise ValueError(f"Estrategia de partición no reconocida: {estrategia_particion}")

    # Verificación adicional: si dos archivos tienen exactamente los mismos píxeles (hash),
    # forzar a que ambos pertenezcan a la misma partición.
    particion_por_hash: dict[str, str] = {}
    for fila in registros:
        digest = fila["sha256"]
        if digest not in particion_por_hash:
            particion_por_hash[digest] = fila["particion"]
        else:
            fila["particion"] = particion_por_hash[digest]


def preparar_y_auditar_dataset(
    directorio_datos: Path,
    directorio_experimento: Path,
    estrategia_particion: str = "pozo",
    fuente_mascaras: str = "labels",
    carpeta_labelme: Path | None = None,
    modo_labelme: str = "reemplazar",
    semilla: int = 42,
) -> dict[str, Any]:
    """Audita las imágenes/anotaciones y genera particiones reproducibles sin fuga de datos.

    Guarda en `directorio_experimento`:
      - `manifiesto.csv`: metadatos completos por imagen (placa, pozo, partición, conteos, hash, LabelMe).
      - `train.txt`, `val.txt`, `test.txt`: listas fijas de nombres de archivo.
      - `auditoria.json`: resumen cuantitativo del dataset y alertas de calidad.
    """
    carpeta_imagenes = directorio_datos / "images"
    archivos_png = sorted(carpeta_imagenes.glob("*.png"))
    if not archivos_png:
        raise ValueError(f"No se encontraron imágenes PNG en {carpeta_imagenes}")

    # Cargar COCO si está disponible para auditoría comparativa.
    ruta_coco = directorio_datos / "coco" / "annotations.json"
    anotaciones_coco_por_nombre: dict[str, int] = {}
    if ruta_coco.exists():
        datos_coco = leer_json(ruta_coco)
        id_a_nombre = {img["id"]: img["file_name"] for img in datos_coco.get("images", [])}
        for anotacion in datos_coco.get("annotations", []):
            nombre_img = id_a_nombre.get(anotacion["image_id"])
            if nombre_img:
                anotaciones_coco_por_nombre[nombre_img] = anotaciones_coco_por_nombre.get(nombre_img, 0) + 1

    registros: list[dict[str, Any]] = []
    hashes_vistos: dict[str, str] = {}
    hashes_mascaras: dict[str, str] = {}
    duplicados_con_mascara_distinta: set[str] = set()

    for ruta_imagen in archivos_png:
        nombre_archivo = ruta_imagen.name
        imagen_gris = leer_imagen_grises(ruta_imagen)
        alto, ancho = imagen_gris.shape
        metadatos_exif = leer_metadatos_exif_png(ruta_imagen)

        mascara_objetivo, num_anotaciones, uso_labelme = obtener_mascara_objetivo(
            directorio_datos=directorio_datos,
            nombre_archivo=nombre_archivo,
            alto_imagen=alto,
            ancho_imagen=ancho,
            fuente_mascaras=fuente_mascaras,
            carpeta_labelme=carpeta_labelme,
            modo_labelme=modo_labelme,
        )

        # Comparación informativa contra masks_png/ original.
        ruta_mascara_png = directorio_datos / "masks_png" / nombre_archivo
        diferencia_vs_masks_png = 0.0
        if ruta_mascara_png.exists():
            mascara_png_original = (leer_imagen_grises(ruta_mascara_png) > 0).astype(np.uint8)
            diferencia_vs_masks_png = float((mascara_objetivo != mascara_png_original).mean())

        hash_imagen = calcular_hash_imagen(imagen_gris)
        hash_mascara = calcular_hash_imagen(mascara_objetivo)
        if hash_imagen in hashes_mascaras and hashes_mascaras[hash_imagen] != hash_mascara:
            duplicados_con_mascara_distinta.add(hash_imagen)
        hashes_mascaras[hash_imagen] = hash_mascara
        hashes_vistos.setdefault(hash_imagen, nombre_archivo)

        grupo_biologico = f"{metadatos_exif['placa']}__{metadatos_exif['pozo']}"
        registros.append(
            {
                "archivo": nombre_archivo,
                "placa": metadatos_exif["placa"],
                "pozo": metadatos_exif["pozo"],
                "grupo_biologico": grupo_biologico,
                "scan_id": metadatos_exif["scan_id"],
                "tiene_exif": metadatos_exif["tiene_exif"],
                "alto": alto,
                "ancho": ancho,
                "tipo_dato": str(imagen_gris.dtype),
                "brillo_medio": round(float(imagen_gris.mean()), 2),
                "brillo_std": round(float(imagen_gris.std()), 2),
                "intensidad_min": int(imagen_gris.min()),
                "intensidad_max": int(imagen_gris.max()),
                "fraccion_miotubo": round(float(mascara_objetivo.mean()), 6),
                "anotaciones": int(num_anotaciones),
                "anotaciones_coco": int(anotaciones_coco_por_nombre.get(nombre_archivo, 0)),
                "uso_labelme": bool(uso_labelme),
                "diferencia_vs_masks_png": round(diferencia_vs_masks_png, 6),
                "sha256": hash_imagen,
                "particion": "",
            }
        )

    _asignar_particion_sin_fuga(
        registros=registros,
        estrategia_particion=estrategia_particion,
        semilla=semilla,
    )

    directorio_experimento.mkdir(parents=True, exist_ok=True)
    guardar_csv(directorio_experimento / "manifiesto.csv", registros)

    for nombre_particion in ("train", "val", "test"):
        if estrategia_particion == "placa" and nombre_particion == "test":
            # En Opción A (por placa) no existe tercera placa; test apunta a val y se documenta.
            nombres_particion = [f["archivo"] for f in registros if f["particion"] == "val"]
        else:
            nombres_particion = [f["archivo"] for f in registros if f["particion"] == nombre_particion]
        (directorio_experimento / f"{nombre_particion}.txt").write_text(
            "".join(f"{nombre}\n" for nombre in nombres_particion),
            encoding="utf-8",
        )

    etiquetas_huerfanas = sorted(
        ruta.name
        for ruta in (directorio_datos / "labels").glob("*.txt")
        if not (carpeta_imagenes / f"{ruta.stem}.png").exists()
    )

    conteo_particiones = {
        particion: len(
            (directorio_experimento / f"{particion}.txt").read_text(encoding="utf-8").splitlines()
        )
        for particion in ("train", "val", "test")
    }

    auditoria = {
        "semilla": semilla,
        "estrategia_particion": estrategia_particion,
        "fuente_mascaras": fuente_mascaras,
        "carpeta_labelme": str(carpeta_labelme) if carpeta_labelme else None,
        "modo_labelme": modo_labelme if carpeta_labelme else None,
        "total_imagenes": len(registros),
        "imagenes_con_labelme": sum(1 for r in registros if r["uso_labelme"]),
        "mascaras_vacias": sum(1 for r in registros if r["anotaciones"] == 0),
        "porcentaje_miotubo_promedio": round(
            float(np.mean([r["fraccion_miotubo"] for r in registros]) * 100.0), 4
        ),
        "imagenes_duplicadas": len(registros) - len(hashes_vistos),
        "duplicados_con_mascara_distinta": [
            [r["archivo"] for r in registros if r["sha256"] == digest]
            for digest in sorted(duplicados_con_mascara_distinta)
        ],
        "etiquetas_huerfanas_sin_foto": etiquetas_huerfanas,
        "mascaras_atipicas_mas_20_porciento": [
            r["archivo"] for r in registros if r["fraccion_miotubo"] > 0.20
        ],
        "conteo_por_particion": conteo_particiones,
        "nota_particion": (
            "Opción B (por pozo): Train=Plate 1 (A2,A3,B1,B3), Val=Plate 1 (A1), Test=Plate 1 (B2)+Plate 2."
            if estrategia_particion == "pozo"
            else (
                "Opción A (por placa): Train=Plate 1, Val=Plate 2 (sin conjunto de prueba separado)."
                if estrategia_particion == "placa"
                else "Partición automática 70/15/15 agrupada por (placa, pozo) y duplicados."
            )
        ),
    }

    guardar_json(directorio_experimento / "auditoria.json", auditoria)
    return auditoria


def leer_lista_particion(directorio_experimento: Path, nombre_particion: str) -> list[str]:
    """Lee la lista fija de archivos de 'train', 'val' o 'test'."""
    ruta_lista = Path(directorio_experimento) / f"{nombre_particion}.txt"
    if not ruta_lista.exists():
        raise FileNotFoundError(
            f"No existe {ruta_lista}. Ejecuta primero el paso 'preparar' para crear las particiones."
        )
    return [linea.strip() for linea in ruta_lista.read_text(encoding="utf-8").splitlines() if linea.strip()]


def cargar_pares_preprocesados(
    directorio_datos: Path,
    directorio_experimento: Path,
    nombre_particion: str,
    ancho_trabajo: int,
    alto_trabajo: int,
    usar_filtro_otsu: bool = True,
    fuente_mascaras: str = "labels",
    carpeta_labelme: Path | None = None,
    modo_labelme: str = "reemplazar",
    carpeta_pseudo_mascaras: Path | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Carga (con caché inteligente) las imágenes filtradas, máscaras reales y máscaras de borde de pozo.

    El caché se invalida automáticamente si cambian las fotos, las etiquetas, los archivos
    de LabelMe, las pseudo-máscaras de entrenamiento, la resolución o el filtro de Otsu.
    Por seguridad científica, `carpeta_pseudo_mascaras` SOLO se aplica cuando `nombre_particion == 'train'`.
    """
    nombres_archivos = leer_lista_particion(directorio_experimento, nombre_particion)
    carpeta_pseudo_activa = carpeta_pseudo_mascaras if nombre_particion == "train" else None

    # Firma única de caché para garantizar que nunca se usen datos desactualizados.
    firma_cache: list[Any] = [
        nombre_particion,
        ancho_trabajo,
        alto_trabajo,
        usar_filtro_otsu,
        fuente_mascaras,
        str(carpeta_labelme.resolve()) if carpeta_labelme else None,
        modo_labelme,
        str(carpeta_pseudo_activa.resolve()) if carpeta_pseudo_activa else None,
    ]
    for nombre in nombres_archivos:
        ruta_img = directorio_datos / "images" / nombre
        estado_img = ruta_img.stat()
        firma_cache.append((nombre, estado_img.st_size, estado_img.st_mtime_ns))

        ruta_etiqueta = (
            directorio_datos / "labels" / f"{Path(nombre).stem}.txt"
            if fuente_mascaras == "labels"
            else directorio_datos / "masks_png" / nombre
        )
        if ruta_etiqueta.exists():
            estado_etiq = ruta_etiqueta.stat()
            firma_cache.append((ruta_etiqueta.name, estado_etiq.st_size, estado_etiq.st_mtime_ns))

        if carpeta_labelme is not None:
            ruta_lm = _buscar_json_labelme(Path(carpeta_labelme), Path(nombre).stem)
            if ruta_lm is not None:
                estado_lm = ruta_lm.stat()
                firma_cache.append(("lm", str(ruta_lm), estado_lm.st_size, estado_lm.st_mtime_ns))

        if carpeta_pseudo_activa is not None:
            ruta_ps = Path(carpeta_pseudo_activa) / nombre
            if ruta_ps.exists():
                estado_ps = ruta_ps.stat()
                firma_cache.append(("ps", ruta_ps.name, estado_ps.st_size, estado_ps.st_mtime_ns))

    clave_cache = hashlib.sha256(json.dumps(firma_cache).encode("utf-8")).hexdigest()[:16]
    ruta_cache = (
        directorio_experimento
        / "cache"
        / f"{nombre_particion}_{ancho_trabajo}x{alto_trabajo}_{clave_cache}.npz"
    )
    if ruta_cache.exists():
        with np.load(ruta_cache) as archivo_cache:
            return (
                nombres_archivos,
                archivo_cache["imagenes_filtradas"],
                archivo_cache["mascaras_reales"],
                archivo_cache["mascaras_borde_pozo"].astype(bool),
            )

    lista_imagenes: list[np.ndarray] = []
    lista_mascaras: list[np.ndarray] = []
    lista_bordes: list[np.ndarray] = []

    for nombre in nombres_archivos:
        imagen_original = leer_imagen_grises(directorio_datos / "images" / nombre)
        alto_orig, ancho_orig = imagen_original.shape

        imagen_reducida, mascara_borde_reducida, _ = preparar_entrada_modelo(
            imagen_gris=imagen_original,
            ancho_trabajo=ancho_trabajo,
            alto_trabajo=alto_trabajo,
            usar_filtro_otsu=usar_filtro_otsu,
        )

        mascara_orig, _, _ = obtener_mascara_objetivo(
            directorio_datos=directorio_datos,
            nombre_archivo=nombre,
            alto_imagen=alto_orig,
            ancho_imagen=ancho_orig,
            fuente_mascaras=fuente_mascaras,
            carpeta_labelme=carpeta_labelme,
            modo_labelme=modo_labelme,
            carpeta_pseudo_mascaras=carpeta_pseudo_activa,
        )
        # IMPORTANTE: vecino más cercano (INTER_NEAREST) para preservar clases discretas 0 y 1.
        mascara_reducida = cv2.resize(
            mascara_orig.astype(np.uint8),
            (ancho_trabajo, alto_trabajo),
            interpolation=cv2.INTER_NEAREST,
        )
        # Excluir también cualquier etiqueta que cayera accidentalmente sobre el borde del pozo.
        mascara_reducida[mascara_borde_reducida] = 0

        lista_imagenes.append(imagen_reducida)
        lista_mascaras.append(mascara_reducida)
        lista_bordes.append(mascara_borde_reducida.astype(np.uint8))

    imagenes_np = np.stack(lista_imagenes)
    mascaras_np = np.stack(lista_mascaras)
    bordes_np = np.stack(lista_bordes)

    ruta_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ruta_cache,
        imagenes_filtradas=imagenes_np,
        mascaras_reales=mascaras_np,
        mascaras_borde_pozo=bordes_np,
    )
    return nombres_archivos, imagenes_np, mascaras_np, bordes_np.astype(bool)
