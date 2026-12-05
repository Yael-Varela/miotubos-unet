"""Registro histórico acumulado de experimentos para comparar resultados y elaborar el reporte.

Guarda automáticamente cada evaluación en:
  - `experimentos/registro_experimentos.csv` (tabla lista para Excel/Pandas)
  - `experimentos/registro_experimentos.md`  (tabla Markdown legible lista para copiar al reporte)

Nunca borra experimentos previos: si un identificador ya existe, actualiza solo esa fila;
si es un experimento o variante nueva, la agrega al historial.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from miotubos.utilidades import guardar_csv, leer_csv

COLUMNAS_REGISTRO = [
    "fecha_hora",
    "id_registro",
    "experimento",
    "particion",
    "resolucion",
    "filtro_otsu",
    "aumentos",
    "histeresis",
    "filtro_forma",
    "labelme_fotos",
    "mejor_epoca",
    "umbral_val",
    "unet_dice_micro",
    "unet_iou_micro",
    "unet_precision_micro",
    "unet_recall_micro",
    "unet_dice_macro_positivos",
    "conteo_prom_unet",
    "baseline_dice_micro",
    "baseline_recall_micro",
    "conteo_prom_baseline",
    "notas",
]


def _generar_tabla_markdown(filas: list[dict[str, Any]]) -> str:
    """Construye una tabla Markdown clara con la evolución de todos los experimentos."""
    lineas = [
        "# Historial comparativo de experimentos — Miotubos",
        "",
        "Registro automático acumulado de métricas en resolución original (`2592×1944`) y conteo aproximado por foto.",
        "",
        "| ID Experimento | Resolución | Otsu | Aumentos | Histéresis | Filtro forma | LabelMe | U-Net Dice | U-Net IoU | U-Net Prec. | U-Net Recall | Conteo U-Net | Baseline Dice | Notas |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for f in filas:
        lineas.append(
            f"| `{f['id_registro']}` | {f['resolucion']} | {f['filtro_otsu']} | {f['aumentos']} | "
            f"{f['histeresis']} | {f['filtro_forma']} | {f['labelme_fotos']} | "
            f"**{f['unet_dice_micro']}** | {f['unet_iou_micro']} | {f['unet_precision_micro']} | "
            f"**{f['unet_recall_micro']}** | ~{f['conteo_prom_unet']} | {f['baseline_dice_micro']} | {f['notas']} |"
        )
    lineas.append("")
    return "\n".join(lineas)


def registrar_resultado_experimento(
    carpeta_experimentos: Path,
    id_registro: str,
    metricas_finales: dict[str, Any],
    config_entrenamiento: dict[str, Any],
    notas: str = "",
) -> tuple[Path, Path]:
    """Agrega o actualiza una fila en el registro histórico CSV y Markdown."""
    carpeta_experimentos.mkdir(parents=True, exist_ok=True)
    ruta_csv = carpeta_experimentos / "registro_experimentos.csv"
    ruta_md = carpeta_experimentos / "registro_experimentos.md"

    filas_existentes: list[dict[str, Any]] = []
    if ruta_csv.exists():
        for fila in leer_csv(ruta_csv):
            filas_existentes.append({col: fila.get(col, "") for col in COLUMNAS_REGISTRO})

    unet_res = metricas_finales["unet_resolucion_original"]
    base_res = metricas_finales.get("linea_base_resolucion_original")
    dice_macro_pos = (
        round(float(unet_res["macro_con_miotubos"]["dice"]), 4)
        if unet_res.get("macro_con_miotubos")
        else ""
    )

    nueva_fila = {
        "fecha_hora": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "id_registro": id_registro,
        "experimento": metricas_finales.get("experimento", id_registro),
        "particion": metricas_finales.get("particion_evaluada", "test"),
        "resolucion": f"{config_entrenamiento.get('ancho_trabajo', '?')}x{config_entrenamiento.get('alto_trabajo', '?')}",
        "filtro_otsu": "Sí" if metricas_finales.get("usar_filtro_otsu", True) else "No",
        "aumentos": "Sí" if config_entrenamiento.get("usar_aumentos", True) else "No",
        "histeresis": "Sí" if metricas_finales.get("usar_histeresis", False) else "No",
        "filtro_forma": "Sí" if metricas_finales.get("filtrar_por_forma", False) else "No",
        "labelme_fotos": int(config_entrenamiento.get("imagenes_con_labelme", 0)),
        "mejor_epoca": metricas_finales.get("mejor_epoca", ""),
        "umbral_val": metricas_finales.get("umbral_validacion", ""),
        "unet_dice_micro": f"{unet_res['micro']['dice']:.4f}",
        "unet_iou_micro": f"{unet_res['micro']['iou']:.4f}",
        "unet_precision_micro": f"{unet_res['micro']['precision']:.4f}",
        "unet_recall_micro": f"{unet_res['micro']['recall']:.4f}",
        "unet_dice_macro_positivos": f"{dice_macro_pos:.4f}" if dice_macro_pos != "" else "",
        "conteo_prom_unet": f"{metricas_finales.get('conteo_promedio_unet', 0):.1f}",
        "baseline_dice_micro": f"{base_res['micro']['dice']:.4f}" if base_res else "-",
        "baseline_recall_micro": f"{base_res['micro']['recall']:.4f}" if base_res else "-",
        "conteo_prom_baseline": (
            f"{metricas_finales.get('conteo_promedio_baseline', 0):.1f}"
            if metricas_finales.get("conteo_promedio_baseline") is not None
            else "-"
        ),
        "notas": notas,
    }

    reemplazada = False
    for idx, fila in enumerate(filas_existentes):
        if fila["id_registro"] == id_registro:
            filas_existentes[idx] = nueva_fila
            reemplazada = True
            break
    if not reemplazada:
        filas_existentes.append(nueva_fila)

    guardar_csv(ruta_csv, filas_existentes)
    ruta_md.write_text(_generar_tabla_markdown(filas_existentes), encoding="utf-8")
    return ruta_csv, ruta_md
