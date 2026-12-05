#!/usr/bin/env python3
"""Punto de entrada principal y fácil de ejecutar para el proyecto de detección de miotubos.

Ejemplos rápidos de uso:
  1) Ejecutar TODO el experimento 1 (las ~306 fotos originales) en un solo comando:
       .venv/bin/python ejecutar.py todo --experimento original_306

  2) Ejecutar el experimento 2 incorporando tus anotaciones completas hechas con LabelMe:
       .venv/bin/python ejecutar.py todo --experimento con_labelme --carpeta-labelme mis_labelme

  3) Probar el modelo entrenado sobre una carpeta nueva o una foto individual (genera
     imágenes ordenadas: original, filtrada Otsu, borde de pozo, miotubos resaltados y HTML):
       .venv/bin/python ejecutar.py predecir --experimento original_306 --entrada ruta/fotos

  4) Exportar pre-anotaciones a formato LabelMe (anotaciones originales + propuestas U-Net):
       .venv/bin/python ejecutar.py exportar-labelme --experimento original_306 --destino mis_labelme --cantidad 24
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from miotubos.configuracion import (
    ALTO_TRABAJO_DEFECTO,
    ANCHO_TRABAJO_DEFECTO,
    CANALES_BASE_UNET_DEFECTO,
    DIRECTORIO_DATOS_DEFECTO,
    DIRECTORIO_EXPERIMENTOS_DEFECTO,
    ELONGACION_MINIMA_MIOTUBO,
    EPOCAS_MAXIMAS_DEFECTO,
    EXTENSIONES_IMAGEN_VALIDAS,
    PACIENCIA_EARLY_STOPPING_DEFECTO,
    SEMILLA_DEFECTO,
    TAMANO_LOTE_DEFECTO,
    TASA_APRENDIZAJE_DEFECTO,
    TOPE_PESO_POSITIVO_BCE_DEFECTO,
)
from miotubos.conteo import (
    binarizar_con_histeresis,
    contar_miotubos_aproximado,
    reconstruir_hibrido_unet_y_linea_base,
)
from miotubos.datos import (
    cargar_pares_preprocesados,
    leer_lista_particion,
    obtener_mascara_objetivo,
    preparar_y_auditar_dataset,
)
from miotubos.labelme_ayuda import exportar_preanotaciones_labelme
from miotubos.linea_base import ajustar_linea_base_en_validacion, segmentar_linea_base_clasica
from miotubos.metricas import (
    calcular_matriz_confusion_binaria,
    calcular_metricas_desde_conteos,
    resumir_metricas_conjunto,
)
from miotubos.modelo_unet import (
    cargar_modelo_unet_entrenado,
    entrenar_modelo_unet,
    predecir_probabilidades_lotes,
)
from miotubos.preprocesamiento import (
    aplicar_filtro_borde_pozo_y_normalizar,
    preparar_entrada_modelo,
)
from miotubos.registro import registrar_resultado_experimento
from miotubos.utilidades import (
    guardar_json,
    leer_csv,
    leer_imagen_grises,
    leer_json,
    leer_metadatos_exif_png,
    seleccionar_dispositivo,
)
from miotubos.visualizacion import (
    generar_reporte_html_comparativo,
    guardar_comparacion_imagen_ordenada,
    guardar_curvas_entrenamiento,
    guardar_panel_detalle_otsu,
)


def _resolver_directorio_experimento(args: argparse.Namespace) -> Path:
    """Devuelve la ruta `experimentos/<nombre>` (o una ruta directa si se pasa con separador)."""
    nombre = Path(args.experimento)
    if nombre.is_absolute() or len(nombre.parts) > 1:
        return nombre
    return Path(args.carpeta_experimentos) / nombre


def _cargar_manifiesto_como_diccionario(directorio_experimento: Path) -> dict[str, dict[str, str]]:
    """Indexa `manifiesto.csv` por nombre de archivo para consultas rápidas."""
    ruta_manifiesto = directorio_experimento / "manifiesto.csv"
    if not ruta_manifiesto.exists():
        return {}
    return {fila["archivo"]: fila for fila in leer_csv(ruta_manifiesto)}


def comando_preparar(args: argparse.Namespace) -> None:
    """Paso 1: Audita el dataset y crea las particiones fijas sin fuga de datos."""
    directorio_exp = _resolver_directorio_experimento(args)
    carpeta_labelme = Path(args.carpeta_labelme) if args.carpeta_labelme else None

    print(f"\n[1/4] Preparando y auditando dataset en: {directorio_exp}")
    auditoria = preparar_y_auditar_dataset(
        directorio_datos=Path(args.datos),
        directorio_experimento=directorio_exp,
        estrategia_particion=args.particion,
        fuente_mascaras=args.fuente_mascaras,
        carpeta_labelme=carpeta_labelme,
        modo_labelme=args.modo_labelme,
        semilla=args.semilla,
    )
    print(json.dumps(auditoria, indent=2, ensure_ascii=False))


def comando_baseline(args: argparse.Namespace) -> None:
    """Paso 2: Ajusta la línea base clásica (sin deep learning) usando solo validación."""
    directorio_exp = _resolver_directorio_experimento(args)
    auditoria = leer_json(directorio_exp / "auditoria.json")
    carpeta_labelme = Path(auditoria["carpeta_labelme"]) if auditoria.get("carpeta_labelme") else None

    print(f"\n[2/4] Ajustando línea base clásica en validación (Otsu={'SÍ' if not args.sin_filtro_otsu else 'NO'})...")
    _, imgs_val, mascaras_val, bordes_val = cargar_pares_preprocesados(
        directorio_datos=Path(args.datos),
        directorio_experimento=directorio_exp,
        nombre_particion="val",
        ancho_trabajo=args.ancho,
        alto_trabajo=args.alto,
        usar_filtro_otsu=not args.sin_filtro_otsu,
        fuente_mascaras=auditoria.get("fuente_mascaras", "labels"),
        carpeta_labelme=carpeta_labelme,
        modo_labelme=auditoria.get("modo_labelme") or "reemplazar",
    )

    resultado = ajustar_linea_base_en_validacion(
        imagenes_validacion=imgs_val,
        mascaras_validacion=mascaras_val,
        bordes_validacion=bordes_val,
        ancho_trabajo=args.ancho,
        alto_trabajo=args.alto,
        usar_filtro_otsu=not args.sin_filtro_otsu,
        directorio_experimento=directorio_exp,
    )
    print("Mejor configuración clásica encontrada en validación:")
    print(json.dumps(resultado["configuracion"], indent=2, ensure_ascii=False))
    print(
        f"  Val Dice (con miotubos): {resultado['metricas_validacion']['macro_con_miotubos']['dice']:.4f} | "
        f"Val Dice micro: {resultado['metricas_validacion']['micro']['dice']:.4f}"
    )


def comando_entrenar(args: argparse.Namespace) -> None:
    """Paso 3: Entrena la red U-Net desde cero con Data Augmentation y guarda curvas."""
    directorio_exp = _resolver_directorio_experimento(args)
    auditoria = leer_json(directorio_exp / "auditoria.json")
    carpeta_labelme = Path(auditoria["carpeta_labelme"]) if auditoria.get("carpeta_labelme") else None
    carpeta_pseudo = Path(args.carpeta_pseudo_mascaras) if getattr(args, "carpeta_pseudo_mascaras", None) else None
    fuente_mascaras = auditoria.get("fuente_mascaras", "labels")
    modo_labelme = auditoria.get("modo_labelme") or "reemplazar"
    usar_filtro_otsu = not args.sin_filtro_otsu

    dispositivo = seleccionar_dispositivo(args.dispositivo)
    print(f"\n[3/4] Cargando imágenes preprocesadas para entrenamiento en {dispositivo}...")

    _, imgs_train, mascaras_train, _ = cargar_pares_preprocesados(
        directorio_datos=Path(args.datos),
        directorio_experimento=directorio_exp,
        nombre_particion="train",
        ancho_trabajo=args.ancho,
        alto_trabajo=args.alto,
        usar_filtro_otsu=usar_filtro_otsu,
        fuente_mascaras=fuente_mascaras,
        carpeta_labelme=carpeta_labelme,
        modo_labelme=modo_labelme,
        carpeta_pseudo_mascaras=carpeta_pseudo,
    )
    # IMPORTANTE: val nunca recibe pseudo-mascaras (permanece 100% etiquetas humanas).
    _, imgs_val, mascaras_val, bordes_val = cargar_pares_preprocesados(
        directorio_datos=Path(args.datos),
        directorio_experimento=directorio_exp,
        nombre_particion="val",
        ancho_trabajo=args.ancho,
        alto_trabajo=args.alto,
        usar_filtro_otsu=usar_filtro_otsu,
        fuente_mascaras=fuente_mascaras,
        carpeta_labelme=carpeta_labelme,
        modo_labelme=modo_labelme,
        carpeta_pseudo_mascaras=None,
    )

    resumen = entrenar_modelo_unet(
        imagenes_entrenamiento=imgs_train,
        mascaras_entrenamiento=mascaras_train,
        imagenes_validacion=imgs_val,
        mascaras_validacion=mascaras_val,
        bordes_validacion=bordes_val,
        directorio_experimento=directorio_exp,
        dispositivo=dispositivo,
        ancho_trabajo=args.ancho,
        alto_trabajo=args.alto,
        usar_filtro_otsu=usar_filtro_otsu,
        usar_aumentos=not args.sin_aumentos,
        canales_base=args.canales_base,
        profundidad=args.profundidad,
        usar_canal_contraste=args.usar_canal_contraste,
        peso_cldice=args.peso_cldice,
        usar_ignore_mask=args.usar_ignore_mask,
        tamano_lote=args.lote,
        epocas_maximas=args.epocas,
        paciencia=args.paciencia,
        tasa_aprendizaje=args.lr,
        tope_peso_positivo=args.tope_peso_positivo,
        semilla=args.semilla,
        metadatos_extra={
            "estrategia_particion": auditoria.get("estrategia_particion"),
            "fuente_mascaras": fuente_mascaras,
            "carpeta_labelme": auditoria.get("carpeta_labelme"),
            "imagenes_con_labelme": auditoria.get("imagenes_con_labelme", 0),
            "carpeta_pseudo_mascaras_train": str(carpeta_pseudo) if carpeta_pseudo else None,
        },
    )

    historial = leer_json(directorio_exp / "historial_entrenamiento.json")
    guardar_curvas_entrenamiento(historial, directorio_exp / "curvas_entrenamiento.png")
    print("\nEntrenamiento finalizado:")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Curvas guardadas en: {directorio_exp / 'curvas_entrenamiento.png'}")


def comando_evaluar(args: argparse.Namespace) -> None:
    """Paso 4: Evalúa U-Net vs. Línea Base en prueba y genera comparaciones ordenadas + HTML."""
    directorio_exp = _resolver_directorio_experimento(args)
    directorio_datos = Path(args.datos)
    auditoria = leer_json(directorio_exp / "auditoria.json")
    manifiesto = _cargar_manifiesto_como_diccionario(directorio_exp)
    carpeta_labelme = Path(auditoria["carpeta_labelme"]) if auditoria.get("carpeta_labelme") else None
    fuente_mascaras = auditoria.get("fuente_mascaras", "labels")
    modo_labelme = auditoria.get("modo_labelme") or "reemplazar"

    dispositivo = seleccionar_dispositivo(args.dispositivo)
    modelo_unet, checkpoint = cargar_modelo_unet_entrenado(directorio_exp, dispositivo)
    config_unet = checkpoint["configuracion"]
    ancho_trabajo = int(config_unet["ancho_trabajo"])
    alto_trabajo = int(config_unet["alto_trabajo"])
    usar_filtro_otsu = bool(config_unet.get("usar_filtro_otsu", True))
    usar_canal_contraste = bool(config_unet.get("usar_canal_contraste", False))
    umbral_unet = float(checkpoint["mejor_umbral"])

    ruta_baseline = directorio_exp / "linea_base.json"
    info_baseline = leer_json(ruta_baseline) if ruta_baseline.exists() else None

    particion = args.particion_eval
    usar_histeresis = not getattr(args, "sin_histeresis", False)
    filtrar_por_forma = not getattr(args, "sin_filtro_forma", False)
    usar_conteo_esqueleto = not getattr(args, "sin_conteo_esqueleto", False)
    modo_hibrido = bool(getattr(args, "modo_hibrido", False))
    elongacion_minima = float(getattr(args, "elongacion_minima", ELONGACION_MINIMA_MIOTUBO))
    sufijo_eval = getattr(args, "sufijo_eval", "") or ""
    notas_registro = getattr(args, "notas", "") or ""

    if modo_hibrido and info_baseline is None:
        raise FileNotFoundError(
            "El modo híbrido requiere 'linea_base.json'. Ejecuta primero el paso 'baseline'."
        )

    nombres_archivos = leer_lista_particion(directorio_exp, particion)
    if args.limite:
        nombres_archivos = nombres_archivos[: args.limite]

    print(
        f"\n[4/4] Evaluando {len(nombres_archivos)} imágenes de '{particion}' "
        f"(Res={ancho_trabajo}x{alto_trabajo} | Histéresis={'SÍ' if usar_histeresis else 'NO'} | "
        f"Filtro forma={'SÍ' if filtrar_por_forma else 'NO'} | Híbrido={'SÍ' if modo_hibrido else 'NO'})..."
    )

    # Ordenar archivos por (placa, pozo, nombre) para que la inspección visual sea lógica y limpia.
    nombres_ordenados = sorted(
        nombres_archivos,
        key=lambda n: (
            manifiesto.get(n, {}).get("placa", ""),
            manifiesto.get(n, {}).get("pozo", ""),
            n,
        ),
    )

    nombre_carpeta_comp = f"comparaciones_{particion}{sufijo_eval}"
    carpeta_comparaciones = directorio_exp / nombre_carpeta_comp
    conteos_conf_unet_nativo: list[np.ndarray] = []
    conteos_conf_base_nativo: list[np.ndarray] = []
    registros_visuales: list[dict[str, Any]] = []
    rutas_detalle_otsu: list[str] = []
    max_detalles_otsu = 6
    total_ruido_descartado = 0

    tiempo_unet = 0.0
    tiempo_base = 0.0

    for indice, nombre in enumerate(nombres_ordenados, start=1):
        ruta_img = directorio_datos / "images" / nombre
        imagen_original = leer_imagen_grises(ruta_img)
        alto_orig, ancho_orig = imagen_original.shape

        img_trabajo, borde_trabajo, resultado_filtro = preparar_entrada_modelo(
            imagen_original,
            ancho_trabajo=ancho_trabajo,
            alto_trabajo=alto_trabajo,
            usar_filtro_otsu=usar_filtro_otsu,
        )

        mascara_real_orig, num_anotaciones_reales, uso_labelme = obtener_mascara_objetivo(
            directorio_datos=directorio_datos,
            nombre_archivo=nombre,
            alto_imagen=alto_orig,
            ancho_imagen=ancho_orig,
            fuente_mascaras=fuente_mascaras,
            carpeta_labelme=carpeta_labelme,
            modo_labelme=modo_labelme,
        )

        # Predicción Línea Base Clásica (si fue ajustada).
        conteo_base = None
        metricas_base_img = None
        pred_base_orig = None
        if info_baseline is not None:
            t1 = time.perf_counter()
            pred_base_trabajo = segmentar_linea_base_clasica(
                img_trabajo,
                info_baseline["configuracion"],
                mascara_borde_pozo=borde_trabajo,
            )
            tiempo_base += time.perf_counter() - t1

            pred_base_orig = cv2.resize(
                pred_base_trabajo.astype(np.uint8),
                (ancho_orig, alto_orig),
                interpolation=cv2.INTER_NEAREST,
            )
            pred_base_orig[resultado_filtro.mascara_borde_pozo] = 0
            conteo_base = contar_miotubos_aproximado(
                pred_base_orig,
                mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
                filtrar_por_forma=filtrar_por_forma,
                elongacion_minima=elongacion_minima,
                usar_conteo_esqueleto=usar_conteo_esqueleto,
            )
            conf_base = calcular_matriz_confusion_binaria(pred_base_orig, mascara_real_orig)
            conteos_conf_base_nativo.append(conf_base)
            metricas_base_img = calcular_metricas_desde_conteos(conf_base)

        # Predicción U-Net + histéresis opcional + restauración a resolución original (INTER_NEAREST).
        t0 = time.perf_counter()
        mapa_prob = predecir_probabilidades_lotes(
            modelo_unet,
            img_trabajo[None],
            dispositivo,
            tamano_lote=1,
            usar_canal_contraste=usar_canal_contraste,
            mascaras_borde_pozo=borde_trabajo[None],
        )[0]
        if usar_histeresis:
            pred_unet_trabajo = binarizar_con_histeresis(
                mapa_prob,
                umbral_alto=umbral_unet,
                mascara_borde_pozo=borde_trabajo,
            )
        else:
            pred_unet_trabajo = ((mapa_prob >= umbral_unet) & (~borde_trabajo)).astype(np.uint8)
        tiempo_unet += time.perf_counter() - t0

        pred_unet_orig = cv2.resize(
            pred_unet_trabajo.astype(np.uint8),
            (ancho_orig, alto_orig),
            interpolation=cv2.INTER_NEAREST,
        )
        pred_unet_orig[resultado_filtro.mascara_borde_pozo] = 0
        conteo_unet = contar_miotubos_aproximado(
            pred_unet_orig,
            mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
            filtrar_por_forma=filtrar_por_forma,
            elongacion_minima=elongacion_minima,
            usar_conteo_esqueleto=usar_conteo_esqueleto,
        )

        # Modo híbrido opcional: usa las detecciones seguras de U-Net como semillas sobre los caminos de la línea base.
        if modo_hibrido and pred_base_orig is not None:
            mascara_hibrida = reconstruir_hibrido_unet_y_linea_base(
                mascara_semillas_unet=conteo_unet.mascara_miotubos_limpia,
                mascara_caminos_linea_base=pred_base_orig,
                mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
            )
            conteo_unet = contar_miotubos_aproximado(
                mascara_hibrida,
                mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
                filtrar_por_forma=filtrar_por_forma,
                elongacion_minima=elongacion_minima,
                usar_conteo_esqueleto=usar_conteo_esqueleto,
            )

        total_ruido_descartado += conteo_unet.regiones_descartadas_ruido

        mascara_eval_unet = conteo_unet.mascara_miotubos_limpia if (filtrar_por_forma or modo_hibrido) else pred_unet_orig
        conf_unet = calcular_matriz_confusion_binaria(mascara_eval_unet, mascara_real_orig)
        conteos_conf_unet_nativo.append(conf_unet)
        metricas_unet_img = calcular_metricas_desde_conteos(conf_unet)

        info_foto = manifiesto.get(nombre, {})
        registro_img = guardar_comparacion_imagen_ordenada(
            indice_orden=indice,
            carpeta_comparaciones=carpeta_comparaciones,
            nombre_archivo=nombre,
            imagen_original=imagen_original,
            resultado_filtro=resultado_filtro,
            mapa_probabilidad_unet=mapa_prob,
            resultado_conteo_unet=conteo_unet,
            resultado_conteo_baseline=conteo_base,
            mascara_real=mascara_real_orig,
            conteo_anotaciones_reales=num_anotaciones_reales,
            metricas_unet_imagen=metricas_unet_img,
            metricas_baseline_imagen=metricas_base_img,
            placa=info_foto.get("placa", ""),
            pozo=info_foto.get("pozo", ""),
            uso_labelme=uso_labelme,
            nombre_metodo_principal="Hibrido U-Net+Base" if modo_hibrido else "U-Net",
        )
        registros_visuales.append(registro_img)

        # Guardar detalle del proceso Otsu en fotos que sí tengan borde de pozo (o las primeras 3).
        debe_guardar_detalle = (
            (resultado_filtro.tiene_borde_pozo and len(rutas_detalle_otsu) < max_detalles_otsu)
            or (indice <= 3 and len(rutas_detalle_otsu) < 3)
        )
        if debe_guardar_detalle:
            ruta_rel_otsu = f"07_detalle_filtro_otsu/{indice:03d}_{Path(nombre).stem}_otsu.png"
            guardar_panel_detalle_otsu(
                carpeta_comparaciones / ruta_rel_otsu,
                nombre_archivo=nombre,
                imagen_original=imagen_original,
                resultado_filtro=resultado_filtro,
                mascara_miotubos_unet=conteo_unet.mascara_miotubos_limpia,
            )
            rutas_detalle_otsu.append(ruta_rel_otsu)

        if indice % 20 == 0 or indice == len(nombres_ordenados):
            print(f"  Procesadas {indice}/{len(nombres_ordenados)} imágenes...", flush=True)

    resumen_unet = resumir_metricas_conjunto(conteos_conf_unet_nativo)
    resumen_baseline = (
        resumir_metricas_conjunto(conteos_conf_base_nativo) if conteos_conf_base_nativo else None
    )

    metricas_finales: dict[str, Any] = {
        "experimento": directorio_exp.name,
        "particion_evaluada": particion,
        "total_imagenes": len(nombres_ordenados),
        "mejor_epoca": int(checkpoint["mejor_epoca"]),
        "umbral_validacion": umbral_unet,
        "usar_filtro_otsu": usar_filtro_otsu,
        "usar_histeresis": usar_histeresis,
        "filtrar_por_forma": filtrar_por_forma,
        "modo_hibrido": modo_hibrido,
        "elongacion_minima": elongacion_minima if filtrar_por_forma else None,
        "regiones_ruido_descartadas_total": total_ruido_descartado,
        "conteo_promedio_unet": round(float(np.mean([r["conteo_unet"] for r in registros_visuales])), 2),
        "conteo_promedio_baseline": (
            round(float(np.mean([r["conteo_baseline"] for r in registros_visuales])), 2)
            if info_baseline is not None
            else None
        ),
        "tiempo_inferencia_segundos": {
            "unet": round(tiempo_unet, 3),
            "baseline": round(tiempo_base, 3) if info_baseline is not None else None,
        },
        "unet_resolucion_original": resumen_unet,
        "linea_base_resolucion_original": resumen_baseline,
    }
    guardar_json(directorio_exp / f"metricas_{particion}{sufijo_eval}.json", metricas_finales)

    # Actualizar el historial comparativo global (CSV y Markdown) para el reporte.
    id_registro = f"{directorio_exp.name}{sufijo_eval}"
    ruta_reg_csv, ruta_reg_md = registrar_resultado_experimento(
        carpeta_experimentos=Path(args.carpeta_experimentos),
        id_registro=id_registro,
        metricas_finales=metricas_finales,
        config_entrenamiento=config_unet,
        notas=notas_registro,
    )

    resumen_html = {
        "unet_dice_micro": resumen_unet["micro"]["dice"],
        "unet_recall_micro": resumen_unet["micro"]["recall"],
    }
    if resumen_baseline is not None:
        resumen_html["baseline_dice_micro"] = resumen_baseline["micro"]["dice"]

    ruta_html = generar_reporte_html_comparativo(
        carpeta_comparaciones=carpeta_comparaciones,
        registros_imagenes=registros_visuales,
        titulo_reporte=f"Comparación de miotubos — Experimento '{id_registro}' ({particion})",
        resumen_global=resumen_html,
        rutas_detalle_otsu=rutas_detalle_otsu,
    )

    print("\n=== RESULTADOS EN RESOLUCIÓN ORIGINAL (2592x1944) ===")
    print(
        f"  U-Net      -> Dice: {resumen_unet['micro']['dice']:.4f} | IoU: {resumen_unet['micro']['iou']:.4f} | "
        f"Precisión: {resumen_unet['micro']['precision']:.4f} | Recall: {resumen_unet['micro']['recall']:.4f} | "
        f"Conteo prom: ~{metricas_finales['conteo_promedio_unet']:.1f} miotubos/foto "
        f"(descartadas {total_ruido_descartado} manchas de ruido)"
    )
    if resumen_baseline is not None:
        print(
            f"  Línea base -> Dice: {resumen_baseline['micro']['dice']:.4f} | IoU: {resumen_baseline['micro']['iou']:.4f} | "
            f"Precisión: {resumen_baseline['micro']['precision']:.4f} | Recall: {resumen_baseline['micro']['recall']:.4f} | "
            f"Conteo prom: ~{metricas_finales['conteo_promedio_baseline']:.1f} miotubos/foto"
        )
    print(f"\nImágenes ordenadas y paneles guardados en: {carpeta_comparaciones}")
    print(f"Reporte visual HTML: {ruta_html}")
    print(f"Historial acumulado actualizado: {ruta_reg_md} y {ruta_reg_csv}")


def comando_predecir(args: argparse.Namespace) -> None:
    """Aplica el modelo entrenado + filtro Otsu + conteo a imágenes nuevas sin etiquetas."""
    directorio_exp = _resolver_directorio_experimento(args)
    ruta_entrada = Path(args.entrada)
    if not ruta_entrada.exists():
        raise FileNotFoundError(f"No existe la ruta de entrada: {ruta_entrada}")

    archivos = (
        [ruta_entrada]
        if ruta_entrada.is_file()
        else sorted(
            p for p in ruta_entrada.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN_VALIDAS
        )
    )
    if args.limite:
        archivos = archivos[: args.limite]
    if not archivos:
        raise ValueError(f"No se encontraron imágenes válidas en {ruta_entrada}")

    carpeta_salida = (
        Path(args.destino)
        if args.destino
        else directorio_exp / f"predicciones_{ruta_entrada.stem}"
    )

    dispositivo = seleccionar_dispositivo(args.dispositivo)
    modelo_unet, checkpoint = cargar_modelo_unet_entrenado(directorio_exp, dispositivo)
    config_unet = checkpoint["configuracion"]
    ancho_trabajo = int(config_unet["ancho_trabajo"])
    alto_trabajo = int(config_unet["alto_trabajo"])
    usar_canal_contraste = bool(config_unet.get("usar_canal_contraste", False))
    usar_filtro_otsu = not args.sin_filtro_otsu
    usar_conteo_esqueleto = not getattr(args, "sin_conteo_esqueleto", False)
    umbral_unet = float(checkpoint["mejor_umbral"])

    ruta_baseline = directorio_exp / "linea_base.json"
    modo_hibrido = bool(getattr(args, "modo_hibrido", False))
    info_baseline = (
        leer_json(ruta_baseline)
        if ((args.incluir_baseline or modo_hibrido) and ruta_baseline.exists())
        else None
    )
    if modo_hibrido and info_baseline is None:
        raise FileNotFoundError(
            "El modo híbrido requiere 'linea_base.json'. Ejecuta primero el paso 'baseline'."
        )

    print(
        f"\nProcesando {len(archivos)} imágenes nuevas con U-Net + filtro Otsu "
        f"(dispositivo: {dispositivo})..."
    )

    registros_visuales: list[dict[str, Any]] = []
    rutas_detalle_otsu: list[str] = []

    for indice, ruta_img in enumerate(archivos, start=1):
        imagen_original = leer_imagen_grises(ruta_img)
        alto_orig, ancho_orig = imagen_original.shape
        exif = leer_metadatos_exif_png(ruta_img)

        img_trabajo, borde_trabajo, resultado_filtro = preparar_entrada_modelo(
            imagen_original,
            ancho_trabajo=ancho_trabajo,
            alto_trabajo=alto_trabajo,
            usar_filtro_otsu=usar_filtro_otsu,
        )

        mapa_prob = predecir_probabilidades_lotes(
            modelo_unet,
            img_trabajo[None],
            dispositivo,
            tamano_lote=1,
            usar_canal_contraste=usar_canal_contraste,
            mascaras_borde_pozo=borde_trabajo[None],
        )[0]
        usar_histeresis = not getattr(args, "sin_histeresis", False)
        filtrar_por_forma = not getattr(args, "sin_filtro_forma", False)
        elongacion_minima = float(getattr(args, "elongacion_minima", ELONGACION_MINIMA_MIOTUBO))
        if usar_histeresis:
            pred_trabajo = binarizar_con_histeresis(
                mapa_prob,
                umbral_alto=umbral_unet,
                mascara_borde_pozo=borde_trabajo,
            )
        else:
            pred_trabajo = ((mapa_prob >= umbral_unet) & (~borde_trabajo)).astype(np.uint8)
        pred_orig = cv2.resize(
            pred_trabajo.astype(np.uint8),
            (ancho_orig, alto_orig),
            interpolation=cv2.INTER_NEAREST,
        )
        pred_orig[resultado_filtro.mascara_borde_pozo] = 0
        conteo_unet = contar_miotubos_aproximado(
            pred_orig,
            mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
            filtrar_por_forma=filtrar_por_forma,
            elongacion_minima=elongacion_minima,
            usar_conteo_esqueleto=usar_conteo_esqueleto,
        )

        conteo_base = None
        pred_base_orig = None
        if info_baseline is not None:
            pred_base_tr = segmentar_linea_base_clasica(
                img_trabajo, info_baseline["configuracion"], mascara_borde_pozo=borde_trabajo
            )
            pred_base_orig = cv2.resize(
                pred_base_tr.astype(np.uint8), (ancho_orig, alto_orig), interpolation=cv2.INTER_NEAREST
            )
            pred_base_orig[resultado_filtro.mascara_borde_pozo] = 0
            conteo_base = contar_miotubos_aproximado(
                pred_base_orig,
                mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
                usar_conteo_esqueleto=usar_conteo_esqueleto,
            )

        if modo_hibrido and pred_base_orig is not None:
            mascara_hibrida = reconstruir_hibrido_unet_y_linea_base(
                mascara_semillas_unet=conteo_unet.mascara_miotubos_limpia,
                mascara_caminos_linea_base=pred_base_orig,
                mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
            )
            conteo_unet = contar_miotubos_aproximado(
                mascara_hibrida,
                mascara_borde_pozo=resultado_filtro.mascara_borde_pozo,
                filtrar_por_forma=filtrar_por_forma,
                elongacion_minima=elongacion_minima,
                usar_conteo_esqueleto=usar_conteo_esqueleto,
            )

        registro = guardar_comparacion_imagen_ordenada(
            indice_orden=indice,
            carpeta_comparaciones=carpeta_salida,
            nombre_archivo=ruta_img.name,
            imagen_original=imagen_original,
            resultado_filtro=resultado_filtro,
            mapa_probabilidad_unet=mapa_prob,
            resultado_conteo_unet=conteo_unet,
            resultado_conteo_baseline=conteo_base if args.incluir_baseline else None,
            placa=exif["placa"] if exif["tiene_exif"] else "",
            pozo=exif["pozo"] if exif["tiene_exif"] else "",
            nombre_metodo_principal="Hibrido U-Net+Base" if modo_hibrido else "U-Net",
        )
        registros_visuales.append(registro)

        if resultado_filtro.tiene_borde_pozo and len(rutas_detalle_otsu) < 6:
            ruta_rel = f"07_detalle_filtro_otsu/{indice:03d}_{ruta_img.stem}_otsu.png"
            guardar_panel_detalle_otsu(
                carpeta_salida / ruta_rel,
                nombre_archivo=ruta_img.name,
                imagen_original=imagen_original,
                resultado_filtro=resultado_filtro,
                mascara_miotubos_unet=conteo_unet.mascara_miotubos_limpia,
            )
            rutas_detalle_otsu.append(ruta_rel)

        if indice % 20 == 0 or indice == len(archivos):
            print(f"  Procesadas {indice}/{len(archivos)} imágenes...", flush=True)

    ruta_html = generar_reporte_html_comparativo(
        carpeta_comparaciones=carpeta_salida,
        registros_imagenes=registros_visuales,
        titulo_reporte=f"Detección y conteo aproximado de miotubos — {ruta_entrada.name}",
        rutas_detalle_otsu=rutas_detalle_otsu,
    )
    print(f"\nListo. Resultados ordenados en: {carpeta_salida}")
    print(f"Tabla de conteos: {carpeta_salida / 'resumen_conteos.csv'}")
    print(f"Reporte visual HTML: {ruta_html}")


def comando_exportar_labelme(args: argparse.Namespace) -> None:
    """Genera archivos .json de LabelMe (anotaciones originales + propuestas U-Net)."""
    directorio_exp = _resolver_directorio_experimento(args)
    nombres_train = leer_lista_particion(directorio_exp, args.particion_origen)
    seleccionados = nombres_train[: args.cantidad]
    dispositivo = seleccionar_dispositivo(args.dispositivo)

    resumen = exportar_preanotaciones_labelme(
        directorio_datos=Path(args.datos),
        carpeta_destino_labelme=Path(args.destino),
        nombres_imagenes=seleccionados,
        directorio_experimento=directorio_exp if not args.solo_originales else None,
        dispositivo=dispositivo,
        incluir_propuestas_unet=not args.solo_originales,
    )
    print(
        f"\nSe exportaron {resumen['archivos_exportados']} archivos JSON para LabelMe en: "
        f"{resumen['carpeta_destino']}"
    )
    print(
        "Cuando termines de editar/agregar miotubos en LabelMe, corre el Experimento 2 así:\n"
        f"  .venv/bin/python ejecutar.py todo --experimento con_labelme --carpeta-labelme {args.destino}"
    )


def comando_probar_otsu(args: argparse.Namespace) -> None:
    """Prueba visualmente el filtro de Otsu + dilatación sobre una foto o carpeta."""
    ruta_entrada = Path(args.entrada)
    archivos = (
        [ruta_entrada]
        if ruta_entrada.is_file()
        else sorted(
            p for p in ruta_entrada.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN_VALIDAS
        )
    )
    if args.limite:
        archivos = archivos[: args.limite]

    carpeta_destino = Path(args.destino)
    carpeta_destino.mkdir(parents=True, exist_ok=True)
    resumen = []

    for indice, ruta_img in enumerate(archivos, start=1):
        img = leer_imagen_grises(ruta_img)
        resultado = aplicar_filtro_borde_pozo_y_normalizar(img, usar_filtro_otsu=True)
        ruta_panel = carpeta_destino / f"{indice:03d}_{ruta_img.stem}_otsu.png"
        guardar_panel_detalle_otsu(ruta_panel, ruta_img.name, img, resultado)
        info = {"archivo": ruta_img.name, **resultado.resumen_diccionario()}
        resumen.append(info)
        print(
            f"  [{indice:02d}/{len(archivos):02d}] {ruta_img.name} -> "
            f"borde_pozo={'SÍ' if resultado.tiene_borde_pozo else 'NO'} "
            f"({resultado.porcentaje_borde_pozo:.2f}%) | Otsu={resultado.umbral_otsu:.1f}, "
            f"Aplicado={resultado.umbral_aplicado:.1f}"
        )

    guardar_json(carpeta_destino / "resumen_otsu.json", resumen)
    print(f"\nGráficas del filtro Otsu guardadas en: {carpeta_destino}")


def comando_generar_pseudo_etiquetas(args: argparse.Namespace) -> None:
    """Genera pseudo-máscaras continuas híbridas EXCLUSIVAMENTE para el conjunto 'train' (cero fuga)."""
    directorio_exp = _resolver_directorio_experimento(args)
    directorio_datos = Path(args.datos)
    carpeta_destino = Path(args.destino)
    carpeta_destino.mkdir(parents=True, exist_ok=True)

    auditoria = leer_json(directorio_exp / "auditoria.json")
    carpeta_labelme = Path(auditoria["carpeta_labelme"]) if auditoria.get("carpeta_labelme") else None
    fuente_mascaras = auditoria.get("fuente_mascaras", "labels")
    modo_labelme = auditoria.get("modo_labelme") or "reemplazar"

    dispositivo = seleccionar_dispositivo(args.dispositivo)
    modelo_unet, checkpoint = cargar_modelo_unet_entrenado(directorio_exp, dispositivo)
    cfg = checkpoint["configuracion"]
    ancho_trabajo = int(cfg["ancho_trabajo"])
    alto_trabajo = int(cfg["alto_trabajo"])
    usar_filtro_otsu = bool(cfg.get("usar_filtro_otsu", True))
    usar_canal_contraste = bool(cfg.get("usar_canal_contraste", False))
    umbral_unet = float(checkpoint["mejor_umbral"])

    info_baseline = leer_json(directorio_exp / "linea_base.json")
    nombres_train = leer_lista_particion(directorio_exp, "train")

    print(
        f"\nGenerando pseudo-máscaras continuas híbridas SOLO para {len(nombres_train)} fotos de 'train' "
        f"(desde '{directorio_exp.name}' -> {carpeta_destino})..."
    )

    areas_antes = []
    areas_despues = []

    for idx, nombre in enumerate(nombres_train, start=1):
        img_orig = leer_imagen_grises(directorio_datos / "images" / nombre)
        alto_orig, ancho_orig = img_orig.shape
        mascara_humana, _, _ = obtener_mascara_objetivo(
            directorio_datos=directorio_datos,
            nombre_archivo=nombre,
            alto_imagen=alto_orig,
            ancho_imagen=ancho_orig,
            fuente_mascaras=fuente_mascaras,
            carpeta_labelme=carpeta_labelme,
            modo_labelme=modo_labelme,
        )
        areas_antes.append(float(mascara_humana.mean() * 100.0))

        # No sobrescribir las 3 máscaras atípicas gigantes ni fotos sin ninguna marca humana.
        if not np.any(mascara_humana) or float(mascara_humana.mean()) > 0.20:
            mascara_pseudo = mascara_humana
        else:
            img_tr, borde_tr, res_filtro = preparar_entrada_modelo(
                img_orig, ancho_trabajo, alto_trabajo, usar_filtro_otsu=usar_filtro_otsu
            )
            prob = predecir_probabilidades_lotes(
                modelo_unet,
                img_tr[None],
                dispositivo,
                tamano_lote=1,
                usar_canal_contraste=usar_canal_contraste,
                mascaras_borde_pozo=borde_tr[None],
            )[0]
            pred_unet_tr = binarizar_con_histeresis(prob, umbral_alto=umbral_unet, mascara_borde_pozo=borde_tr)
            pred_unet_orig = cv2.resize(
                pred_unet_tr.astype(np.uint8), (ancho_orig, alto_orig), interpolation=cv2.INTER_NEAREST
            )
            pred_unet_orig[res_filtro.mascara_borde_pozo] = 0
            semillas_unet = contar_miotubos_aproximado(
                pred_unet_orig,
                mascara_borde_pozo=res_filtro.mascara_borde_pozo,
                filtrar_por_forma=True,
                usar_conteo_esqueleto=False,
            ).mascara_miotubos_limpia

            # Usar tanto las anotaciones humanas como las detecciones seguras de U-Net como semillas.
            semillas_combinadas = np.maximum(mascara_humana, semillas_unet)

            pred_base_tr = segmentar_linea_base_clasica(
                img_tr, info_baseline["configuracion"], mascara_borde_pozo=borde_tr
            )
            pred_base_orig = cv2.resize(
                pred_base_tr.astype(np.uint8), (ancho_orig, alto_orig), interpolation=cv2.INTER_NEAREST
            )
            pred_base_orig[res_filtro.mascara_borde_pozo] = 0

            hibrida = reconstruir_hibrido_unet_y_linea_base(
                mascara_semillas_unet=semillas_combinadas,
                mascara_caminos_linea_base=pred_base_orig,
                mascara_borde_pozo=res_filtro.mascara_borde_pozo,
            )
            mascara_pseudo = np.maximum(mascara_humana, hibrida)

        areas_despues.append(float(mascara_pseudo.mean() * 100.0))
        cv2.imwrite(str(carpeta_destino / nombre), (mascara_pseudo > 0).astype(np.uint8) * 255)
        if idx % 30 == 0 or idx == len(nombres_train):
            print(f"  Procesadas {idx}/{len(nombres_train)} fotos de train...", flush=True)

    resumen_pseudo = {
        "experimento_origen": directorio_exp.name,
        "particion": "train_exclusivamente",
        "total_mascaras_generadas": len(nombres_train),
        "area_miotubo_antes_porciento": round(float(np.mean(areas_antes)), 3),
        "area_miotubo_despues_porciento": round(float(np.mean(areas_despues)), 3),
        "nota": "Generadas solo sobre train para enseñar continuidad en uniones alrededor de lagos; val y test permanecen 100% etiquetas humanas.",
    }
    guardar_json(carpeta_destino / "resumen_pseudo_etiquetas.json", resumen_pseudo)
    print(json.dumps(resumen_pseudo, indent=2, ensure_ascii=False))


def comando_todo(args: argparse.Namespace) -> None:
    """Ejecuta el flujo completo de principio a fin en un solo comando."""
    comando_preparar(args)
    comando_baseline(args)
    comando_entrenar(args)
    args.particion_eval = "test"
    args.limite = None
    comando_evaluar(args)


def construir_parser() -> argparse.ArgumentParser:
    """Define todos los subcomandos claros y legibles en español."""
    parser = argparse.ArgumentParser(
        description="Pipeline legible para detectar y contar aproximadamente miotubos con filtro Otsu + U-Net.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--datos",
        default=str(DIRECTORIO_DATOS_DEFECTO),
        help="Carpeta raíz del dataset etiquetado (debe contener images/, labels/ y masks_png/).",
    )
    parser.add_argument(
        "--carpeta-experimentos",
        default=str(DIRECTORIO_EXPERIMENTOS_DEFECTO),
        help="Carpeta donde se guardan todos los experimentos.",
    )

    subcomandos = parser.add_subparsers(dest="comando", required=True)

    def agregar_args_comunes_exp(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--experimento",
            default="original_306",
            help="Nombre del experimento (ej. 'original_306' o 'con_labelme').",
        )
        sub.add_argument(
            "--dispositivo",
            default="auto",
            choices=["auto", "cuda", "mps", "cpu"],
            help="Hardware a utilizar (auto elige GPU CUDA si está disponible).",
        )

    def agregar_args_datos(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--particion",
            default="pozo",
            choices=["pozo", "placa", "grupos_auto"],
            help="Cómo dividir sin fuga de datos: 'pozo' (Opción B, 178/52/76), 'placa' (Opción A, 274/32) o 'grupos_auto'.",
        )
        sub.add_argument(
            "--fuente-mascaras",
            default="labels",
            choices=["labels", "masks_png"],
            help="'labels' regenera máscaras desde YOLO sin perder bordes; 'masks_png' lee las máscaras pre-generadas.",
        )
        sub.add_argument(
            "--carpeta-labelme",
            default=None,
            help="Carpeta opcional con archivos .json editados en LabelMe (Experimento 2).",
        )
        sub.add_argument(
            "--modo-labelme",
            default="reemplazar",
            choices=["reemplazar", "combinar"],
            help="'reemplazar' usa el JSON de LabelMe como máscara completa; 'combinar' lo une con la máscara original.",
        )
        sub.add_argument("--semilla", type=int, default=SEMILLA_DEFECTO, help="Semilla aleatoria reproducible.")

    def agregar_args_modelo(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--ancho", type=int, default=ANCHO_TRABAJO_DEFECTO, help="Ancho de trabajo para los modelos.")
        sub.add_argument("--alto", type=int, default=ALTO_TRABAJO_DEFECTO, help="Alto de trabajo para los modelos.")
        sub.add_argument(
            "--sin-filtro-otsu",
            action="store_true",
            help="Desactiva el filtro de borde del pozo (Otsu + dilatación) para comparar.",
        )

    def agregar_args_entrenamiento(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--sin-aumentos",
            action="store_true",
            help="Entrena sin Data Augmentation (útil para comparar su impacto).",
        )
        sub.add_argument("--canales-base", type=int, default=CANALES_BASE_UNET_DEFECTO, help="Canales iniciales de la U-Net.")
        sub.add_argument("--lote", type=int, default=TAMANO_LOTE_DEFECTO, help="Tamaño de lote (batch size).")
        sub.add_argument("--epocas", type=int, default=EPOCAS_MAXIMAS_DEFECTO, help="Número máximo de épocas.")
        sub.add_argument("--paciencia", type=int, default=PACIENCIA_EARLY_STOPPING_DEFECTO, help="Épocas sin mejora para parada temprana.")
        sub.add_argument("--lr", type=float, default=TASA_APRENDIZAJE_DEFECTO, help="Tasa de aprendizaje inicial.")
        sub.add_argument(
            "--tope-peso-positivo",
            type=float,
            default=TOPE_PESO_POSITIVO_BCE_DEFECTO,
            help="Tope máximo para el peso positivo de BCE (valores moderados reducen desbordes).",
        )
        sub.add_argument(
            "--profundidad",
            type=int,
            default=3,
            choices=[3, 4],
            help="Niveles de reducción de la U-Net (4 duplica el campo receptivo para ver lagos completos).",
        )
        sub.add_argument(
            "--usar-canal-contraste",
            action="store_true",
            help="Agrega un 2º canal de entrada con el mapa de contraste local oscuro (caminos continuos).",
        )
        sub.add_argument(
            "--peso-cldice",
            type=float,
            default=0.0,
            help="Peso de la pérdida clDice (Centerline Dice, ej. 0.20) que penaliza cortes en tubos.",
        )
        sub.add_argument(
            "--usar-ignore-mask",
            action="store_true",
            help="Reduce la penalización BCE en píxeles oscuros sin anotar (posibles miotubos no etiquetados).",
        )
        sub.add_argument(
            "--carpeta-pseudo-mascaras",
            default=None,
            help="Carpeta opcional con pseudo-máscaras continuas generadas SOLO para entrenamiento (val/test intocados).",
        )

    def agregar_args_postproceso(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--sin-histeresis",
            action="store_true",
            help="Desactiva el doble umbral con histéresis y usa umbral único simple.",
        )
        sub.add_argument(
            "--sin-filtro-forma",
            action="store_true",
            help="Desactiva el filtro de elongación/forma de tubo (solo filtra por área).",
        )
        sub.add_argument(
            "--sin-conteo-esqueleto",
            action="store_true",
            help="Desactiva el conteo por ramas de esqueleto y cuenta solo regiones conectadas.",
        )
        sub.add_argument(
            "--elongacion-minima",
            type=float,
            default=ELONGACION_MINIMA_MIOTUBO,
            help="Relación largo/ancho mínima para considerar una región mediana como miotubo.",
        )
        sub.add_argument(
            "--modo-hibrido",
            action="store_true",
            help="Combina U-Net como semilla segura con los caminos continuos de la línea base clásica.",
        )
        sub.add_argument(
            "--sufijo-eval",
            default="",
            help="Sufijo opcional para guardar otra evaluación sin sobrescribir la anterior (ej. '_con_filtro').",
        )
        sub.add_argument(
            "--notas",
            default="",
            help="Nota descriptiva breve que se guarda en experimentos/registro_experimentos.md.",
        )

    # Subcomando: todo (un solo comando para correr el pipeline completo)
    p_todo = subcomandos.add_parser("todo", help="Ejecuta preparar -> baseline -> entrenar -> evaluar en un solo paso.")
    agregar_args_comunes_exp(p_todo)
    agregar_args_datos(p_todo)
    agregar_args_modelo(p_todo)
    agregar_args_entrenamiento(p_todo)
    agregar_args_postproceso(p_todo)
    p_todo.set_defaults(funcion=comando_todo)

    # Subcomando: preparar
    p_prep = subcomandos.add_parser("preparar", help="Audita el dataset y genera particiones sin fuga de datos.")
    agregar_args_comunes_exp(p_prep)
    agregar_args_datos(p_prep)
    p_prep.set_defaults(funcion=comando_preparar)

    # Subcomando: baseline
    p_base = subcomandos.add_parser("baseline", help="Ajusta la línea base clásica (sin deep learning) en validación.")
    agregar_args_comunes_exp(p_base)
    agregar_args_modelo(p_base)
    p_base.set_defaults(funcion=comando_baseline)

    # Subcomando: entrenar
    p_ent = subcomandos.add_parser("entrenar", help="Entrena la U-Net desde cero con aumento de datos.")
    agregar_args_comunes_exp(p_ent)
    agregar_args_modelo(p_ent)
    agregar_args_entrenamiento(p_ent)
    p_ent.add_argument("--semilla", type=int, default=SEMILLA_DEFECTO, help="Semilla aleatoria.")
    p_ent.set_defaults(funcion=comando_entrenar)

    # Subcomando: evaluar
    p_eval = subcomandos.add_parser("evaluar", help="Evalúa U-Net y baseline, cuenta miotubos y ordena comparaciones visuales.")
    agregar_args_comunes_exp(p_eval)
    p_eval.add_argument(
        "--particion-eval",
        default="test",
        choices=["test", "val", "train"],
        help="Partición a evaluar y visualizar.",
    )
    p_eval.add_argument("--limite", type=int, default=None, help="Límite opcional de imágenes a evaluar.")
    agregar_args_postproceso(p_eval)
    p_eval.set_defaults(funcion=comando_evaluar)

    # Subcomando: predecir
    p_pred = subcomandos.add_parser("predecir", help="Detecta y cuenta miotubos en imágenes nuevas (con comparaciones ordenadas).")
    agregar_args_comunes_exp(p_pred)
    p_pred.add_argument("--entrada", required=True, help="Imagen individual o carpeta con imágenes nuevas.")
    p_pred.add_argument("--destino", default=None, help="Carpeta de salida (por defecto dentro del experimento).")
    p_pred.add_argument("--limite", type=int, default=None, help="Límite opcional de imágenes a procesar.")
    p_pred.add_argument("--sin-filtro-otsu", action="store_true", help="Desactiva el filtro de borde del pozo.")
    p_pred.add_argument("--incluir-baseline", action="store_true", help="También corre la línea base para comparar.")
    agregar_args_postproceso(p_pred)
    p_pred.set_defaults(funcion=comando_predecir)

    # Subcomando: exportar-labelme
    p_lm = subcomandos.add_parser("exportar-labelme", help="Genera archivos .json listos para abrir y completar en LabelMe.")
    agregar_args_comunes_exp(p_lm)
    p_lm.add_argument("--destino", default="anotaciones_labelme", help="Carpeta donde guardar los .json de LabelMe.")
    p_lm.add_argument("--cantidad", type=int, default=24, help="Cantidad de imágenes de entrenamiento a exportar.")
    p_lm.add_argument("--particion-origen", default="train", choices=["train", "val", "test"], help="Partición de donde tomar las fotos.")
    p_lm.add_argument("--solo-originales", action="store_true", help="Exporta solo las marcas originales sin propuestas de U-Net.")
    p_lm.set_defaults(funcion=comando_exportar_labelme)

    # Subcomando: generar-pseudo-etiquetas
    p_ps = subcomandos.add_parser(
        "generar-pseudo-etiquetas",
        help="Genera pseudo-máscaras continuas híbridas SOLO para train (val/test quedan intactos).",
    )
    agregar_args_comunes_exp(p_ps)
    p_ps.add_argument(
        "--destino",
        default="experimentos/pseudo_etiquetas_train_hibrido",
        help="Carpeta donde guardar las pseudo-máscaras continuas de train.",
    )
    p_ps.set_defaults(funcion=comando_generar_pseudo_etiquetas)

    # Subcomando: probar-otsu
    p_otsu = subcomandos.add_parser("probar-otsu", help="Genera gráficas paso a paso del filtro Otsu + dilatación.")
    p_otsu.add_argument("--entrada", required=True, help="Imagen o carpeta de imágenes a probar.")
    p_otsu.add_argument("--destino", default="experimentos/prueba_otsu", help="Carpeta donde guardar las gráficas.")
    p_otsu.add_argument("--limite", type=int, default=10, help="Máximo de imágenes a graficar.")
    p_otsu.set_defaults(funcion=comando_probar_otsu)

    return parser


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    args.funcion(args)


if __name__ == "__main__":
    main()
