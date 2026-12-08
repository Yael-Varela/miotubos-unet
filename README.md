# Detección y Conteo Aproximado de Miotubos (Filtro Otsu + U-Net 2D)

Pipeline modular, reproducible y fácil de ejecutar en PyTorch + OpenCV para **detectar miotubos en imágenes de microscopía**, eliminar automáticamente el **borde oscuro del pozo** mediante umbralización de **Otsu acotado + dilatación**, estimar un **conteo aproximado de miotubos** por foto (mediante esqueletización y separación de uniones en "Y") y generar **comparaciones visuales ordenadas** junto con un visor interactivo (`reporte_visual.html`).

---

## Estructura del repositorio

```text
miotubos-unet/
├── Documento final Miotubos.pdf      # Reporte técnico final del proyecto
├── Miotubos presentacion final.pdf   # Presentación final del proyecto
├── ejecutar.py                       # Punto de entrada único con subcomandos claros en español
├── requirements.txt                  # Dependencias del entorno (PyTorch, OpenCV, NumPy, Pillow, Matplotlib)
├── miotubos/                         # Paquete modular con nombres descriptivos
│   ├── configuracion.py              # Constantes y parámetros por defecto
│   ├── utilidades.py                 # Lectura de imágenes/EXIF, semillas y JSON/CSV
│   ├── preprocesamiento.py           # Filtro Otsu + dilatación (borde de pozo) y canal de contraste local
│   ├── datos.py                      # Auditoría, particiones por pozo/placa sin fuga, YOLO, LabelMe y pseudo-máscaras
│   ├── aumentos.py                   # Data Augmentation coherente (imagen + máscara con INTER_NEAREST)
│   ├── linea_base.py                 # Línea base clásica (sin deep learning), ajustada solo en validación
│   ├── modelo_unet.py                # U-Net 2D (3 o 4 niveles, 1 o 2 canales), pérdida BCE + Dice + clDice + ignore-mask
│   ├── conteo.py                     # Histéresis, filtro de forma, modo híbrido y conteo por esqueleto (Rutovitz + poda)
│   ├── metricas.py                   # IoU, Dice/F1, Precisión, Recall y búsqueda de umbral solo en validación
│   ├── visualizacion.py              # Carpetas ordenadas (01_..07_), paneles comparativos, curvas y HTML interactivo
│   ├── labelme_ayuda.py              # Exportación de pre-anotaciones a formato LabelMe (.json)
│   └── registro.py                   # Registro histórico automático de experimentos (.md y .csv)
├── anotaciones_labelme/
│   └── finales/                      # 50 archivos .json revisados en LabelMe (Migue: 25, Ale: 25)
└── experimentos/
    ├── registro_experimentos.csv     # Tabla histórica comparativa de todas las etapas
    └── <experimento>/muestras*/      # 5 ejemplos visuales representativos por etapa
```

> Las imágenes originales (`vt/`, `subset_10GB*/`), archivos `.zip`, pesos `.pt` y paneles masivos quedan excluidos en `.gitignore` para mantener el repositorio ligero.

---

## Retroalimentación de los entregables

Dos mejoras clave incorporadas a lo largo del proyecto surgieron directamente de la retroalimentación proporcionada por los profesores en las entregas previas:
- **Etiquetado manual en LabelMe:** ampliación y corrección manual de 50 imágenes de entrenamiento para reducir el efecto de las anotaciones parciales.
- **Filtro de Otsu para el borde del pozo:** detección y eliminación automática de la orilla oscura del pozo antes de normalizar el contraste y evaluar el modelo.

---

## Progresión de resultados (76 fotos de prueba, `2592×1944`, cero fuga de datos)

Partición estricta por placa/pozo usando metadatos **EXIF** (Opción B): `178` entrenamiento (`Plate 1: A2, A3, B1, B3`), `52` validación (`Plate 1: A1`) y `76` prueba (`Plate 1: B2` + `Plate 2` completa).

| Experimento | Resolución | Cambios clave | LabelMe | Dice | IoU | Precisión | Recall | Conteo prom. |
|---|---|---|---:|---:|---:|---:|---:|---:|
| *Línea base clásica* | `1024×768` | Reglas clásicas + filtro Otsu | — | `0.1510` | `0.0817` | `0.1005` | `0.3034` | `~11.8` |
| `original_306_base` | `512×384` | U-Net 3 niv., filtro Otsu + aumentos | 0 | `0.2027` | `0.1128` | `0.1302` | `0.4567` | `~10.1` |
| `original_306_con_filtro` | `512×384` | + Histéresis 65% + filtro de forma | 0 | `0.1987` | `0.1103` | `0.1156` | `0.7082` | `~5.9` |
| `alta_res_1024_filtro` | `1024×768` | Alta resolución + `pos_weight<=4.5` + histéresis 75% | 0 | `0.3795` | `0.2342` | `0.3153` | `0.4764` | `~11.2` |
| **`con_labelme_1024`** | `1024×768` | + 50 fotos revisadas en LabelMe *(fiel a tramos)* | 50 | **`0.3954`** | **`0.2464`** | **`0.3411`** | `0.4705` | `~8.2` |
| `con_labelme_1024_hibrido` | `1024×768` | Semillas U-Net + reconstrucción sobre línea base | 50 | `0.2595` | `0.1491` | `0.1653` | `0.6042` | `~4.4` |
| **`unet_v2_4niv_cldice_pseudo`** | `1024×768` | **U-Net 4 niv. + 2º canal contraste + clDice + ignore-mask + pseudo-máscaras solo en `train` + esqueleto podado** | 50 | `0.2736` | `0.1585` | `0.1694` | **`0.7101`** | **`~11.7`** |

> **Nota de interpretación:** las anotaciones originales son parciales (rectángulos cortos sobre algunos tramos). Por ello `con_labelme_1024` maximiza el Dice numérico (`0.3954`) al imitar tramos cortos, mientras `unet_v2_4niv_cldice_pseudo` alcanza el mayor **Recall (`0.7101`, 2.3× la línea base)** y generaliza casi igual entre `Plate 1` (`0.7555`) y `Plate 2` (`0.7490`) trazando las uniones continuas alrededor de los lagos.

---

## Instalación rápida

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
unzip -q vt.zip 'vt/*' -d .
```

---

## Comandos principales

### 1. Entrenar y evaluar el experimento base (`1024×768`)
```bash
.venv/bin/python ejecutar.py todo \
  --experimento alta_res_1024_filtro \
  --ancho 1024 --alto 768 --lote 4 --tope-peso-positivo 4.5
```

### 2. Entrenar incorporando las 50 anotaciones de LabelMe
```bash
.venv/bin/python ejecutar.py todo \
  --experimento con_labelme_1024 \
  --carpeta-labelme anotaciones_labelme/finales \
  --ancho 1024 --alto 768 --lote 4 --tope-peso-positivo 4.5
```

### 3. Entrenar U-Net v2 (4 niveles + 2º canal contraste + clDice + pseudo-máscaras en `train`)
```bash
# Paso A: generar pseudo-máscaras continuas exclusivamente en train (val/test intocados)
.venv/bin/python ejecutar.py generar-pseudo-etiquetas \
  --experimento con_labelme_1024 \
  --destino experimentos/pseudo_etiquetas_train_hibrido

# Paso B: entrenar y evaluar U-Net v2 con conteo por esqueleto podado
.venv/bin/python ejecutar.py todo \
  --experimento unet_v2_4niv_cldice_pseudo \
  --carpeta-labelme anotaciones_labelme/finales \
  --carpeta-pseudo-mascaras experimentos/pseudo_etiquetas_train_hibrido \
  --ancho 1024 --alto 768 --lote 4 --profundidad 4 \
  --usar-canal-contraste --peso-cldice 0.20 --usar-ignore-mask --tope-peso-positivo 3.5
```

### 4. Predecir y contar miotubos en imágenes nuevas (ej. `subset_10GB`)
```bash
.venv/bin/python ejecutar.py predecir \
  --experimento unet_v2_4niv_cldice_pseudo \
  --entrada ruta/a/tus_imagenes \
  --incluir-baseline
```

---

## Carpetas de comparación generadas

Cada ejecución de `evaluar` o `predecir` produce subcarpetas sincronizadas por prefijo numérico (`001_`, `002_`, ...) y un visor autocontenido:
- **`reporte_visual.html`** — Visor en navegador con búsqueda, ordenamiento (conteo, Dice, borde de pozo) y filtros.
- **`resumen_conteos.csv`** — Tabla por imagen con conteo aproximado (ramas de esqueleto y regiones conectadas), borde Otsu y métricas.
- **`01_original/`**, **`02_filtrada_otsu/`**, **`03_borde_pozo_otsu/`**, **`04_resaltado_baseline/`**, **`05_resaltado_unet/`**, **`06_panel_comparativo/`** y **`07_detalle_filtro_otsu/`**.
