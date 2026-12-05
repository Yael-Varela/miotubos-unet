"""Configuración centralizada y valores por defecto del proyecto de miotubos.

Todos los nombres de constantes explican explícitamente qué controla cada parámetro.
"""
from __future__ import annotations

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIO_DATOS_DEFECTO = RAIZ_PROYECTO / "vt"
DIRECTORIO_EXPERIMENTOS_DEFECTO = RAIZ_PROYECTO / "experimentos"

# Semilla fija para garantizar reproducibilidad en particiones, aumentos y pesos iniciales.
SEMILLA_DEFECTO = 42

# Resolución de trabajo conservando la relación de aspecto 4:3 de las fotos 2592x1944.
ANCHO_TRABAJO_DEFECTO = 512
ALTO_TRABAJO_DEFECTO = 384

# Parámetros del filtro de borde de pozo (Otsu acotado + cierre morfológico + dilatación).
FACTOR_TOPE_OTSU_BORDE = 0.25            # Tope superior del umbral: 25% del percentil 99
FRACCION_AREA_MINIMA_BORDE = 0.01        # La región oscura debe cubrir al menos 1% de la foto
FRACCION_KERNEL_CIERRE_BORDE = 0.015     # Tamaño relativo del kernel de cierre morfológico
FRACCION_KERNEL_DILATACION_BORDE = 0.025 # Tamaño relativo del kernel de dilatación para cubrir el halo
ITERACIONES_DILATACION_BORDE = 1

# Parámetros de conteo aproximado y filtrado morfológico de miotubos.
# Un tramo de miotubo suele medir ~40x132 px (~5,280 px en 2592x1944).
FRACCION_AREA_MINIMA_MIOTUBO = 0.0005    # Descarta ruido y manchas pequeñas que no son miotubos
FRACCION_AREA_CRUCE_EXENTO = 0.0035      # Regiones muy grandes (cruces de miotubos) no requieren elongación alta
ELONGACION_MINIMA_MIOTUBO = 1.9          # Relación largo/ancho mínima para descartar puntos/burbujas redondas
FRACCION_LARGO_MINIMO_MIOTUBO = 0.025    # Eje mayor mínimo respecto al lado menor de la foto (~48 px en 1944p)
TAMANO_CIERRE_CONTEO_RELATIVO = 0.006    # Une pequeñas fracturas antes de contar cada miotubo
FACTOR_UMBRAL_BAJO_HISTERESIS = 0.75     # Umbral bajo = 75% del umbral alto (une cortes sin inflar bordes)

# Hiperparámetros por defecto para entrenamiento de la U-Net.
CANALES_BASE_UNET_DEFECTO = 16
TAMANO_LOTE_DEFECTO = 8
EPOCAS_MAXIMAS_DEFECTO = 45
PACIENCIA_EARLY_STOPPING_DEFECTO = 10
TASA_APRENDIZAJE_DEFECTO = 1e-3
PESO_PERDIDA_BCE_DEFECTO = 0.5
TOPE_PESO_POSITIVO_BCE_DEFECTO = 5.0     # Tope moderado para reducir "desbordes" hacia el fondo

# Extensiones de imagen aceptadas al predecir sobre carpetas nuevas.
EXTENSIONES_IMAGEN_VALIDAS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
