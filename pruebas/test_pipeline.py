"""Pruebas automatizadas del pipeline de segmentación y conteo de miotubos.

Verifica:
1. Filtro de borde del pozo (Otsu + dilatación): elimina bordes oscuros sin recortar
   imágenes limpias del centro del pozo, y mejora el contraste de la región válida.
2. Partición sin fuga de datos (por pozo y por placa): ningún pozo o duplicado se cruza.
3. Carga de anotaciones de LabelMe (polígonos y rectángulos) en modo reemplazar y combinar.
4. Data augmentation coherente: mantiene los valores discretos {0, 1} en las máscaras.
5. Conteo aproximado de miotubos: cuenta componentes reales, ignora ruido diminuto y
   suprime falsos positivos sobre el borde del pozo.
6. Métricas binarias y búsqueda de umbral sin recompensar predicciones vacías.
7. Arquitectura U-Net: acepta tamaños pares e impares y produce salidas finitas.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from miotubos.aumentos import aplicar_aumentos_entrenamiento
from miotubos.conteo import (
    binarizar_con_histeresis,
    contar_miotubos_aproximado,
    contar_ramas_esqueleto,
    reconstruir_hibrido_unet_y_linea_base,
)
from miotubos.datos import construir_mascara_desde_labelme, preparar_y_auditar_dataset
from miotubos.metricas import (
    buscar_mejor_umbral_validacion,
    calcular_matriz_confusion_binaria,
    calcular_metricas_desde_conteos,
)
from miotubos.modelo_unet import UNetMiotubos, calcular_perdida_cldice, calcular_perdida_segmentacion
from miotubos.preprocesamiento import (
    aplicar_filtro_borde_pozo_y_normalizar,
    calcular_mapa_contraste_local,
)
from miotubos.registro import registrar_resultado_experimento


class PruebasPipelineMiotubos(unittest.TestCase):
    def test_filtro_otsu_detecta_borde_pozo_y_preserva_centro(self) -> None:
        # Imagen sintética con fondo gris claro (170) y pared negra del pozo en la esquina superior izquierda.
        imagen_con_borde = np.full((200, 260), 170, dtype=np.uint8)
        yy, xx = np.ogrid[:200, :260]
        pared_pozo = (xx + yy) < 90  # Esquina oscura tocando ambos bordes (>1% del área)
        imagen_con_borde[pared_pozo] = 8
        # Un miotubo oscuro en el centro del pozo (NO toca ningún borde).
        imagen_con_borde[110:122, 130:210] = 95

        resultado = aplicar_filtro_borde_pozo_y_normalizar(imagen_con_borde, usar_filtro_otsu=True)
        self.assertTrue(resultado.tiene_borde_pozo)
        # La esquina del pozo debe estar marcada como borde y puesta en 0.
        self.assertTrue(resultado.mascara_borde_pozo[5, 5])
        self.assertEqual(resultado.imagen_filtrada_uint8[5, 5], 0)
        # El miotubo central NO debe ser eliminado por el filtro de borde.
        self.assertFalse(resultado.mascara_borde_pozo[115, 170])

        # Imagen limpia sin borde del pozo (solo fondo y miotubo interno).
        imagen_limpia = np.full((200, 260), 170, dtype=np.uint8)
        imagen_limpia[100:112, 80:170] = 110
        resultado_limpio = aplicar_filtro_borde_pozo_y_normalizar(imagen_limpia, usar_filtro_otsu=True)
        self.assertFalse(resultado_limpio.tiene_borde_pozo)
        self.assertEqual(resultado_limpio.porcentaje_borde_pozo, 0.0)

    def test_filtro_otsu_imagen_constante_es_finita(self) -> None:
        imagen_constante = np.full((64, 64), 120, dtype=np.uint8)
        resultado = aplicar_filtro_borde_pozo_y_normalizar(imagen_constante, usar_filtro_otsu=True)
        self.assertTrue(np.isfinite(resultado.imagen_filtrada_float).all())
        self.assertTrue(((resultado.imagen_filtrada_float >= 0) & (resultado.imagen_filtrada_float <= 1)).all())

    def test_conteo_aproximado_descarta_ruido_redondo_y_borde(self) -> None:
        mascara = np.zeros((200, 200), dtype=np.uint8)
        # 2 miotubos reales (alargados, elongación > 5).
        mascara[40:52, 30:120] = 1
        mascara[130:142, 70:170] = 1
        # 1 mancha redonda mediana (burbuja/célula, 10x10 = 100 px, elongación = 1.0 -> debe descartarse).
        mascara[80:90, 20:30] = 1
        # 1 mota de ruido diminuta (2x2 = 4 px).
        mascara[10:12, 180:182] = 1
        # 1 falso positivo sobre el borde del pozo.
        mascara[0:30, 0:30] = 1
        borde = np.zeros((200, 200), dtype=bool)
        borde[0:35, 0:35] = True

        conteo = contar_miotubos_aproximado(mascara, mascara_borde_pozo=borde, filtrar_por_forma=True)
        self.assertEqual(conteo.conteo_aproximado, 2)
        self.assertEqual(len(conteo.centros_miotubos), 2)
        self.assertEqual(int(conteo.mascara_miotubos_limpia[5, 5]), 0)
        self.assertEqual(int(conteo.mascara_miotubos_limpia[85, 25]), 0)

    def test_histeresis_reconecta_tramo_cortado_y_descarta_ruido_aislado(self) -> None:
        probabilidad = np.zeros((60, 120), dtype=np.float32)
        # Un miotubo con extremos seguros (0.7) unidos por un tramo central tenue (0.32).
        probabilidad[25:31, 10:40] = 0.70
        probabilidad[25:31, 40:60] = 0.32
        probabilidad[25:31, 60:95] = 0.70
        # Un punto de ruido aislado de baja probabilidad (0.35) que NO debe sobrevivir.
        probabilidad[5:12, 100:108] = 0.35

        mascara = binarizar_con_histeresis(probabilidad, umbral_alto=0.50, umbral_bajo=0.28)
        # El puente central debe quedar conectado (valor 1) y el punto aislado debe ser 0.
        self.assertEqual(int(mascara[28, 50]), 1)
        self.assertEqual(int(mascara[8, 104]), 0)

    def test_hibrido_conserva_camino_conectado_y_descarta_ruido_baseline(self) -> None:
        semillas_unet = np.zeros((100, 140), dtype=np.uint8)
        caminos_base = np.zeros((100, 140), dtype=np.uint8)
        # Miotubo largo completo en la línea base, pero cortado en dos pastillas en U-Net.
        caminos_base[40:48, 15:115] = 1
        semillas_unet[40:48, 20:42] = 1
        semillas_unet[40:48, 85:108] = 1
        # Falso positivo aislado de la línea base que U-Net NO detectó.
        caminos_base[75:88, 95:125] = 1

        hibrido = reconstruir_hibrido_unet_y_linea_base(semillas_unet, caminos_base)
        # Debe unir el tramo central (x=60) y eliminar el falso positivo aislado (y=80, x=110).
        self.assertEqual(int(hibrido[44, 60]), 1)
        self.assertEqual(int(hibrido[80, 110]), 0)

    def test_aumentos_preservan_mascara_binaria(self) -> None:
        imagen = np.random.rand(128, 160).astype(np.float32)
        mascara = np.zeros((128, 160), dtype=np.float32)
        mascara[40:60, 50:110] = 1.0

        for _ in range(10):
            img_aug, mask_aug = aplicar_aumentos_entrenamiento(imagen, mascara)
            self.assertEqual(img_aug.shape, imagen.shape)
            self.assertEqual(mask_aug.shape, mascara.shape)
            self.assertTrue(set(np.unique(mask_aug)).issubset({0.0, 1.0}))
            self.assertTrue(((img_aug >= 0.0) & (img_aug <= 1.0)).all())

    def test_lectura_anotaciones_labelme(self) -> None:
        ejemplo_labelme = {
            "version": "5.5.0",
            "shapes": [
                {
                    "label": "miotubo",
                    "shape_type": "polygon",
                    "points": [[10, 10], [60, 10], [60, 25], [10, 25]],
                },
                {
                    "label": "miotubo",
                    "shape_type": "rectangle",
                    "points": [[80, 50], [120, 70]],
                },
            ],
            "imageHeight": 100,
            "imageWidth": 150,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            ruta_json = Path(tmpdir) / "foto.json"
            ruta_json.write_text(json.dumps(ejemplo_labelme), encoding="utf-8")
            mascara, cantidad = construir_mascara_desde_labelme(ruta_json, alto_imagen=100, ancho_imagen=150)
            self.assertEqual(cantidad, 2)
            self.assertEqual(int(mascara[15, 30]), 1)
            self.assertEqual(int(mascara[60, 100]), 1)
            self.assertEqual(int(mascara[90, 140]), 0)

    def test_metricas_y_busqueda_umbral(self) -> None:
        real = np.array([1, 1, 0, 0])
        pred = np.array([1, 0, 1, 0])
        m = calcular_metricas_desde_conteos(calcular_matriz_confusion_binaria(pred, real))
        self.assertAlmostEqual(m["dice"], 0.5)
        self.assertAlmostEqual(m["iou"], 1.0 / 3.0)

        # Tres imágenes vacías no deben opacar la única imagen con miotubo al elegir umbral.
        mascaras_reales = np.array([[[1, 0]], [[0, 0]], [[0, 0]], [[0, 0]]], dtype=np.uint8)
        probabilidades = np.array([[[0.3, 0.2]], [[0.2, 0.2]], [[0.2, 0.2]], [[0.2, 0.2]]])
        elegido = buscar_mejor_umbral_validacion(probabilidades, mascaras_reales)
        self.assertEqual(elegido["umbral"], 0.3)
        self.assertEqual(elegido["metricas"]["macro_con_miotubos"]["dice"], 1.0)

    def test_unet_acepta_dimensiones_pares_e_impares(self) -> None:
        for profundidad, canales_in in [(3, 1), (4, 2)]:
            modelo = UNetMiotubos(canales_base=8, canales_entrada=canales_in, profundidad=profundidad).eval()
            with torch.no_grad():
                for alto, ancho in [(64, 96), (65, 97)]:
                    salida = modelo(torch.zeros(2, canales_in, alto, ancho))
                    self.assertEqual(tuple(salida.shape), (2, 1, alto, ancho))
                    self.assertTrue(torch.isfinite(salida).all())

    def test_conteo_esqueleto_separa_union_en_y(self) -> None:
        # Crear una unión en "Y" de 3 ramas largas conectadas (1 sola región conectada, pero 3 ramas).
        mascara = np.zeros((200, 200), dtype=np.uint8)
        import cv2

        cv2.line(mascara, (100, 100), (100, 185), color=1, thickness=7)  # Tronco inferior
        cv2.line(mascara, (100, 100), (30, 30), color=1, thickness=7)    # Rama superior izquierda
        cv2.line(mascara, (100, 100), (170, 30), color=1, thickness=7)   # Rama superior derecha

        num_ramas, centros = contar_ramas_esqueleto(mascara, ancho_esqueleto=200, longitud_minima_rama_px=25)
        self.assertEqual(num_ramas, 3)
        self.assertEqual(len(centros), 3)

    def test_conteo_esqueleto_no_duplica_tubo_hueco_ni_con_espuela(self) -> None:
        import cv2

        # Caso 1: Un miotubo grueso con hueco interno en el centro -> debe contar como 1 (no 2).
        tubo_hueco = np.zeros((240, 320), dtype=np.uint8)
        cv2.rectangle(tubo_hueco, (40, 100), (260, 130), color=1, thickness=-1)
        cv2.rectangle(tubo_hueco, (90, 110), (210, 120), color=0, thickness=-1)  # Hueco interno
        num_hueco, _ = contar_ramas_esqueleto(tubo_hueco, ancho_esqueleto=320, longitud_minima_rama_px=25)
        self.assertEqual(num_hueco, 1)

        # Caso 2: Un miotubo recto con una pequeña protuberancia lateral (espuela) -> debe contar como 1.
        tubo_espuela = np.zeros((240, 320), dtype=np.uint8)
        cv2.line(tubo_espuela, (30, 120), (280, 120), color=1, thickness=9)
        cv2.line(tubo_espuela, (150, 120), (150, 108), color=1, thickness=5)  # Pequeño bulto lateral
        num_espuela, _ = contar_ramas_esqueleto(tubo_espuela, ancho_esqueleto=320, longitud_minima_rama_px=25)
        self.assertEqual(num_espuela, 1)

    def test_canal_contraste_local_y_perdida_cldice(self) -> None:
        # Imagen con fondo 0.7, un tubo oscuro 0.35 en el centro y borde del pozo a la izquierda.
        imagen = np.full((64, 96), 0.7, dtype=np.float32)
        imagen[28:35, 30:80] = 0.35
        borde = np.zeros((64, 96), dtype=bool)
        borde[:, :10] = True
        contraste = calcular_mapa_contraste_local(imagen, mascara_borde_pozo=borde)
        self.assertGreater(float(contraste[31, 55]), 0.5)
        self.assertEqual(float(contraste[31, 3]), 0.0)

        # Verificar que la pérdida combinada con clDice + ignore_mask es finita y diferenciable.
        logits = torch.randn(2, 1, 64, 96, requires_grad=True)
        real = torch.zeros(2, 1, 64, 96)
        real[:, :, 28:35, 30:80] = 1.0
        contraste_t = torch.from_numpy(contraste)[None, None].repeat(2, 1, 1, 1)
        bce = torch.nn.BCEWithLogitsLoss(reduction="none")
        perdida = calcular_perdida_segmentacion(
            logits_predichos=logits,
            mascaras_reales=real,
            funcion_bce_sin_reduccion=bce,
            peso_cldice=0.20,
            mapa_contraste_lote=contraste_t,
            usar_ignore_mask=True,
        )
        self.assertTrue(torch.isfinite(perdida))
        perdida.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_particion_real_por_pozo_sin_fuga_de_datos(self) -> None:
        ruta_vt = Path(__file__).resolve().parent.parent / "vt"
        if not (ruta_vt / "images").exists():
            self.skipTest("Carpeta vt/ no disponible en este entorno")
        with tempfile.TemporaryDirectory() as tmpdir:
            ruta_exp = Path(tmpdir)
            auditoria = preparar_y_auditar_dataset(
                directorio_datos=ruta_vt,
                directorio_experimento=ruta_exp,
                estrategia_particion="pozo",
            )
            self.assertEqual(auditoria["total_imagenes"], 306)
            self.assertEqual(auditoria["conteo_por_particion"]["train"], 178)
            self.assertEqual(auditoria["conteo_por_particion"]["val"], 52)
            self.assertEqual(auditoria["conteo_por_particion"]["test"], 76)

            # Comprobar que ningún (placa, pozo) ni hash duplicado aparezca en dos particiones.
            import csv

            with (ruta_exp / "manifiesto.csv").open("r", encoding="utf-8") as archivo:
                filas = list(csv.DictReader(archivo))
            for clave in ("grupo_biologico", "sha256", "archivo"):
                vistos: dict[str, str] = {}
                for fila in filas:
                    valor = fila[clave]
                    particion_previa = vistos.setdefault(valor, fila["particion"])
                    self.assertEqual(particion_previa, fila["particion"], f"Fuga detectada en {clave}={valor}")


if __name__ == "__main__":
    unittest.main()
