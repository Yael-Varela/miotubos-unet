"""Arquitectura U-Net 2D (3 o 4 niveles, 1 o 2 canales), pérdida BCE+Dice+clDice e ignore-mask.

Totalmente retrocompatible con checkpoints entrenados previamente (profundidad=3, canales_entrada=1),
y soporta la versión mejorada:
  - Profundidad de 4 niveles (duplica el campo receptivo para ver "lagos" y uniones completas).
  - 2º canal de entrada con el mapa de contraste local oscuro (caminos continuos de la línea base).
  - Pérdida clDice suave (Centerline Dice en PyTorch puro) que penaliza cortes en tubos.
  - Ignore-mask suave para no castigar agresivamente píxeles oscuros sin anotar.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from miotubos.aumentos import aplicar_aumentos_entrenamiento
from miotubos.configuracion import (
    CANALES_BASE_UNET_DEFECTO,
    PESO_PERDIDA_BCE_DEFECTO,
    TOPE_PESO_POSITIVO_BCE_DEFECTO,
)
from miotubos.metricas import buscar_mejor_umbral_validacion
from miotubos.preprocesamiento import calcular_mapa_contraste_local
from miotubos.utilidades import fijar_semilla_global, guardar_json


class BloqueConvolucionalDoble(nn.Module):
    """Bloque básico de U-Net: (Conv 3x3 -> GroupNorm -> ReLU) repetido dos veces.

    Se usa GroupNorm en lugar de BatchNorm para que el entrenamiento sea estable
    incluso con tamaños de lote pequeños (por ejemplo 4 u 8 imágenes).
    """

    def __init__(self, canales_entrada: int, canales_salida: int) -> None:
        super().__init__()
        num_grupos = 4 if canales_salida % 4 == 0 else 1
        self.capas = nn.Sequential(
            nn.Conv2d(canales_entrada, canales_salida, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_grupos, canales_salida),
            nn.ReLU(inplace=True),
            nn.Conv2d(canales_salida, canales_salida, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_grupos, canales_salida),
            nn.ReLU(inplace=True),
        )

    def forward(self, mapa_caracteristicas: torch.Tensor) -> torch.Tensor:
        return self.capas(mapa_caracteristicas)


class UNetMiotubos(nn.Module):
    """Red U-Net 2D de 3 o 4 niveles de reducción para segmentación binaria (miotubo vs. fondo).

    Entrada: tensor (Lote, canales_entrada, Alto, Ancho) con valores en [0, 1].
             - canales_entrada=1: solo imagen filtrada con Otsu.
             - canales_entrada=2: imagen filtrada + mapa de contraste local oscuro.
    Salida:  tensor (Lote, 1, Alto, Ancho) con logits por píxel.
    """

    def __init__(
        self,
        canales_base: int = CANALES_BASE_UNET_DEFECTO,
        canales_entrada: int = 1,
        profundidad: int = 3,
    ) -> None:
        super().__init__()
        if profundidad not in (3, 4):
            raise ValueError(f"La profundidad de U-Net debe ser 3 o 4, recibido: {profundidad}")

        self.canales_base = canales_base
        self.canales_entrada = canales_entrada
        self.profundidad = profundidad

        # Codificador (niveles 1..3 preservan nombres exactos para compatibilidad con checkpoints previos).
        self.codificador_nivel1 = BloqueConvolucionalDoble(canales_entrada, canales_base)
        self.codificador_nivel2 = BloqueConvolucionalDoble(canales_base, canales_base * 2)
        self.codificador_nivel3 = BloqueConvolucionalDoble(canales_base * 2, canales_base * 4)

        if profundidad == 4:
            self.codificador_nivel4 = BloqueConvolucionalDoble(canales_base * 4, canales_base * 8)
            self.cuello_botella = BloqueConvolucionalDoble(canales_base * 8, canales_base * 16)
            self.decodificador_nivel4 = BloqueConvolucionalDoble(canales_base * 24, canales_base * 8)
        else:
            self.cuello_botella = BloqueConvolucionalDoble(canales_base * 4, canales_base * 8)

        # Decodificador (subida con skip connections).
        self.decodificador_nivel3 = BloqueConvolucionalDoble(canales_base * 12, canales_base * 4)
        self.decodificador_nivel2 = BloqueConvolucionalDoble(canales_base * 6, canales_base * 2)
        self.decodificador_nivel1 = BloqueConvolucionalDoble(canales_base * 3, canales_base)

        # Cabeza final: 1 logit por píxel.
        self.capa_salida_logit = nn.Conv2d(canales_base, 1, kernel_size=1)

    def forward(self, lote_imagenes: torch.Tensor) -> torch.Tensor:
        salto_nivel1 = self.codificador_nivel1(lote_imagenes)
        entrada_nivel2 = nn.functional.max_pool2d(salto_nivel1, kernel_size=2)

        salto_nivel2 = self.codificador_nivel2(entrada_nivel2)
        entrada_nivel3 = nn.functional.max_pool2d(salto_nivel2, kernel_size=2)

        salto_nivel3 = self.codificador_nivel3(entrada_nivel3)
        entrada_siguiente = nn.functional.max_pool2d(salto_nivel3, kernel_size=2)

        if self.profundidad == 4:
            salto_nivel4 = self.codificador_nivel4(entrada_siguiente)
            entrada_fondo = nn.functional.max_pool2d(salto_nivel4, kernel_size=2)
            caracteristicas = self.cuello_botella(entrada_fondo)
            caracteristicas = nn.functional.interpolate(
                caracteristicas, size=salto_nivel4.shape[-2:], mode="bilinear", align_corners=False
            )
            caracteristicas = self.decodificador_nivel4(torch.cat([caracteristicas, salto_nivel4], dim=1))
        else:
            caracteristicas = self.cuello_botella(entrada_siguiente)

        caracteristicas = nn.functional.interpolate(
            caracteristicas, size=salto_nivel3.shape[-2:], mode="bilinear", align_corners=False
        )
        caracteristicas = self.decodificador_nivel3(torch.cat([caracteristicas, salto_nivel3], dim=1))

        caracteristicas = nn.functional.interpolate(
            caracteristicas, size=salto_nivel2.shape[-2:], mode="bilinear", align_corners=False
        )
        caracteristicas = self.decodificador_nivel2(torch.cat([caracteristicas, salto_nivel2], dim=1))

        caracteristicas = nn.functional.interpolate(
            caracteristicas, size=salto_nivel1.shape[-2:], mode="bilinear", align_corners=False
        )
        caracteristicas = self.decodificador_nivel1(torch.cat([caracteristicas, salto_nivel1], dim=1))

        return self.capa_salida_logit(caracteristicas)


class DatasetMiotubos(Dataset):
    """Dataset de PyTorch que entrega pares (imagen_tensor, mascara_tensor) con 1 o 2 canales."""

    def __init__(
        self,
        imagenes_uint8: np.ndarray,
        mascaras_binarias: np.ndarray,
        aplicar_aumentos: bool = False,
        usar_canal_contraste: bool = False,
    ) -> None:
        self.imagenes_uint8 = imagenes_uint8
        self.mascaras_binarias = mascaras_binarias
        self.aplicar_aumentos = aplicar_aumentos
        self.usar_canal_contraste = usar_canal_contraste

    def __len__(self) -> int:
        return len(self.imagenes_uint8)

    def __getitem__(self, indice: int) -> tuple[torch.Tensor, torch.Tensor]:
        imagen_float = self.imagenes_uint8[indice].astype(np.float32) / 255.0
        mascara_float = self.mascaras_binarias[indice].astype(np.float32)

        if self.aplicar_aumentos:
            imagen_float, mascara_float = aplicar_aumentos_entrenamiento(imagen_float, mascara_float)

        if self.usar_canal_contraste:
            canal_contraste = calcular_mapa_contraste_local(imagen_float)
            entrada_np = np.stack([imagen_float, canal_contraste], axis=0)
        else:
            entrada_np = imagen_float[None, :, :]

        tensor_imagen = torch.from_numpy(np.ascontiguousarray(entrada_np))
        tensor_mascara = torch.from_numpy(np.ascontiguousarray(mascara_float)[None, :, :])
        return tensor_imagen, tensor_mascara


def _erosion_suave(tensor: torch.Tensor) -> torch.Tensor:
    """Erosión morfológica diferenciable 3x3 en PyTorch puro."""
    return -nn.functional.max_pool2d(-tensor, kernel_size=3, stride=1, padding=1)


def _dilatacion_suave(tensor: torch.Tensor) -> torch.Tensor:
    """Dilatación morfológica diferenciable 3x3 en PyTorch puro."""
    return nn.functional.max_pool2d(tensor, kernel_size=3, stride=1, padding=1)


def extraer_esqueleto_suave(mapa_probabilidad: torch.Tensor, iteraciones: int = 5) -> torch.Tensor:
    """Extrae un esqueleto central diferenciable (Soft-Skeleton, Shit et al., CVPR 2021)."""
    imagen = mapa_probabilidad
    apertura = _dilatacion_suave(_erosion_suave(imagen))
    esqueleto = torch.relu(imagen - apertura)
    for _ in range(iteraciones):
        imagen = _erosion_suave(imagen)
        apertura = _dilatacion_suave(_erosion_suave(imagen))
        delta = torch.relu(imagen - apertura)
        esqueleto = esqueleto + torch.relu(delta - esqueleto * delta)
    return esqueleto


def calcular_perdida_cldice(
    probabilidades: torch.Tensor,
    mascaras_reales: torch.Tensor,
    iteraciones_esqueleto: int = 5,
    suavizado: float = 1.0,
) -> torch.Tensor:
    """Pérdida clDice (Centerline Dice): penaliza directamente cortes en estructuras tubulares."""
    skel_pred = extraer_esqueleto_suave(probabilidades, iteraciones=iteraciones_esqueleto)
    skel_real = extraer_esqueleto_suave(mascaras_reales, iteraciones=iteraciones_esqueleto)

    t_prec = ((skel_pred * mascaras_reales).sum(dim=(1, 2, 3)) + suavizado) / (
        skel_pred.sum(dim=(1, 2, 3)) + suavizado
    )
    t_sens = ((skel_real * probabilidades).sum(dim=(1, 2, 3)) + suavizado) / (
        skel_real.sum(dim=(1, 2, 3)) + suavizado
    )
    cl_dice = (2.0 * t_prec * t_sens) / (t_prec + t_sens + 1e-6)
    return 1.0 - cl_dice.mean()


def calcular_perdida_segmentacion(
    logits_predichos: torch.Tensor,
    mascaras_reales: torch.Tensor,
    funcion_bce_sin_reduccion: nn.BCEWithLogitsLoss,
    peso_bce: float = PESO_PERDIDA_BCE_DEFECTO,
    peso_cldice: float = 0.0,
    mapa_contraste_lote: torch.Tensor | None = None,
    usar_ignore_mask: bool = False,
    factor_peso_ignorado: float = 0.25,
) -> torch.Tensor:
    """Combina BCE ponderada (con ignore-mask opcional) + Dice suave + clDice topológico opcional."""
    probabilidades = torch.sigmoid(logits_predichos)

    # 1. BCE ponderada por píxel; si `usar_ignore_mask=True`, suaviza el castigo en píxeles
    #    oscuros no anotados (posibles miotubos reales que nadie marcó como 1).
    mapa_bce = funcion_bce_sin_reduccion(logits_predichos, mascaras_reales)
    if usar_ignore_mask and mapa_contraste_lote is not None:
        sospechoso_no_anotado = (mascaras_reales < 0.5) & (mapa_contraste_lote > 0.28)
        pesos_pixeles = torch.where(
            sospechoso_no_anotado,
            torch.full_like(mapa_bce, factor_peso_ignorado),
            torch.ones_like(mapa_bce),
        )
        perdida_bce = (mapa_bce * pesos_pixeles).sum() / pesos_pixeles.sum().clamp_min(1.0)
    else:
        perdida_bce = mapa_bce.mean()

    # 2. Dice suave por imagen.
    interseccion = (probabilidades * mascaras_reales).sum(dim=(1, 2, 3))
    suma_areas = probabilidades.sum(dim=(1, 2, 3)) + mascaras_reales.sum(dim=(1, 2, 3))
    dice_suave_por_imagen = (2.0 * interseccion + 1.0) / (suma_areas + 1.0)
    perdida_dice = 1.0 - dice_suave_por_imagen.mean()

    # 3. clDice topológico (opcional) para evitar cortes en tubos continuos.
    if peso_cldice > 0.0:
        peso_restante = max(1.0 - peso_cldice, 1e-4)
        peso_bce_eff = peso_restante * peso_bce
        peso_dice_eff = peso_restante * (1.0 - peso_bce)
        perdida_cl = calcular_perdida_cldice(probabilidades, mascaras_reales)
        return peso_bce_eff * perdida_bce + peso_dice_eff * perdida_dice + peso_cldice * perdida_cl

    return peso_bce * perdida_bce + (1.0 - peso_bce) * perdida_dice


@torch.no_grad()
def predecir_probabilidades_lotes(
    modelo: nn.Module,
    imagenes_uint8: np.ndarray,
    dispositivo: torch.device,
    tamano_lote: int = 8,
    usar_canal_contraste: bool = False,
    mascaras_borde_pozo: np.ndarray | None = None,
) -> np.ndarray:
    """Ejecuta inferencia en modo evaluación y devuelve mapas de probabilidad en [0, 1]."""
    modelo.eval()
    resultados: list[np.ndarray] = []
    for inicio in range(0, len(imagenes_uint8), tamano_lote):
        bloque_imgs = imagenes_uint8[inicio : inicio + tamano_lote].astype(np.float32) / 255.0
        if usar_canal_contraste:
            canales_lote = []
            for offset, img_f in enumerate(bloque_imgs):
                borde = mascaras_borde_pozo[inicio + offset] if mascaras_borde_pozo is not None else None
                canal_c = calcular_mapa_contraste_local(img_f, mascara_borde_pozo=borde)
                canales_lote.append(np.stack([img_f, canal_c], axis=0))
            lote_np = np.stack(canales_lote, axis=0)
        else:
            lote_np = bloque_imgs[:, None, :, :]

        lote_tensor = torch.from_numpy(lote_np).to(dispositivo)
        probabilidades = torch.sigmoid(modelo(lote_tensor)).cpu().numpy()[:, 0, :, :]
        resultados.append(probabilidades)
    return np.concatenate(resultados, axis=0)


def entrenar_modelo_unet(
    imagenes_entrenamiento: np.ndarray,
    mascaras_entrenamiento: np.ndarray,
    imagenes_validacion: np.ndarray,
    mascaras_validacion: np.ndarray,
    bordes_validacion: np.ndarray,
    directorio_experimento: Path,
    dispositivo: torch.device,
    ancho_trabajo: int,
    alto_trabajo: int,
    usar_filtro_otsu: bool = True,
    usar_aumentos: bool = True,
    canales_base: int = CANALES_BASE_UNET_DEFECTO,
    profundidad: int = 3,
    usar_canal_contraste: bool = False,
    peso_cldice: float = 0.0,
    usar_ignore_mask: bool = False,
    tamano_lote: int = 8,
    epocas_maximas: int = 45,
    paciencia: int = 10,
    tasa_aprendizaje: float = 1e-3,
    tope_peso_positivo: float = TOPE_PESO_POSITIVO_BCE_DEFECTO,
    semilla: int = 42,
    metadatos_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Entrena la U-Net desde cero, guarda el mejor checkpoint por validación y el historial."""
    fijar_semilla_global(semilla)

    canales_entrada = 2 if usar_canal_contraste else 1
    dataset_entrenamiento = DatasetMiotubos(
        imagenes_entrenamiento,
        mascaras_entrenamiento,
        aplicar_aumentos=usar_aumentos,
        usar_canal_contraste=usar_canal_contraste,
    )
    generador_lotes = torch.Generator().manual_seed(semilla)
    cargador_entrenamiento = DataLoader(
        dataset_entrenamiento,
        batch_size=tamano_lote,
        shuffle=True,
        num_workers=0,
        generator=generador_lotes,
    )

    modelo = UNetMiotubos(
        canales_base=canales_base,
        canales_entrada=canales_entrada,
        profundidad=profundidad,
    ).to(dispositivo)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=tasa_aprendizaje)
    programador_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador,
        mode="max",
        factor=0.5,
        patience=4,
    )

    pixeles_positivos = float(mascaras_entrenamiento.sum())
    pixeles_negativos = float(mascaras_entrenamiento.size - pixeles_positivos)
    peso_positivo = min(
        float(tope_peso_positivo),
        float(np.sqrt(pixeles_negativos / max(pixeles_positivos, 1.0))),
    )
    funcion_bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([peso_positivo], dtype=torch.float32, device=dispositivo),
        reduction="none",
    )

    total_parametros = sum(param.numel() for param in modelo.parameters())
    desc_perdida = (
        f"BCE ponderada + Dice suave + {peso_cldice:.2f}*clDice"
        if peso_cldice > 0.0
        else "0.5 * BCE ponderada + 0.5 * Dice suave por imagen"
    )
    if usar_ignore_mask:
        desc_perdida += " + ignore-mask suave"

    configuracion_entrenamiento: dict[str, Any] = {
        "semilla": semilla,
        "dispositivo": str(dispositivo),
        "nombre_gpu": torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else None,
        "ancho_trabajo": ancho_trabajo,
        "alto_trabajo": alto_trabajo,
        "usar_filtro_otsu": usar_filtro_otsu,
        "usar_aumentos": usar_aumentos,
        "canales_base": canales_base,
        "canales_entrada": canales_entrada,
        "profundidad": profundidad,
        "usar_canal_contraste": usar_canal_contraste,
        "peso_cldice": peso_cldice,
        "usar_ignore_mask": usar_ignore_mask,
        "parametros_totales": total_parametros,
        "tamano_lote": tamano_lote,
        "epocas_maximas": epocas_maximas,
        "paciencia": paciencia,
        "tasa_aprendizaje_inicial": tasa_aprendizaje,
        "peso_positivo_bce": round(peso_positivo, 4),
        "funcion_perdida": desc_perdida,
        "aumentos_descripcion": (
            "Volteos H/V, rotación +-20°, zoom 0.88-1.15, brillo/contraste/gamma, ruido y desenfoque suave"
            if usar_aumentos
            else "Sin aumento de datos"
        ),
        "version_pytorch": str(torch.__version__),
    }
    if metadatos_extra:
        configuracion_entrenamiento.update(metadatos_extra)

    guardar_json(directorio_experimento / "configuracion_entrenamiento.json", configuracion_entrenamiento)

    historial: list[dict[str, Any]] = []
    mejor_dice_validacion = -1.0
    epocas_sin_mejora = 0
    mejor_epoca = 0
    mejor_umbral = 0.5
    tiempo_inicio = time.perf_counter()

    print(
        f"\nIniciando entrenamiento U-Net ({total_parametros:,} parámetros | {profundidad} niveles | "
        f"{canales_entrada} canal(es)) en {dispositivo} | Train={len(imagenes_entrenamiento)}, Val={len(imagenes_validacion)} | "
        f"clDice={peso_cldice:.2f} | IgnoreMask={'SÍ' if usar_ignore_mask else 'NO'}",
        flush=True,
    )

    for epoca in range(1, epocas_maximas + 1):
        modelo.train()
        perdida_acumulada = 0.0

        for lote_imagenes, lote_mascaras in cargador_entrenamiento:
            lote_imagenes = lote_imagenes.to(dispositivo)
            lote_mascaras = lote_mascaras.to(dispositivo)

            optimizador.zero_grad(set_to_none=True)
            logits = modelo(lote_imagenes)
            canal_contraste_lote = lote_imagenes[:, 1:2, :, :] if usar_canal_contraste else None
            perdida = calcular_perdida_segmentacion(
                logits_predichos=logits,
                mascaras_reales=lote_mascaras,
                funcion_bce_sin_reduccion=funcion_bce,
                peso_cldice=peso_cldice,
                mapa_contraste_lote=canal_contraste_lote,
                usar_ignore_mask=usar_ignore_mask,
            )
            if not torch.isfinite(perdida):
                raise RuntimeError("La pérdida se volvió NaN o infinita durante el entrenamiento.")
            perdida.backward()
            optimizador.step()
            perdida_acumulada += float(perdida.item()) * len(lote_imagenes)

        perdida_promedio_epoca = perdida_acumulada / max(len(imagenes_entrenamiento), 1)

        probabilidades_val = predecir_probabilidades_lotes(
            modelo,
            imagenes_validacion,
            dispositivo,
            tamano_lote=tamano_lote,
            usar_canal_contraste=usar_canal_contraste,
            mascaras_borde_pozo=bordes_validacion,
        )
        mejor_val = buscar_mejor_umbral_validacion(
            probabilidades_val,
            mascaras_validacion,
            mascaras_borde_pozo=bordes_validacion,
        )
        metricas_val = mejor_val["metricas"]
        dice_val_objetivo = (
            metricas_val["macro_con_miotubos"]["dice"]
            if metricas_val["macro_con_miotubos"] is not None
            else metricas_val["macro"]["dice"]
        )
        programador_lr.step(dice_val_objetivo)

        registro_epoca = {
            "epoca": epoca,
            "perdida_entrenamiento": round(perdida_promedio_epoca, 5),
            "val_dice_macro_con_miotubos": round(float(dice_val_objetivo), 5),
            "val_dice_micro": round(float(metricas_val["micro"]["dice"]), 5),
            "val_iou_micro": round(float(metricas_val["micro"]["iou"]), 5),
            "val_precision_micro": round(float(metricas_val["micro"]["precision"]), 5),
            "val_recall_micro": round(float(metricas_val["micro"]["recall"]), 5),
            "umbral_validacion": mejor_val["umbral"],
            "tasa_aprendizaje": float(optimizador.param_groups[0]["lr"]),
            "segundos_transcurridos": round(time.perf_counter() - tiempo_inicio, 2),
        }
        historial.append(registro_epoca)
        guardar_json(directorio_experimento / "historial_entrenamiento.json", historial)

        marca_mejor = ""
        if dice_val_objetivo > mejor_dice_validacion:
            mejor_dice_validacion = dice_val_objetivo
            mejor_epoca = epoca
            mejor_umbral = mejor_val["umbral"]
            epocas_sin_mejora = 0
            marca_mejor = " <-- MEJOR"
            torch.save(
                {
                    "pesos_modelo": {k: v.cpu() for k, v in modelo.state_dict().items()},
                    "configuracion": configuracion_entrenamiento,
                    "mejor_epoca": epoca,
                    "mejor_umbral": mejor_umbral,
                    "metricas_validacion": metricas_val,
                },
                directorio_experimento / "modelo_unet.pt",
            )
        else:
            epocas_sin_mejora += 1

        print(
            f"  Época {epoca:02d}/{epocas_maximas:02d} | Pérdida: {perdida_promedio_epoca:.4f} | "
            f"Val Dice (con miotubos): {dice_val_objetivo:.4f} | Val Dice micro: {metricas_val['micro']['dice']:.4f} | "
            f"Umbral: {mejor_val['umbral']:.1f} | {registro_epoca['segundos_transcurridos']:.1f}s{marca_mejor}",
            flush=True,
        )

        if epocas_sin_mejora >= paciencia:
            print(f"  Parada temprana tras {paciencia} épocas sin mejora.", flush=True)
            break

    return {
        "mejor_epoca": mejor_epoca,
        "mejor_umbral": mejor_umbral,
        "mejor_dice_validacion": round(float(mejor_dice_validacion), 5),
        "epocas_ejecutadas": len(historial),
        "tiempo_total_segundos": round(time.perf_counter() - tiempo_inicio, 2),
    }


def cargar_modelo_unet_entrenado(
    directorio_experimento: Path,
    dispositivo: torch.device,
) -> tuple[UNetMiotubos, dict[str, Any]]:
    """Carga los pesos y la configuración (3 o 4 niveles, 1 o 2 canales) del mejor checkpoint."""
    ruta_checkpoint = Path(directorio_experimento) / "modelo_unet.pt"
    if not ruta_checkpoint.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {ruta_checkpoint}. Ejecuta primero 'entrenar'."
        )
    checkpoint = torch.load(ruta_checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["configuracion"]
    canales_base = int(cfg["canales_base"])
    canales_entrada = int(cfg.get("canales_entrada", 1))
    profundidad = int(cfg.get("profundidad", 3))
    modelo = UNetMiotubos(
        canales_base=canales_base,
        canales_entrada=canales_entrada,
        profundidad=profundidad,
    ).to(dispositivo)
    modelo.load_state_dict(checkpoint["pesos_modelo"])
    modelo.eval()
    return modelo, checkpoint
