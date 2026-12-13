"""Etapa 6 - Detecção de degraus, versão básica (extra).

Responsável: Georgiana

Só sinaliza "possível degrau", sem medir altura. Pelo plano de contingência,
é cortada se a classificação não estiver boa em 11/12.

Limitação: faixa de alerta atravessada, junta de calçada, sombra e borda de
pintura também são bordas longas e geram alarmes falsos (ver data/README.md).
"""

import cv2
import numpy as np

from src import config
from src.preprocessing import roi_bounds


def shear_rows(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Desloca cada coluna na vertical para deixar horizontal uma linha inclinada.

    A coluna central não se move, então a linha encontrada depois da projeção é a
    posição da borda no centro da imagem.
    """
    if angle_deg == 0:
        return image
    h, w = image.shape
    slope = np.tan(np.deg2rad(angle_deg))
    matrix = np.float32([[1, 0, 0], [-slope, 1, slope * w / 2]])
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_NEAREST)


def edge_projection(gray_roi: np.ndarray) -> tuple[float, int]:
    """Borda mais longa da região: (fração da largura, linha no centro)."""
    smooth = cv2.GaussianBlur(gray_roi, (0, 0), config.STEP_BLUR_SIGMA)
    # Derivada vertical: realça bordas horizontais
    sobel = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)

    best_fraction, best_row = 0.0, 0
    # Uma borda de degrau vai sempre do claro para o escuro ou sempre ao
    # contrário. Separar os sinais evita somar os dois lados de uma linha fina.
    for signed in (sobel, -sobel):
        edges = (signed > config.STEP_PEAK_THRESHOLD).astype(np.uint8)
        # Tolera bordas levemente curvas
        edges = cv2.dilate(edges, np.ones((config.STEP_ROW_TOLERANCE, 1), np.uint8))
        for angle in config.STEP_ANGLES_DEG:
            # Projeção: fração de colunas com borda em cada linha. cv2.reduce
            # soma cada linha, como .sum(axis=1), só que bem mais rápido
            total = cv2.reduce(
                shear_rows(edges, angle), 1, cv2.REDUCE_SUM, dtype=cv2.CV_32F
            )
            projection = total.ravel() / edges.shape[1]
            fraction = float(projection.max())
            if fraction > best_fraction:
                # A borda ocupa várias linhas com o mesmo valor: fica a do meio
                rows = np.flatnonzero(projection == projection.max())
                best_fraction, best_row = fraction, int(np.median(rows))
    return best_fraction, best_row


def detect_step(gray: np.ndarray) -> int | None:
    """Procura uma borda longa e forte, típica de um degrau.

    Entrada:
        gray: imagem cinza float32 em [0, 1], inteira, como sai de preprocess.
    Saída:
        Linha provável do degrau, ou None se não houver. É a linha na imagem
        inteira (não na região de interesse), medida na coluna central.
    """
    r0, r1, c0, c1 = roi_bounds(gray.shape)
    fraction, row = edge_projection(gray[r0:r1, c0:c1])
    if fraction < config.STEP_MIN_WIDTH_FRACTION:
        return None
    return r0 + row


def confirm_step(rows: list[int | None]) -> bool:
    """Confirma o degrau se ele apareceu em todos os últimos quadros.

    Entrada:
        rows: saídas de detect_step, da mais antiga para a mais nova.
    Saída:
        True se as últimas config.STEP_MIN_FRAMES saídas não forem None.
    """
    recent = list(rows)[-config.STEP_MIN_FRAMES :]
    return len(recent) == config.STEP_MIN_FRAMES and all(r is not None for r in recent)
