"""Etapa 1 - Pré-processamento.

Responsável: Georgiana
"""

import cv2
import numpy as np

from src import config


def resize_to_width(
    image: np.ndarray, width: int, interpolation: int | None = None
) -> np.ndarray:
    """Redimensiona para a largura dada, mantendo a proporção.

    Entrada:
        image: imagem cinza, BGR ou máscara de rótulos.
        width: largura final, em pixels.
        interpolation: método do OpenCV. Se None, usa INTER_AREA para reduzir
            (média dos pixels, evita aliasing) e INTER_LINEAR para ampliar.
            Em máscaras, usar cv2.INTER_NEAREST, que não mistura rótulos.
    """
    h, w = image.shape[:2]
    if interpolation is None:
        interpolation = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    height = max(1, round(h * width / w))
    return cv2.resize(image, (width, height), interpolation=interpolation)


def roi_bounds(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Região de interesse (metade inferior) de uma imagem já redimensionada.

    Saída: (linha_inicial, linha_final, coluna_inicial, coluna_final), com os
    finais exclusivos, para usar direto em gray[r0:r1, c0:c1].
    """
    h, w = shape[:2]
    return int(h * config.ROI_START), h, 0, w


def preprocess(frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Prepara um quadro para a análise de textura.

    Entrada:
        frame: quadro BGR do OpenCV.
    Saída:
        gray: imagem cinza float32 em [0, 1], do quadro inteiro.
        roi: região de interesse em gray, como
            (linha_inicial, linha_final, coluna_inicial, coluna_final).
            Os finais são exclusivos: gray[r0:r1, c0:c1].

    A imagem não é recortada aqui para que o Gabor filtre o quadro inteiro e o
    corte seja feito depois, sem efeito de borda no topo da região.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame deve ser um quadro BGR (H, W, 3).")

    # 1. Cinza: a textura importa mais que a cor (há piso azul, amarelo e vermelho)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Largura fixa: padroniza a distância em pixels entre barras e domos
    gray = resize_to_width(gray, config.FRAME_WIDTH)

    # 3. CLAHE: equaliza por regiões, o que compensa sombra e luz forte. O limite
    #    de contraste evita amplificar demais o grão do cimento
    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT, tileGridSize=config.CLAHE_GRID_SIZE
    )
    gray = clahe.apply(gray)

    # 4. Gaussiana leve: tira ruído fino sem apagar o relevo
    gray = cv2.GaussianBlur(gray, (0, 0), config.BLUR_SIGMA)

    # 5. float32 em [0, 1]
    gray = gray.astype(np.float32) / 255.0

    # 6. Região de interesse: chão mais próximo da pessoa
    return gray, roi_bounds(gray.shape)
