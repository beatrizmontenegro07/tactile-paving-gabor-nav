"""Etapa 1 - Pré-processamento.

Responsável: Georgiana
"""

import numpy as np


def preprocess(frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Prepara um quadro para a análise de textura.

    Entrada:
        frame: quadro BGR do OpenCV.
    Saída:
        gray: imagem cinza float32 em [0, 1].
        roi: região de interesse em gray, como
            (linha_inicial, linha_final, coluna_inicial, coluna_final).
    """
    # TODO (Georgiana):
    # 1. Converter para cinza (a textura importa mais que a cor).
    # 2. Redimensionar para a largura fixa config.FRAME_WIDTH.
    # 3. Aplicar CLAHE para reduzir o efeito de sombra e iluminação.
    # 4. Aplicar suavização gaussiana leve, sem apagar o relevo.
    # 5. Converter para float32 em [0, 1].
    # 6. Definir a região de interesse: metade inferior do quadro.
    # 7. Guardar imagens antes/depois em outputs/images/ para o relatório.
    raise NotImplementedError("preprocess: responsável Georgiana")
