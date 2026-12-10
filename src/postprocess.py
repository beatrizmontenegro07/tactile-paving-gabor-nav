"""Etapa 4 - Pós-processamento da máscara de classes.

Responsável: Georgiana
"""

import numpy as np


def clean_mask(labels: np.ndarray, history: list[np.ndarray]) -> np.ndarray:
    """Remove o ruído da máscara e a estabiliza ao longo do vídeo.

    Entrada:
        labels: grade de rótulos do quadro atual (0, 1 ou 2).
        history: grades de rótulos dos quadros anteriores (lista vazia quando
            a entrada é uma foto).
    Saída:
        Grade de rótulos limpa e estável, com o mesmo formato de labels.
    """
    # TODO (Georgiana):
    # 1. Aplicar abertura e fechamento morfológicos na máscara de cada classe.
    # 2. Com componentes conectados, descartar regiões com menos de N blocos
    #    (config.MIN_REGION_BLOCKS).
    # 3. Em vídeo, fazer a suavização temporal: voto da maioria nos últimos
    #    5 quadros (config.HISTORY_SIZE), para a máscara não "piscar".
    # 4. Guardar a máscara antes/depois da morfologia para o relatório.
    raise NotImplementedError("clean_mask: responsável Georgiana")
