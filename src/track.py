"""Etapa 5 - Detecção de interrupções na trilha tátil.

Responsável: Beatriz
"""

import numpy as np


def find_gaps(labels: np.ndarray, orientation: float) -> list[tuple[int, int]]:
    """Percorre a trilha tátil e encontra falhas de continuidade.

    Entrada:
        labels: grade de rótulos limpa.
        orientation: orientação dominante da trilha (a do Gabor mais forte),
            em graus.
    Saída:
        Lista de interrupções, como posições (linha, coluna) na grade de
        blocos. Lista vazia se a trilha for contínua.

    Obs.: a orientação do Gabor (θ) é perpendicular às barras, e as barras são
    paralelas à caminhada. A direção da trilha é, portanto, θ + 90°.
    """
    # TODO (Beatriz):
    # 1. Pegar a maior região de piso tátil e sua orientação dominante.
    # 2. Percorrer a trilha nessa direção, linha de blocos por linha de
    #    blocos, medindo a fração de blocos táteis.
    # 3. Se a fração ficar abaixo do limiar (config.MIN_TACTILE_FRACTION) por
    #    K linhas seguidas (config.GAP_MIN_ROWS), marcar interrupção.
    # 4. Caso especial: trilha direcional que termina em piso de alerta NÃO é
    #    interrupção (mudança de direção ou perigo à frente).
    raise NotImplementedError("find_gaps: responsável Beatriz")
