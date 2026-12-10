"""Etapa 6 - Detecção de degraus, versão básica (extra).

Responsável: Georgiana

Só sinaliza "possível degrau", sem medir altura. Pelo plano de contingência,
é cortada se a classificação não estiver boa em 11/12.
"""

import numpy as np


def detect_step(gray: np.ndarray) -> int | None:
    """Procura uma borda horizontal longa e forte, típica de um degrau.

    Entrada:
        gray: imagem cinza float32 em [0, 1].
    Saída:
        Linha provável do degrau, ou None se não houver.
    """
    # TODO (Georgiana):
    # 1. Aplicar Sobel vertical (realce de bordas horizontais) na região de
    #    interesse.
    # 2. Projeção horizontal: somar a magnitude por linha.
    # 3. Procurar picos fortes e longos, que atravessam quase toda a largura.
    # 4. Guardar exemplos de acerto e de alarme falso para o relatório.
    # A exigência de aparecer em vários quadros seguidos é tratada em
    # realtime.run, pois esta função só recebe um quadro.
    # Limitação a declarar: juntas de calçada e sombras também geram bordas
    # horizontais.
    raise NotImplementedError("detect_step: responsável Georgiana")
