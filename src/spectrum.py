"""Etapa 2 - Espectro de potência 2D.

Responsável: Fellype

Etapa de apoio: gera as figuras por classe e serve para conferir o Gabor.
"""

import numpy as np


def power_spectrum(block: np.ndarray) -> np.ndarray:
    """Calcula o espectro de potência |F(u, v)|^2 de um bloco.

    Entrada:
        block: bloco da imagem em cinza.
    Saída:
        Espectro em escala log, com a frequência zero no centro.

    O que esperar em cada classe:
        direcional: dois picos simétricos, na direção perpendicular às listras;
        alerta: vários picos formando uma grade, em duas direções;
        comum: energia espalhada, sem picos marcados.
    """
    # TODO (Fellype):
    # 1. Multiplicar o bloco por uma janela de Hann para evitar efeito de borda.
    # 2. Calcular a FFT 2D e aplicar fftshift.
    # 3. Calcular o quadrado do módulo e passar para escala log.
    # 4. Gerar uma figura com o espectro típico de cada classe (relatório).
    # 5. Opcional: usar a orientação do pico como segunda opinião sobre a
    #    direção da trilha.
    raise NotImplementedError("power_spectrum: responsável Fellype")
