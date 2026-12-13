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
    block = block.astype(np.float64) #cria um bloco de ponto flutuante para evitar overflow na FFT

    # Janela de Hann 2D: leva as bordas do bloco a zero, evitando o efeito de borda
    hann = np.outer(np.hanning(block.shape[0]), np.hanning(block.shape[1]))
    # Remove a média antes: sem isso o brilho (frequência zero) domina o espectro
    windowed = (block - block.mean()) * hann

    # FFT 2D, com a frequência zero deslocada para o centro
    spectrum = np.fft.fftshift(np.fft.fft2(windowed))

    # |F|^2 em escala log; log1p evita log(0)
    return np.log1p(np.abs(spectrum) ** 2)