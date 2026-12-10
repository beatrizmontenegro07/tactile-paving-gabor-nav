"""Etapa 3 - Atributos por bloco.

Responsável: Beatriz (com apoio de Fellype)
"""

import numpy as np


def block_features(energy: np.ndarray, size: int) -> dict[str, np.ndarray]:
    """Divide a região de interesse em blocos e extrai os atributos de cada um.

    Entrada:
        energy: array (n_orientações, H, W) com as energias do Gabor, já
            recortado na região de interesse.
        size: tamanho do bloco em pixels (config.BLOCK_SIZE).
    Saída:
        Dicionário de grades (linhas_de_blocos, colunas_de_blocos):
            "energy": energia total;
            "anisotropy": anisotropia;
            "orientation": orientação dominante, em graus.
    """
    # TODO (Beatriz):
    # 1. Dividir os mapas em blocos de size x size pixels.
    # 2. Calcular a energia média de cada orientação: E0, E45, E90 e E135.
    # 3. Energia total = soma das quatro (mostra se há textura forte).
    # 4. Anisotropia = E_max / E_min (mostra se uma direção domina).
    #    Cuidar da divisão por zero quando E_min = 0.
    # 5. Orientação dominante = orientação de maior energia.
    raise NotImplementedError("block_features: responsável Beatriz")
