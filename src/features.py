"""Etapa 3 - Atributos por bloco.

Responsável: Beatriz (com apoio de Fellype)
"""

import numpy as np

from src import config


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
    
    energy = np.asarray(energy)
    if energy.ndim != 3:
        raise ValueError(
            f"energy deve ter formato (n_orientações, H, W), recebeu {energy.shape}."
        )
        
    n_orient, height, width = energy.shape
    if n_orient != len(config.ORIENTATIONS_DEG):
        raise ValueError(
            f"energy tem {n_orient} orientações, mas config.ORIENTATIONS_DEG "
            f"tem {len(config.ORIENTATIONS_DEG)}."
        )
        
    if size <= 0:
        raise ValueError(f"size deve ser positivo, recebeu {size}.")

    # Calcula quantos blocos inteiros cabem com base em size
    rows = height // size
    cols = width // size
    cropped = energy[:, : rows * size, : cols * size]

    # Separa cada mapa em blocos e tira a média de cada um
    blocks = cropped.reshape(n_orient, rows, size, cols, size)
    mean_energy = blocks.mean(axis=(2, 4))  # mean_energy[i] = E da orientação i

    # Energia total = soma das orientações
    total = mean_energy.sum(axis=0)

    # Anisotropia: maior energia (E_max) dividida pela menor (E_min)
    e_max = mean_energy.max(axis=0)
    e_min = mean_energy.min(axis=0)
    anisotropy = e_max / np.maximum(e_min, config.ANISOTROPY_EPS) #e_min é trocado por ANISOTROPY_EPS quando for menor que ele, para não dividir por zero

    #   Orientação dominante: o ângulo da orientação mais forte
    strongest = mean_energy.argmax(axis=0)
    orientation = np.asarray(config.ORIENTATIONS_DEG, dtype=float)[strongest]

    return {
        "energy": total,
        "anisotropy": anisotropy,
        "orientation": orientation,
    }
