"""Etapa 3 - Classificação dos blocos por regras.

Responsável: Beatriz (com apoio de Fellype)
"""

import numpy as np

from src import config


def classify_blocks(
    features: dict[str, np.ndarray], thr: dict[str, float]
) -> np.ndarray:
    """Classifica cada bloco a partir da energia total e da anisotropia.

    Entrada:
        features: atributos calculados por block_features.
        thr: limiares (config.THRESHOLDS).
    Saída:
        Grade de rótulos: 0 = comum, 1 = direcional, 2 = alerta.
    """
    # TODO (Beatriz):
    # 2. Calibrar os limiares pelo gráfico "energia total x anisotropia"
    #    (evaluate.plot_energy_anisotropy) e salvar em config.THRESHOLDS.
    #    Usar só fotos de calibração, nunca as de teste.
    if thr.get("energy") is None or thr.get("anisotropy") is None:
        raise ValueError("Limiares não definidos")

    energy = np.asarray(features["energy"])
    anisotropy = np.asarray(features["anisotropy"])
    
    if energy.shape != anisotropy.shape:
        raise ValueError(
            f"Grades com formatos diferentes: energia {energy.shape}, "
            f"anisotropia {anisotropy.shape}."
        )

    # Começa com todos os blocos como calçada comum 0 (energia baixa)
    labels = np.full(energy.shape, config.COMUM, dtype=np.uint8)

    textured = energy >= thr["energy"] #verifica se tem textura
    dominant = anisotropy >= thr["anisotropy"] #verifica se uma direção domina

    labels[textured & dominant] = config.DIRECIONAL  # tem textura e uma direção domina = direcional (1)
    labels[textured & ~dominant] = config.ALERTA  # tem textura e direção não domina = alerta (2)

    return labels
