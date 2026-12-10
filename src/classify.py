"""Etapa 3 - Classificação dos blocos por regras.

Responsável: Beatriz (com apoio de Fellype)
"""

import numpy as np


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
    # 1. Aplicar as regras:
    #      energia baixa                     -> comum (0)
    #      energia alta e anisotropia alta   -> direcional (1)
    #      energia alta e anisotropia baixa  -> alerta (2)
    # 2. Calibrar os limiares pelo gráfico "energia total x anisotropia"
    #    (evaluate.plot_energy_anisotropy) e salvar em config.THRESHOLDS.
    #    Usar só fotos de calibração, nunca as de teste.
    raise NotImplementedError("classify_blocks: responsável Beatriz")
