"""Etapa 2 - Banco de filtros de Gabor.

Responsável: Fellype
"""

import numpy as np


def gabor_kernel(
    lam: float, theta: float, sigma: float, gamma: float, psi: float
) -> np.ndarray:
    """Gera um kernel de Gabor 2D a partir da fórmula (seção 2.2 do plano).

        g(x, y) = exp(-(x'^2 + γ^2 y'^2) / (2σ^2)) * cos(2π x'/λ + ψ)
        x' =  x cosθ + y senθ
        y' = -x senθ + y cosθ

    Entrada:
        lam: λ, comprimento de onda (distância entre listras, em pixels).
        theta: θ, orientação, em radianos.
        sigma: σ, tamanho da janela gaussiana.
        gamma: γ, alongamento da janela.
        psi: ψ, fase.
    Saída:
        Kernel 2D.

    Obs.: nesta fórmula, θ é a direção em que a onda oscila, perpendicular às
    listras. Barras verticais na imagem respondem mais forte em θ = 0°.
    """
    # TODO (Fellype):
    # 1. Definir o tamanho do kernel a partir de σ e criar a grade (x, y).
    # 2. Calcular x' e y' e aplicar a fórmula com NumPy.
    #    NÃO usar cv2.getGaborKernel: o grupo precisa explicar cada parâmetro.
    # 3. Visualizar o kernel para conferir o resultado.
    raise NotImplementedError("gabor_kernel: responsável Fellype")


def build_bank() -> list[list[np.ndarray]]:
    """Monta o banco de kernels (4 orientações x 2 escalas).

    Saída:
        bank[i][j]: kernel da orientação i e da escala (λ) j, na ordem de
        config.ORIENTATIONS_DEG e config.LAMBDAS.
    """
    # TODO (Fellype):
    # 1. Chamar gabor_kernel para cada orientação e cada λ de config.py,
    #    convertendo os ângulos de graus para radianos.
    raise NotImplementedError("build_bank: responsável Fellype")


def gabor_energy(gray: np.ndarray, bank: list[list[np.ndarray]]) -> np.ndarray:
    """Calcula o mapa de energia de cada orientação.

    Entrada:
        gray: imagem cinza float32 em [0, 1].
        bank: banco de kernels criado por build_bank.
    Saída:
        Array (n_orientações, H, W) com as energias.
    """
    # TODO (Fellype):
    # 1. Aplicar cada kernel com cv2.filter2D. Se o professor exigir filtragem
    #    sem funções prontas, reaproveitar a correlate2d do trabalho anterior
    #    nas imagens estáticas.
    # 2. Energia = módulo da resposta, suavizado com uma gaussiana grande.
    # 3. Combinar as 2 escalas, deixando um único mapa por orientação.
    #    O plano não define como (ex.: soma ou máximo): decidir e justificar.
    # 4. Gerar a figura com os 4 mapas de energia para o relatório.
    # 5. Otimizar a velocidade dos filtros (12/12).
    raise NotImplementedError("gabor_energy: responsável Fellype")
