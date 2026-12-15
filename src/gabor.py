"""Etapa 2 - Banco de filtros de Gabor.

Responsável: Fellype
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

from src import config

# Criado uma única vez: abrir threads a cada quadro custaria tempo
_POOL = ThreadPoolExecutor(max_workers=config.GABOR_THREADS)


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
    radius = int(np.ceil(3 * sigma)) #elemento que representa o raio do kernel, garantindo que a janela gaussiana seja suficientemente grande para capturar a maior parte da energia do filtro.
    coords = np.arange(-radius, radius + 1) #coordenadas x e y do kernel, variando de -radius a +radius, criando uma grade de pontos para calcular o valor do kernel em cada posição.
    x, y = np.meshgrid(coords, coords) #cria uma grade de pontos (x, y) para calcular o valor do kernel em cada posição.

    x_prime = x * np.cos(theta) + y * np.sin(theta) #valor x transformado (x') após a rotação pelo ângulo theta, usado na fórmula do kernel de Gabor.
    y_prime = -x * np.sin(theta) + y * np.cos(theta) #valor y transformado (y') após a rotação pelo ângulo theta, usado na fórmula do kernel de Gabor.

    gaussian = np.exp(
        -(x_prime**2 + gamma**2 * y_prime**2) / (2 * sigma**2) #aplicação do fator gaussiano na fórmula do kernel de Gabor, que controla a forma da janela gaussiana e a intensidade do filtro.
    )
    wave = np.cos(2 * np.pi * x_prime / lam + psi) #onda senoidal na fórmula do kernel de Gabor, que representa a oscilação da função de Gabor ao longo da direção x', controlada pelo comprimento de onda lam e pela fase psi.
    kernel = gaussian * wave #o kernel de Gabor é o produto da janela gaussiana e da onda senoidal, resultando em um filtro que responde a padrões específicos na imagem, dependendo dos parâmetros fornecidos.
    # Média zero: sem isso o kernel também responde ao brilho (sombras, manchas claras)
    return kernel - kernel.mean()


def build_bank() -> list[list[np.ndarray]]:
    """Monta o banco de kernels (4 orientações x 2 escalas).

    Saída:
        bank[i][j]: kernel da orientação i e da escala (λ) j, na ordem de
        config.ORIENTATIONS_DEG e config.LAMBDAS.
    """
    bank = []

    if (
        config.LAMBDAS is None
        or config.SIGMA is None
        or config.GAMMA is None
        or config.PSI is None
    ):
        raise ValueError("Parâmetros do banco de Gabor não totalmentes configurados.")

    for angle_deg in config.ORIENTATIONS_DEG:
        kernels = []

        # Converte a orientação de graus para radianos
        theta = np.deg2rad(angle_deg)
        #constroi um kernel de Gabor para cada combinação de orientação e escala (λ) definida nos parâmetros de configuração.
        for lambd in config.LAMBDAS:
            kernel = gabor_kernel(
                lam=lambd, #comprimento de onda (λ) do kernel, que define a distância entre as listras do padrão de Gabor.
                theta=theta, #ângulo de orientação (θ) do kernel, que define a direção em que a onda oscila, perpendicular às listras.
                sigma=config.SIGMA, #tamanho da janela gaussiana (σ) do kernel, que controla a largura da função de Gabor e a suavidade do filtro.
                gamma=config.GAMMA, #alongamento da janela (γ) do kernel, que controla a forma da função de Gabor, tornando-a mais alongada ou mais circular.
                psi=config.PSI #fase (ψ) do kernel, que define o deslocamento da onda senoidal na função de Gabor, afetando a posição das listras no padrão do filtro.
            )

            kernels.append(kernel)

        bank.append(kernels)

    return bank


def _kernel_energy(gray: np.ndarray, kernel: np.ndarray, step: int) -> np.ndarray:
    """Energia de um único kernel: módulo da resposta, suavizado."""
    response = cv2.filter2D(gray, cv2.CV_32F, kernel) # aplica o kernel de Gabor à imagem cinza
    magnitude = np.abs(response)
    border = cv2.BORDER_DEFAULT
    if step > 1:
        # Média de cada quadrado de step x step px. O filtro já rodou em resolução
        # cheia, então nenhum detalhe das barras e dos domos se perde aqui
        h, w = magnitude.shape
        magnitude = cv2.resize(
            magnitude, (w // step, h // step), interpolation=cv2.INTER_AREA
        )
        # O espelhamento padrão pula o ponto da borda. Aqui ele vale step px, e
        # pulá-lo alteraria a energia dos blocos do canto da imagem
        border = cv2.BORDER_REFLECT
    # energia = módulo da resposta suavizado por uma gaussiana grande, para reduzir
    # o ruído e destacar as regiões. O σ acompanha a redução do mapa
    sigma = config.ENERGY_BLUR_SIGMA / step
    return cv2.GaussianBlur(magnitude, (0, 0), sigma, borderType=border)


def gabor_energy(
    gray: np.ndarray, bank: list[list[np.ndarray]], step: int = 1
) -> np.ndarray:
    """Calcula o mapa de energia de cada orientação.

    Entrada:
        gray: imagem cinza float32 em [0, 1].
        bank: banco de kernels criado por build_bank.
        step: redução dos mapas de energia. Com 1, saem no tamanho de gray. Com
            8, cada ponto resume 8x8 px, e o desfoque, que é a parte mais lenta,
            fica bem mais rápido. H e W devem ser múltiplos de step.
    Saída:
        Array (n_orientações, H / step, W / step) com as energias.
    """
    if config.ENERGY_BLUR_SIGMA is None:
        raise ValueError("ENERGY_BLUR_SIGMA não configurado.")
    if step < 1 or gray.shape[0] % step or gray.shape[1] % step:
        raise ValueError(
            f"step deve ser positivo e dividir a imagem {gray.shape}, recebeu {step}."
        )

    # Os kernels são independentes entre si, então rodam em paralelo
    tasks = [
        [_POOL.submit(_kernel_energy, gray, kernel, step) for kernel in kernels]
        for kernels in bank  # uma lista de kernels (escalas) por orientação
    ]

    energies = []
    for scale_tasks in tasks:
        scale_energies = [task.result() for task in scale_tasks]
        # Máximo entre as escalas: vale a escala cujo λ melhor casa com a
        # textura, sem diluir a resposta com a escala que não casa.
        energies.append(np.maximum.reduce(scale_energies))

    return np.stack(energies) #retorna as energias calculadas para cada orientação