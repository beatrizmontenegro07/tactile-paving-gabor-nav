"""Parâmetros numéricos do projeto.

Responsável: Beatriz (λ e σ são escolhidos por Fellype).

Todos os parâmetros ficam aqui, nunca soltos no código.
Valores None ainda precisam ser definidos ou calibrados pelo grupo.
"""

# --- Rótulos das classes ---
COMUM = 0
DIRECIONAL = 1
ALERTA = 2

# --- Pré-processamento (Etapa 1) ---
FRAME_WIDTH = 480  # largura fixa em px; reduzir para 320 se não atingir 10 FPS
ROI_START = 0.5  # a região de interesse é a metade inferior do quadro

CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)
BLUR_SIGMA = 1.0

# --- Banco de Gabor (Etapa 2): 4 orientações x 2 escalas ---
ORIENTATIONS_DEG = (0, 45, 90, 135)

# TODO (Fellype): medir nas fotos já redimensionadas a distância, em pixels,
# entre as barras e entre os domos, e testar 2 valores de λ. Ex.: (λ1, λ2).
LAMBDAS = None
# TODO (Fellype): escolher σ, γ e ψ olhando as fotos.
SIGMA = None
GAMMA = None
PSI = None
# TODO (Fellype): σ da gaussiana grande que suaviza os mapas de energia.
ENERGY_BLUR_SIGMA = None

# --- Atributos e classificação por blocos (Etapa 3) ---
BLOCK_SIZE = 32  # blocos de 32x32 px
# Menor valor aceito para E_min no cálculo da anisotropia (evita divisão por 0)
ANISOTROPY_EPS = 1e-6

# TODO (Beatriz, com apoio de Fellype): escolher os limiares no gráfico
# "energia total x anisotropia", usando só as fotos de calibração.
THRESHOLDS = {
    "energy": None,
    "anisotropy": None,
}

# --- Pós-processamento (Etapa 4) ---
HISTORY_SIZE = 5  # voto da maioria nos últimos 5 quadros

# Em blocos. Usar valor ímpar: elemento par desloca a máscara.
MORPH_KERNEL_SIZE = 3
MIN_REGION_BLOCKS = 6  # regiões táteis menores que isso são descartadas

# --- Interrupções (Etapa 5) ---
# TODO (Beatriz): fração mínima de blocos táteis por linha e K, o número de
# linhas seguidas abaixo dela que caracteriza uma interrupção.
#    Valores iniciais, a ajustar nos vídeos.
MIN_TACTILE_FRACTION = 0.5
GAP_MIN_ROWS = 2
# Uma coluna (no sentido da trilha) faz parte da trilha quando tem piso tátil
# em pelo menos esta fração das linhas que a coluna mais ocupada tem.
TRAIL_COLUMN_OCCUPANCY = 0.5

# --- Degraus (Etapa 6, extra) ---
STEP_BLUR_SIGMA = 3.0  # suaviza mais que a Etapa 1: o degrau é uma borda grande
STEP_PEAK_THRESHOLD = 0.15  # força mínima da borda (resposta do Sobel)
STEP_ROW_TOLERANCE = 5  # px que a borda pode variar em torno da linha
# O degrau raramente aparece na horizontal: a projeção é repetida inclinada
STEP_ANGLES_DEG = tuple(range(-30, 31, 5))
STEP_MIN_WIDTH_FRACTION = 0.55  # fração da largura que a borda atravessa
# Quadros seguidos para sinalizar "possível degrau" (8 = 0,27 s a 30 fps). Se o
# laço de vídeo pular quadros, reduzir na mesma proporção.
STEP_MIN_FRAMES = 8

# --- Tempo real (Etapa 7) ---
TARGET_FPS = 10  # meta mínima a 480 px de largura

# Cores da sobreposição, em BGR (padrão do OpenCV)
COLOR_DIRECIONAL = (0, 255, 0)  # verde
COLOR_ALERTA = (0, 255, 255)  # amarelo
COLOR_INTERRUPCAO = (0, 0, 255)  # vermelho
COLOR_DEGRAU = (255, 0, 0)  # azul

# --- Gabarito (src/dataset.py) ---
# Faixa de azul em HSV do OpenCV (H vai de 0 a 179). Só monta os rótulos dos
# vídeos do grupo; o sistema não usa cor.
LABEL_BLUE_LOW = (90, 60, 60)
LABEL_BLUE_HIGH = (118, 255, 255)
LABEL_CLOSE_SIZE = 21  # px, no tamanho original do quadro
