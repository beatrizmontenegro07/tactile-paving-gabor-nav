"""Parâmetros numéricos do projeto.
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
LAMBDAS = (8, 14) #valor provisório, precisa ser calibrado
SIGMA = 9.0 #valor provisório, precisa ser calibrado
GAMMA = 0.5 #valor provisório, precisa ser calibrado
PSI = 0.0 #valor provisório, precisa ser calibrado
ENERGY_BLUR_SIGMA = 16 #valor provisório, precisa ser calibrado
# Redução dos mapas de energia no tempo real, em px. Deve dividir BLOCK_SIZE.
# A energia vira média por bloco de 32 px, então não precisa de resolução cheia.
ENERGY_STEP = 8

# --- Atributos e classificação por blocos (Etapa 3) ---
BLOCK_SIZE = 32  # blocos de 32x32 px
# Menor valor aceito para E_min no cálculo da anisotropia (evita divisão por 0)
ANISOTROPY_EPS = 1e-6

THRESHOLDS = {
    "energy": 1.20,  #valor provisório, precisa ser calibrado 
    "anisotropy": 3.00,  #valor provisório, precisa ser calibrado
}

# --- Pós-processamento (Etapa 4) ---
HISTORY_SIZE = 5  # voto da maioria nos últimos 5 quadros

# Em blocos. Usar valor ímpar: elemento par desloca a máscara.
MORPH_KERNEL_SIZE = 3
MIN_REGION_BLOCKS = 6  # regiões táteis menores que isso são descartadas

# --- Interrupções (Etapa 5) ---
MIN_TACTILE_FRACTION = 0.5 #fração mínima de blocos táteis por linha
GAP_MIN_ROWS = 3 #numero de linhas seguidades que caracteriza uma interrupção
TRAIL_COLUMN_OCCUPANCY = 0.5
# O aviso só sai se a interrupção aparecer em todos estes quadros seguidos.
# Escolhido nos vídeos video1, liepe1 e liepe2: precisa ser validado em outros.
GAP_CONFIRM_FRAMES = 5
GAP_HOLD_FRAMES = 30  # quadros em que o aviso continua na tela (1 s a 30 fps)

# --- Degraus (Etapa 6) ---
STEP_BLUR_SIGMA = 3.0  # suaviza mais que a Etapa 1: o degrau é uma borda grande
STEP_PEAK_THRESHOLD = 0.15  # força mínima da borda (resposta do Sobel)
STEP_ROW_TOLERANCE = 5  # px que a borda pode variar em torno da linha
STEP_ANGLES_DEG = tuple(range(-30, 31, 5))
STEP_MIN_WIDTH_FRACTION = 0.55  # fração da largura que a borda atravessa
STEP_MIN_FRAMES = 8

# --- Tempo real (Etapa 7) ---
TARGET_FPS = 10  # meta mínima a 480 px de largura
GABOR_THREADS = 4  # filtros do banco calculados ao mesmo tempo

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
