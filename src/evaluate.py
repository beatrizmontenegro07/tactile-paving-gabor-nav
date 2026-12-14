"""Validação: matriz de confusão, interrupções, FPS e figuras.

Responsável: Beatriz (rótulos dos blocos: Georgiana)
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src import config, realtime
from src.classify import classify_blocks
from src.features import block_features
from src.gabor import build_bank, gabor_energy
from src.postprocess import clean_mask
from src.preprocessing import preprocess, resize_to_width
from src.spectrum import power_spectrum
from src.track import find_gaps, trail_orientation

CLASS_NAMES = ["Comum", "Direcional", "Alerta"]  # rótulos 0, 1 e 2
IMAGES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "images"


def plot_energy_anisotropy(
    features: dict[str, np.ndarray], true_labels: np.ndarray
) -> None:
    """Gera o gráfico de dispersão "energia total x anisotropia".

    Entrada:
        features: atributos dos blocos das fotos de calibração.
        true_labels: classe real de cada bloco.
    Saída:
        Figura salva em outputs/images/.
    """
    # 1. Um grupo de pontos para cada classe
    for label in range(3):
        chosen = true_labels == label
        plt.scatter(features["energy"][chosen], features["anisotropy"][chosen],
                    s=8, alpha=0.5, label=CLASS_NAMES[label])

    # 2. Limiares: à esquerda da linha vertical fica o comum; à direita, acima
    #    da linha horizontal fica o direcional e abaixo, o alerta
    plt.axvline(config.THRESHOLDS["energy"], color="black", linestyle="--")
    plt.axhline(config.THRESHOLDS["anisotropy"], color="black", linestyle="--")
    plt.yscale("log")  # a anisotropia é uma razão: em log os pontos se espalham
    plt.xlabel("Energia total")
    plt.ylabel("Anisotropia")
    plt.legend()
    plt.savefig(IMAGES_DIR / "energia_anisotropia.png")
    plt.close()


def confusion_matrix(true_labels: np.ndarray, pred_labels: np.ndarray) -> np.ndarray:
    """Calcula a matriz de confusão 3x3 nas fotos de teste.

    Entrada:
        true_labels: blocos rotulados por Georgiana (data/labels/).
        pred_labels: blocos classificados pelo sistema.
    Saída:
        Matriz 3x3 (linhas = classe real, colunas = classe prevista).
    """
    matrix = np.zeros((3, 3), dtype=int)
    for real, predicted in zip(np.ravel(true_labels), np.ravel(pred_labels)):
        matrix[real, predicted] += 1

    # 2. Acurácia de cada classe = acertos / total de blocos daquela classe
    print("Acurácia (comum, direcional, alerta):", matrix.diagonal() / matrix.sum(axis=1))

    # 3. Figura com o número de blocos em cada célula
    plt.imshow(matrix, cmap="Blues")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, matrix[i, j], ha="center", color="red")
    plt.xticks(range(3), CLASS_NAMES)
    plt.yticks(range(3), CLASS_NAMES)
    plt.xlabel("Classe prevista")
    plt.ylabel("Classe real")
    plt.savefig(IMAGES_DIR / "matriz_confusao.png")
    plt.close()
    return matrix


def evaluate_gaps(
    n_real: int, n_hits: int, n_false_alarms: int
) -> dict[str, int]:
    """Resume a detecção de interrupções em um vídeo.

    Entrada:
        n_real: interrupções reais, contadas assistindo ao vídeo.
        n_hits: interrupções reais que o sistema detectou.
        n_false_alarms: detecções que não eram interrupções.
    Saída:
        Acertos, perdas e alarmes falsos (uma linha da tabela por vídeo).
    """
    n_missed = n_real - n_hits  # interrupções reais que o sistema não viu
    print(f"| {n_real} | {n_hits} | {n_missed} | {n_false_alarms} |")  # linha da tabela
    return {"acertos": n_hits, "perdas": n_missed, "alarmes_falsos": n_false_alarms}


def measure_fps(source: str, width: int) -> float:
    """Mede o FPS médio do pipeline em uma resolução.

    Entrada:
        source: arquivo de vídeo.
        width: largura do quadro em pixels (ex.: 480 ou 320).
    Saída:
        FPS médio.
    """
    original_width = config.FRAME_WIDTH
    config.FRAME_WIDTH = width  # o pipeline lê a largura do config
    fps = realtime.run(source, show=False)  # o próprio run já mede o FPS
    config.FRAME_WIDTH = original_width
    print(f"| {width} px | {fps:.1f} FPS |")  # linha da tabela
    return fps


def save_pipeline_figures(image_path: str) -> None:
    """Salva as imagens intermediárias do pipeline em outputs/images/.

    Entrada:
        image_path: foto usada como exemplo.
    """
    frame = cv2.imread(image_path)
    gray, (r0, r1, c0, c1) = preprocess(frame)
    energy = gabor_energy(gray, build_bank())
    features = block_features(energy[:, r0:r1, c0:c1], config.BLOCK_SIZE)
    labels = classify_blocks(features, config.THRESHOLDS)
    cleaned = clean_mask(labels, [])  # foto: não há quadros anteriores
    theta = trail_orientation(cleaned, features["orientation"])
    gaps = find_gaps(cleaned, theta) if theta is not None else []
    image = resize_to_width(frame, config.FRAME_WIDTH)
    overlay = realtime.draw_overlay(image, cleaned, (r0, r1, c0, c1), gaps, None, 0)

    # Espectro de um bloco de cada classe: o primeiro que aparece na foto
    size = config.BLOCK_SIZE
    spectra = []
    for label in range(3):
        rows, cols = np.nonzero(cleaned == label)
        if len(rows) > 0:  # pula a classe que não aparece na foto
            y, x = r0 + rows[0] * size, c0 + cols[0] * size
            spectra.append(power_spectrum(gray[y : y + size, x : x + size]))

    # Cada figura: nome do arquivo, imagens lado a lado e o título de cada uma
    figures = {
        "1_preprocessamento": ([cv2.cvtColor(image, cv2.COLOR_BGR2RGB), gray],
                               ["Original", "Pré-processada"]),
        "2_gabor": (list(energy), [f"θ = {a}°" for a in config.ORIENTATIONS_DEG]),
        "3_espectro": (spectra, CLASS_NAMES),
        "4_mascara": ([labels, cleaned], ["Antes da limpeza", "Depois da limpeza"]),
        "5_resultado": ([cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)], ["Resultado"]),
    }
    for name, (images, titles) in figures.items():
        # Gabor: todos os mapas na mesma escala, para comparar as orientações
        cmap, vmin, vmax = "gray", None, None
        if name == "2_gabor":
            cmap, vmin, vmax = "inferno", 0, energy.max()
        if name == "4_mascara":
            cmap, vmin, vmax = ListedColormap(["lightgray", "green", "gold"]), 0, 2

        plt.figure(figsize=(4 * len(images), 5))
        for i, img in enumerate(images):
            plt.subplot(1, len(images), i + 1)
            plt.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            plt.title(titles[i])
            plt.axis("off")
        if name == "2_gabor":
            plt.suptitle("Energia do Gabor em cada orientação (claro = mais energia)")
        if name == "4_mascara":
            plt.suptitle("cinza = comum, verde = direcional, amarelo = alerta")
        plt.tight_layout()  # tira os espaços em branco entre título e imagens
        plt.savefig(IMAGES_DIR / f"pipeline_{name}.png", bbox_inches="tight")
        plt.close()

if __name__ == "__main__":
    # python -m src.evaluate: gráfico da calibração e matriz de confusão do teste
    from src.dataset import block_labels, load_split

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    bank = build_bank()
    for split in ["calibracao", "teste"]:
        energy, anisotropy, true_labels = [], [], []
        for _name, image, mask in load_split(split):
            gray, (r0, r1, c0, c1) = preprocess(image)
            feats = block_features(gabor_energy(gray, bank)[:, r0:r1, c0:c1], config.BLOCK_SIZE)
            energy.append(feats["energy"].ravel())
            anisotropy.append(feats["anisotropy"].ravel())
            true_labels.append(block_labels(mask, config.BLOCK_SIZE).ravel())
        features = {"energy": np.concatenate(energy), "anisotropy": np.concatenate(anisotropy)}
        true_labels = np.concatenate(true_labels)

        if split == "calibracao":
            plot_energy_anisotropy(features, true_labels)
        else:
            confusion_matrix(true_labels, classify_blocks(features, config.THRESHOLDS))