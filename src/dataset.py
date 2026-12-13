"""Conjunto de dados: extração de quadros e rótulos (gabarito).

Responsável: Georgiana

Uso (na raiz do repositório):
    python -m src.dataset

Lê data/labels/anotacoes.json e gera, para cada quadro anotado:
    data/raw/fotos/<conjunto>/<nome>.jpg   quadro original
    data/labels/<conjunto>/<nome>.png      máscara (0, 1 ou 2 em cada pixel)

Como a máscara é feita: nos vídeos do grupo o piso é azul, então a cor dá o
contorno e os polígonos dizem o que é alerta e o que é só tinta, sem relevo. Nos
vídeos do YouTube, só polígonos. A cor serve apenas para montar o gabarito: o
sistema trabalha em cinza e nunca a vê.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.preprocessing import resize_to_width, roi_bounds

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = ROOT / "data" / "raw" / "videos"
PHOTOS_DIR = ROOT / "data" / "raw" / "fotos"
LABELS_DIR = ROOT / "data" / "labels"
ANNOTATIONS = LABELS_DIR / "anotacoes.json"

CLASS_IDS = {
    "comum": config.COMUM,
    "direcional": config.DIRECIONAL,
    "alerta": config.ALERTA,
}


def load_annotations() -> dict[str, dict]:
    """Lê as anotações: nome do quadro -> vídeo, número, conjunto e polígonos."""
    with open(ANNOTATIONS, encoding="utf-8") as file:
        return json.load(file)


def blue_mask(image: np.ndarray) -> np.ndarray:
    """Máscara booleana dos pixels azuis, sem furos pequenos."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, config.LABEL_BLUE_LOW, config.LABEL_BLUE_HIGH)
    size = config.LABEL_CLOSE_SIZE
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    # A abertura tira pontos soltos; o fechamento cobre desgaste e sujeira
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0


def build_mask(image: np.ndarray, annotation: dict) -> np.ndarray:
    """Monta a máscara de classes de um quadro a partir da anotação.

    Os polígonos são aplicados em ordem, e o último prevalece. Com base "azul",
    tudo que é azul começa como direcional, e os polígonos de piso só valem
    sobre pixels azuis; por isso podem ser folgados do lado de fora do piso.
    """
    mask = np.full(image.shape[:2], config.COMUM, dtype=np.uint8)
    blue = None
    if annotation["base"] == "azul":
        blue = blue_mask(image)
        mask[blue] = config.DIRECIONAL

    for polygon in annotation["poligonos"]:
        area = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(area, [np.array(polygon["pontos"], np.int32)], 1)
        area = area > 0
        if blue is not None and polygon["classe"] != "comum":
            area &= blue
        mask[area] = CLASS_IDS[polygon["classe"]]
    return mask


def block_labels(mask: np.ndarray, size: int) -> np.ndarray:
    """Converte a máscara em uma grade de rótulos, na mesma grade do sistema.

    Entrada:
        mask: máscara de classes no tamanho original do quadro.
        size: tamanho do bloco em pixels (config.BLOCK_SIZE).
    Saída:
        Grade (linhas_de_blocos, colunas_de_blocos) da região de interesse, no
        formato de classify_blocks. Cada bloco recebe a classe da maioria dos
        seus pixels.
    """
    mask = resize_to_width(mask, config.FRAME_WIDTH, cv2.INTER_NEAREST)
    r0, r1, c0, c1 = roi_bounds(mask.shape)
    mask = mask[r0:r1, c0:c1]
    rows, cols = mask.shape[0] // size, mask.shape[1] // size
    blocks = mask[: rows * size, : cols * size].reshape(rows, size, cols, size)
    counts = [(blocks == c).sum(axis=(1, 3)) for c in CLASS_IDS.values()]
    return np.argmax(counts, axis=0).astype(np.uint8)


def load_split(split: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Carrega os pares (nome, quadro BGR, máscara) de um conjunto.

    split: "calibracao", "teste" ou "youtube".
    """
    pairs = []
    for name, annotation in load_annotations().items():
        if annotation["conjunto"] != split:
            continue
        image = cv2.imread(str(PHOTOS_DIR / split / f"{name}.jpg"))
        mask = cv2.imread(str(LABELS_DIR / split / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(
                f"Falta {name} em '{split}'. Rode: python -m src.dataset"
            )
        pairs.append((name, image, mask))
    return pairs


def extract_all() -> None:
    """Extrai os quadros anotados dos vídeos e salva as máscaras."""
    by_video: dict[str, dict[int, str]] = {}
    annotations = load_annotations()
    for name, annotation in annotations.items():
        by_video.setdefault(annotation["video"], {})[annotation["quadro"]] = name

    for video, frames in by_video.items():
        path = VIDEOS_DIR / video
        if not path.exists():
            print(f"[aviso] {video} não encontrado (ver data/README.md); pulando.")
            continue
        capture = cv2.VideoCapture(str(path))
        # Leitura em sequência: saltar direto para um quadro é impreciso em MP4
        for index in range(max(frames) + 1):
            if not capture.grab():
                break
            if index not in frames:
                continue
            name = frames.pop(index)
            annotation = annotations[name]
            image = capture.retrieve()[1]
            save_pair(name, annotation["conjunto"], image, build_mask(image, annotation))
        capture.release()
        if frames:
            print(f"[aviso] {video}: quadros não lidos: {sorted(frames)}")


def save_pair(name: str, split: str, image: np.ndarray, mask: np.ndarray) -> None:
    """Salva o quadro em JPG e a máscara em PNG (sem perda)."""
    for folder in (PHOTOS_DIR / split, LABELS_DIR / split):
        folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(PHOTOS_DIR / split / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95]
    )
    cv2.imwrite(str(LABELS_DIR / split / f"{name}.png"), mask)
    print(f"{split}/{name}")


if __name__ == "__main__":
    extract_all()
