"""Etapa 4 - Pós-processamento da máscara de classes.

Responsável: Georgiana
"""

import cv2
import numpy as np

from src import config

TACTILE = (config.DIRECIONAL, config.ALERTA)


def majority_vote(grids: list[np.ndarray]) -> np.ndarray:
    """Voto da maioria, bloco a bloco, entre várias grades de rótulos.

    O último item de grids é o quadro atual, que decide em caso de empate.
    """
    stack = np.stack(grids)
    classes = (config.COMUM, *TACTILE)
    votes = np.stack([(stack == c).sum(axis=0) for c in classes]).astype(float)
    for c in classes:
        votes[c] += 0.5 * (stack[-1] == c)  # desempate a favor do quadro atual
    return votes.argmax(axis=0).astype(np.uint8)


def apply_morphology(labels: np.ndarray) -> np.ndarray:
    """Fechamento e abertura na máscara de cada classe tátil.

    O fechamento tapa furos na trilha; a abertura apaga blocos isolados. O
    fechamento vem primeiro porque a trilha tem só 3 ou 4 blocos de largura:
    abrir uma trilha ainda furada apagaria boa parte dela.
    """
    size = config.MORPH_KERNEL_SIZE
    kernel = np.ones((size, size), np.uint8)
    cleaned = np.full(labels.shape, config.COMUM, dtype=np.uint8)
    masks = {}
    for c in TACTILE:
        mask = (labels == c).astype(np.uint8)
        # Moldura de calçada comum: sem ela, o OpenCV trata o lado de fora como
        # piso e o fechamento estica a trilha até a borda da grade
        mask = cv2.copyMakeBorder(mask, size, size, size, size, cv2.BORDER_CONSTANT)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)[size:-size, size:-size]
        masks[c] = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) > 0
        cleaned[masks[c]] = c
    # Onde as duas classes se sobrepõem, vale o rótulo original do bloco. Se ele
    # era comum (furo tapado pelas duas), fica alerta, a opção mais segura.
    for c in TACTILE:
        cleaned[masks[c] & (labels == c)] = c
    return cleaned


def remove_small_regions(labels: np.ndarray) -> np.ndarray:
    """Descarta regiões táteis com menos de config.MIN_REGION_BLOCKS blocos.

    Direcional e alerta contam juntos: um alerta pequeno ligado à trilha faz
    parte dela e não deve ser apagado.
    """
    cleaned = labels.copy()
    tactile = (labels != config.COMUM).astype(np.uint8)
    n, regions, stats, _ = cv2.connectedComponentsWithStats(tactile, connectivity=8)
    for i in range(1, n):  # a região 0 é o fundo
        if stats[i, cv2.CC_STAT_AREA] < config.MIN_REGION_BLOCKS:
            cleaned[regions == i] = config.COMUM
    return cleaned


def clean_mask(labels: np.ndarray, history: list[np.ndarray]) -> np.ndarray:
    """Remove o ruído da máscara e a estabiliza ao longo do vídeo.

    Entrada:
        labels: grade de rótulos do quadro atual (0, 1 ou 2).
        history: grades de rótulos dos quadros anteriores, da mais antiga para a
            mais nova (lista vazia quando a entrada é uma foto). Guardar a saída
            de classify_blocks, e não a de clean_mask: com a saída já limpa, um
            erro antigo continuaria votando a favor de si mesmo.
    Saída:
        Grade de rótulos limpa e estável, com o mesmo formato de labels.

    Uso no laço de vídeo:
        cleaned = clean_mask(labels, history)
        history.append(labels)

    O fechamento tapa falhas de até MORPH_KERNEL_SIZE - 1 blocos. Por isso
    config.GAP_MIN_ROWS deve ser pelo menos igual a MORPH_KERNEL_SIZE.
    """
    labels = np.asarray(labels, dtype=np.uint8)
    if labels.size == 0:
        return labels.copy()

    previous = list(history)[-(config.HISTORY_SIZE - 1) :]
    # Grades de outro tamanho (vídeo trocado) não podem votar
    previous = [np.asarray(h) for h in previous if np.shape(h) == labels.shape]

    voted = majority_vote([*previous, labels])
    return remove_small_regions(apply_morphology(voted))
