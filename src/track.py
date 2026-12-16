"""Etapa 5 - Detecção de interrupções na trilha tátil.

Responsável: Beatriz
"""

import cv2
import numpy as np

from src import config


def largest_region(labels: np.ndarray) -> np.ndarray:
    """Encontra a maior região conectada de piso tátil (direcional ou alerta).

    Entrada:
        labels: grade de rótulos.
    Saída:
        Máscara booleana com o formato de labels, verdadeira nos blocos da
        maior região. Toda falsa se não houver piso tátil.
    """
    
    tactile = (labels != config.COMUM).astype(np.uint8) 
    if tactile.size == 0 or not tactile.any():
        return np.zeros(labels.shape, dtype=bool)

    # agrupa os componentes em grupos, utiliza vizinhança-8
    n, components, stats, _ = cv2.connectedComponentsWithStats(
        tactile, connectivity=8
    )
    
    # O componente 0 é o fundo; procura o maior entre os demais
    biggest = 1 + int(np.argmax(stats[1:n, cv2.CC_STAT_AREA]))
    return components == biggest


def trail_orientation(labels: np.ndarray, orientation: np.ndarray) -> float | None:
    """Orientação dominante da trilha, para passar a find_gaps.

    Entrada:
        labels: grade de rótulos limpa.
        orientation: grade de orientações dominantes por bloco, em graus
            (a chave "orientation" de block_features).
    Saída:
        A orientação mais frequente entre os blocos direcionais da maior
        região de piso tátil, ou None se ela não tiver blocos direcionais.
    """
    labels = np.asarray(labels)
    orientation = np.asarray(orientation)
    if labels.shape != orientation.shape:
        raise ValueError(
            f"Grades com formatos diferentes: rótulos {labels.shape}, "
            f"orientação {orientation.shape}."
        )
        
    # marca os blocos que estão na trilha e são direcionais. se não sobrou nehum bloco a trilha é de alerta e retorna None
    directional = largest_region(labels) & (labels == config.DIRECIONAL) 
    if not directional.any():
        return None

    # Os blocos de alerta ficam de fora: neles a orientação não tem sentido
    values, counts = np.unique(orientation[directional], return_counts=True)
    return float(values[np.argmax(counts)])


def find_gaps(labels: np.ndarray, orientation: float) -> list[tuple[int, int]]:
    """Percorre a trilha tátil e encontra falhas de continuidade.

    Entrada:
        labels: grade de rótulos limpa.
        orientation: orientação dominante da trilha (a do Gabor mais forte),
            em graus.
    Saída:
        Lista de interrupções, como posições (linha, coluna) na grade de
        blocos. Lista vazia se a trilha for contínua.

    Obs.: a orientação do Gabor (θ) é perpendicular às barras, e as barras são
    paralelas à caminhada. A direção da trilha é, portanto, θ + 90°.
    """
    # TODO (Beatriz):
    # 1. Pegar a maior região de piso tátil e sua orientação dominante.
    # 2. Percorrer a trilha nessa direção, linha de blocos por linha de
    #    blocos, medindo a fração de blocos táteis.
    # 3. Se a fração ficar abaixo do limiar (config.MIN_TACTILE_FRACTION) por
    #    K linhas seguidas (config.GAP_MIN_ROWS), marcar interrupção.
    # 4. Caso especial: trilha direcional que termina em piso de alerta NÃO é
    #    interrupção (mudança de direção ou perigo à frente).
    
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"labels deve ser uma grade 2D, recebeu {labels.shape}.")
    if not np.isfinite(orientation):
        raise ValueError(f"orientation inválida: {orientation}.")
    for name in ("MIN_TACTILE_FRACTION", "GAP_MIN_ROWS", "TRAIL_COLUMN_OCCUPANCY"):
        if getattr(config, name) is None:
            raise ValueError(f"Parâmetro não definido: config.{name}.")

    # Considera como trilha a maior região de blocos tateis
    region = largest_region(labels)
    if not region.any():
        return []

    # Para cada bloco calcula duas novas coordenadas:
    #   along: em que altura da trilha o bloco está (a "linha da trilha").
    #   across: em que faixa lateral da trilha ele está (a "coluna da trilha").
    theta = np.deg2rad(orientation)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    step = max(abs(cos_t), abs(sin_t))  # espaçamento entre linhas da trilha
    rows, cols = np.indices(labels.shape)
    along = np.rint((rows * cos_t - cols * sin_t) / step).astype(int)
    across = np.rint((rows * sin_t + cols * cos_t) / step).astype(int)

    # along = linha cresce para baixo, necessário inverter o sentido
    if cos_t > 0:
        along = -along
    has_far_end = abs(cos_t) > 1e-6

    # Uma coluna entra quando a maior região aparece em boa parte das linhas dela
    pairs = np.unique(np.stack([across[region], along[region]], axis=1), axis=0)
    cols_ids, occupancy = np.unique(pairs[:, 0], return_counts=True)
    min_occupancy = config.TRAIL_COLUMN_OCCUPANCY * occupancy.max()
    trail_cols = cols_ids[occupancy >= min_occupancy]
    in_trail = np.isin(across, trail_cols)

    # percorrer a trilha linha por linha, medindo a fração de blocos táteis dentro das colunas da trilha
    tactile = labels != config.COMUM
    keys = np.unique(along[in_trail])  # em ordem: de perto para longe
    fractions = []
    has_alert = []
    for key in keys:
        cells = in_trail & (along == key)
        fractions.append(tactile[cells].mean())
        has_alert.append(bool((labels[cells] == config.ALERTA).any()))
    low = np.array(fractions) < config.MIN_TACTILE_FRACTION

    # achar sequências de linhas vazias
    gaps = [] #guarda as interrupçoes encontradas
    last = len(keys) - 1
    i = 0
    while i <= last:
        if not low[i]: #se nao ta vazia, passa para proxima posição
            i += 1
            continue
        j = i
        while j + 1 <= last and low[j + 1]: #linha vazia, marca i e j avança até encontrar a ultima linha vazia
            j += 1
        start, end = i, j # demarca a falha
        i = j + 1

        if end - start + 1 < config.GAP_MIN_ROWS:
            continue  # falha curta demais: ruído, não interrupção
        if start == 0:
            # Começo da trilha
            continue
        if end == last:
            # A trilha some e não volta até o fim da imagem.
            if not has_far_end:
                continue
            # terminar em piso de alerta é o comportamento correto
            if has_alert[start - 1]:
                continue

        cells = in_trail & np.isin(along, keys[start : end + 1]) # pega as linhas da falha
        
        # Posição da falha: o centro dos blocos dela (0,5 arredonda para cima).
        center_row = int(np.floor(rows[cells].mean() + 0.5))
        center_col = int(np.floor(cols[cells].mean() + 0.5))
        gaps.append((center_row, center_col))

    return gaps


def confirm_gaps(history: list[list[tuple[int, int]]]) -> bool:
    """Diz se o aviso de interrupção deve estar ativo no quadro atual.

    Uma falha de classificação costuma durar poucos quadros. Por isso o aviso só
    sai depois de config.GAP_CONFIRM_FRAMES quadros seguidos com interrupção, e
    continua por mais config.GAP_HOLD_FRAMES quadros, para dar tempo de perceber.

    Entrada:
        history: saídas de find_gaps, da mais antiga para a mais nova. Bastam os
            últimos GAP_CONFIRM_FRAMES + GAP_HOLD_FRAMES quadros.
    Saída:
        True se o aviso estiver ativo.
    """
    n = config.GAP_CONFIRM_FRAMES
    recent = list(history)[-(n + config.GAP_HOLD_FRAMES) :]
    run = 0  # quadros seguidos com interrupção
    for gaps in recent:
        run = run + 1 if gaps else 0
        if run >= n:
            return True
    return False
