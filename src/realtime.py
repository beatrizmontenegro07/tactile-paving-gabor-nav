"""Etapa 7 - Tempo real, sobreposição colorida e FPS.

Responsável: Beatriz

Uso:
    python -m src.realtime --video data/raw/videos/<arquivo>
    python -m src.realtime --video http://<ip-do-celular>:8080/video
    python -m src.realtime --video <arquivo> --sem-janela   (só grava o vídeo)
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.classify import classify_blocks
from src.features import block_features
from src.gabor import build_bank, gabor_energy
from src.postprocess import clean_mask
from src.preprocessing import preprocess, resize_to_width
from src.steps import confirm_step, detect_step
from src.track import find_gaps, trail_orientation

OUTPUT_DIR = Path("outputs/videos")

# Cor de cada classe na sobreposição (calçada comum não é pintada)
CLASS_COLORS = {
    config.DIRECIONAL: config.COLOR_DIRECIONAL,
    config.ALERTA: config.COLOR_ALERTA,
}


def draw_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    roi: tuple[int, int, int, int],
    gaps: list[tuple[int, int]],
    step_row: int | None,
    fps: float,
) -> np.ndarray:
    """Desenha os resultados de um quadro por cima da imagem.

    Entrada:
        image: quadro BGR, já no tamanho definido (config.FRAME_WIDTH).
        labels: grade de rótulos limpa, da região de interesse.
        roi: região de interesse (linha_inicial, linha_final, coluna_inicial,
            coluna_final).
        gaps: interrupções, em posições (linha, coluna) da grade.
        step_row: linha do degrau na imagem, ou None se não houver.
        fps: quadros por segundo, para escrever no canto.
    Saída:
        Nova imagem com a sobreposição (a entrada não é alterada).
    """
    out = image.copy()
    r0, r1, c0, c1 = roi
    size = config.BLOCK_SIZE

    # 1. Pinta os blocos táteis com transparência: monta uma camada colorida,
    #    mistura com a imagem e copia o resultado só onde há piso tátil.
    #    Tudo é feito só na região de interesse, que é onde há blocos.
    region = out[r0:r1, c0:c1]  # é uma "janela" de out: alterar region altera out
    layer = region.copy()
    painted = np.zeros(region.shape[:2], dtype=bool)
    for (row, col), label in np.ndenumerate(labels):
        if label in CLASS_COLORS:
            y, x = row * size, col * size
            layer[y : y + size, x : x + size] = CLASS_COLORS[label]
            painted[y : y + size, x : x + size] = True
    blended = cv2.addWeighted(layer, 0.4, region, 0.6, 0)
    region[painted] = blended[painted]

    # 2. Linha fina marcando o início da região de interesse
    cv2.line(out, (0, r0), (out.shape[1], r0), (255, 255, 255), 1)

    # 3. Interrupções: quadrado vermelho no bloco central de cada falha
    for row, col in gaps:
        y, x = r0 + row * size, c0 + col * size
        cv2.rectangle(out, (x, y), (x + size, y + size), config.COLOR_INTERRUPCAO, 3)
        cv2.putText(out, "INTERRUPCAO", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_INTERRUPCAO, 2)

    # 4. Degrau: linha azul de lado a lado
    if step_row is not None:
        cv2.line(out, (0, step_row), (out.shape[1], step_row), config.COLOR_DEGRAU, 3)
        cv2.putText(out, "POSSIVEL DEGRAU", (10, max(step_row - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_DEGRAU, 2)

    # 5. FPS no canto superior esquerdo (contorno preto para ler em fundo claro)
    text = f"FPS: {fps:.1f}"
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def run(source: str, show: bool = True, output_dir: Path = OUTPUT_DIR) -> float:
    """Executa o pipeline completo, quadro a quadro.

    Entrada:
        source: arquivo de vídeo ou URL do stream do celular.
        show: se True, mostra a janela (tecla q ou Esc fecha).
        output_dir: pasta onde o vídeo com a sobreposição é salvo.
    Saída:
        Janela com a sobreposição e vídeo salvo em outputs/videos/.
        Retorna o FPS médio do processamento, para a tabela do relatório.
    """
    # TODO (Beatriz):
    # 1. Abrir a fonte com cv2.VideoCapture e montar o banco de Gabor uma
    #    única vez, antes do laço.
    # 2. Para cada quadro, executar as etapas 1 a 6:
    #      preprocess -> gabor_energy -> block_features -> classify_blocks
    #      -> clean_mask -> find_gaps, e detect_step como ramo extra.
    # 3. Guardar os rótulos dos últimos quadros para clean_mask.
    # 4. Desenhar a sobreposição: verde = direcional, amarelo = alerta,
    #    vermelho = interrupção, azul = possível degrau.
    # 5. Medir e escrever o FPS no quadro. Meta: pelo menos 10 FPS a 480 px;
    #    se não atingir, usar 320 px ou processar 1 a cada 2 quadros.
    # 6. Mostrar a janela e salvar o vídeo de demonstração, que é a reserva
    #    caso a demo ao vivo falhe.
    # TODO (Georgiana): integrar os degraus (13/12), sinalizando "possível
    #    degrau" só após config.STEP_MIN_FRAMES quadros seguidos.

    # abre o video
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {source}")
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0

    # monta o banco de Gabor uma unica vez
    bank = build_bank()

    # Arquivo de saída
    output_dir.mkdir(parents=True, exist_ok=True)
    name = Path(source).stem if Path(source).exists() else "camera"
    output_path = output_dir / f"{name}_resultado.mp4"
    writer = None  # criado no primeiro quadro, quando o tamanho é conhecido

    history = []  # rótulos dos últimos quadros, para o voto em clean_mask
    step_rows = []  # saídas de detect_step dos últimos quadros
    frame_times = []  # tempo de processamento de cada quadro, em segundos
    fps = 0.0

    while True:
        ok, frame = capture.read()
        if not ok:
            break  # fim do vídeo 
        start = time.perf_counter()

        # etapas do pipeline 
        gray, roi = preprocess(frame) 
        r0, r1, c0, c1 = roi
        # Gabor só na região de interesse, com margem para a borda do filtro e
        # do desfoque não alterar a energia dentro dela (bem mais rápido)
        m = int(3 * config.SIGMA) + int(3 * config.ENERGY_BLUR_SIGMA) + 1
        R0, C0 = max(r0 - m, 0), max(c0 - m, 0)
        R1, C1 = min(r1 + m, gray.shape[0]), min(c1 + m, gray.shape[1])
        energy = gabor_energy(gray[R0:R1, C0:C1], bank)
        energy = energy[:, r0 - R0 : r1 - R0, c0 - C0 : c1 - C0]
        features = block_features(energy, config.BLOCK_SIZE) 
        labels = classify_blocks(features, config.THRESHOLDS)
        cleaned = clean_mask(labels, history) 

        # guarda os rótulos brutos
        history.append(labels)
        history = history[-config.HISTORY_SIZE :]
        
        # Interrupções
        theta = trail_orientation(cleaned, features["orientation"])  
        gaps = find_gaps(cleaned, theta) if theta is not None else []
        
        # degraus
        step_rows.append(detect_step(gray))
        step_rows = step_rows[-config.STEP_MIN_FRAMES :]
        step_row = step_rows[-1] if confirm_step(step_rows) else None

        # FPS, mede quanto tempo o processamento do quadro levou
        elapsed = time.perf_counter() - start
        frame_times.append(elapsed)
        fps = 1.0 / elapsed if fps == 0 else 0.9 * fps + 0.1 / elapsed

        # sobreposição do frame com blocos coloridos
        image = resize_to_width(frame, config.FRAME_WIDTH)
        out = draw_overlay(image, cleaned, roi, gaps, step_row, fps)

        # salvar e mostrar
        if writer is None:
            height, width = out.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, video_fps, (width, height))
        writer.write(out)

        if show:
            cv2.imshow("Piso tatil", out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q ou Esc
                break

    capture.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    if not frame_times:
        raise IOError(f"Nenhum quadro lido de: {source}")
    mean_fps = len(frame_times) / sum(frame_times)
    print(f"{len(frame_times)} quadros, FPS médio: {mean_fps:.1f}")
    print(f"Vídeo salvo em: {output_path}")
    return mean_fps


def main() -> None:
    """Lê os argumentos da linha de comando e chama run."""
    parser = argparse.ArgumentParser(
        description="Detecção de piso tátil e interrupções em vídeo."
    )
    parser.add_argument(
        "--video", required=True, help="arquivo de vídeo ou URL do celular"
    )
    parser.add_argument(
        "--sem-janela", action="store_true", help="não abre a janela, só salva o vídeo"
    )
    args = parser.parse_args()
    run(args.video, show=not args.sem_janela)


if __name__ == "__main__":
    main()
