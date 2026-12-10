"""Etapa 7 - Tempo real, sobreposição colorida e FPS.

Responsável: Beatriz

Uso:
    python -m src.realtime --video data/raw/videos/<arquivo>
"""

import argparse


def run(source: str) -> None:
    """Executa o pipeline completo, quadro a quadro.

    Entrada:
        source: arquivo de vídeo ou URL do stream do celular.
    Saída:
        Janela com a sobreposição e vídeo salvo em outputs/videos/.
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
    raise NotImplementedError("run: responsável Beatriz")


def main() -> None:
    """Lê os argumentos da linha de comando e chama run."""
    parser = argparse.ArgumentParser(
        description="Detecção de piso tátil e interrupções em vídeo."
    )
    parser.add_argument(
        "--video", required=True, help="arquivo de vídeo ou URL do celular"
    )
    args = parser.parse_args()
    run(args.video)


if __name__ == "__main__":
    main()
