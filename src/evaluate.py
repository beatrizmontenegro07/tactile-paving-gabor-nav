"""Validação: matriz de confusão, interrupções, FPS e figuras.

Responsável: Beatriz (rótulos dos blocos: Georgiana)

Importante: as fotos de teste não podem ter sido usadas na calibração.
"""

import numpy as np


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
    # TODO (Beatriz):
    # 1. Plotar os blocos rotulados, com uma cor por classe.
    # 2. Desenhar os limiares escolhidos: o gráfico vai para o relatório como
    #    justificativa.
    raise NotImplementedError("plot_energy_anisotropy: responsável Beatriz")


def confusion_matrix(true_labels: np.ndarray, pred_labels: np.ndarray) -> np.ndarray:
    """Calcula a matriz de confusão 3x3 nas fotos de teste.

    Entrada:
        true_labels: blocos rotulados por Georgiana (data/labels/).
        pred_labels: blocos classificados pelo sistema.
    Saída:
        Matriz 3x3 (linhas = classe real, colunas = classe prevista).
    """
    # TODO (Beatriz):
    # 1. Contar os pares (classe real, classe prevista).
    # 2. Calcular a acurácia por classe a partir da matriz.
    # 3. Salvar a figura da matriz em outputs/images/.
    raise NotImplementedError("confusion_matrix: responsável Beatriz")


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
    # TODO (Beatriz):
    # 1. Contar os valores em cada vídeo e calcular as perdas.
    # 2. Montar a tabela por vídeo para o relatório.
    raise NotImplementedError("evaluate_gaps: responsável Beatriz")


def measure_fps(source: str, width: int) -> float:
    """Mede o FPS médio do pipeline em uma resolução.

    Entrada:
        source: arquivo de vídeo.
        width: largura do quadro em pixels (ex.: 480 ou 320).
    Saída:
        FPS médio.
    """
    # TODO (Beatriz):
    # 1. Medir no notebook que será usado na apresentação.
    # 2. Repetir por resolução e montar a tabela de FPS do relatório.
    raise NotImplementedError("measure_fps: responsável Beatriz")


def save_pipeline_figures(image_path: str) -> None:
    """Salva as imagens intermediárias do pipeline em outputs/images/.

    Entrada:
        image_path: foto usada como exemplo.
    """
    # TODO (Beatriz consolida; cada um fornece as figuras da própria etapa):
    # - imagem original e pré-processada (Georgiana);
    # - 4 mapas de energia do Gabor (Fellype);
    # - espectro de potência típico de cada classe (Fellype);
    # - máscara antes e depois da morfologia (Georgiana);
    # - quadro final com sobreposição e interrupção marcada (Beatriz).
    raise NotImplementedError("save_pipeline_figures: responsável Beatriz")
