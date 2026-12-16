"""Testes de find_gaps e funções auxiliares (src/track.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_track -v

As grades são desenhadas como texto, com a linha 0 em cima (longe da câmera)
e a última linha embaixo (perto da câmera):
    .  calçada comum      D  piso direcional      A  piso de alerta
"""

import unittest
from unittest import mock

import numpy as np

from src import config
from src.track import confirm_gaps, find_gaps, largest_region, trail_orientation

CODES = {".": config.COMUM, "D": config.DIRECIONAL, "A": config.ALERTA}

# Orientação do Gabor (θ) de cada tipo de trilha. A trilha é perpendicular.
VERTICAL = 0.0  # barras verticais: trilha de cima para baixo
HORIZONTAL = 90.0  # barras horizontais: trilha da esquerda para a direita
DIAGONAL = 45.0  # trilha em "/"


def grid(text):
    """Converte o desenho em texto numa grade de rótulos."""
    lines = [line.strip() for line in text.strip().splitlines()]
    return np.array([[CODES[ch] for ch in line] for line in lines], dtype=np.uint8)


class TrackTestCase(unittest.TestCase):
    """Fixa os parâmetros, para os testes não dependerem do config.py."""

    def setUp(self):
        patcher = mock.patch.multiple(
            config,
            MIN_TACTILE_FRACTION=0.5,
            GAP_MIN_ROWS=2,
            TRAIL_COLUMN_OCCUPANCY=0.5,
        )
        patcher.start()
        self.addCleanup(patcher.stop)


class TestTrilhaVertical(TrackTestCase):
    """Caso principal: câmera apontada para a frente, trilha em pé."""

    def test_trilha_continua(self):
        labels = grid("""
            ..DD..
            ..DD..
            ..DD..
            ..DD..
            ..DD..
            ..DD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])

    def test_interrupcao_no_meio(self):
        labels = grid("""
            ..DD..
            ..DD..
            ......
            ......
            ..DD..
            ..DD..
        """)
        # Centro das linhas 2 e 3, colunas 2 e 3 (2,5 arredonda para 3).
        self.assertEqual(find_gaps(labels, VERTICAL), [(3, 3)])

    def test_falha_curta_e_ignorada(self):
        # Uma linha só (menor que GAP_MIN_ROWS = 2): ruído, não interrupção.
        labels = grid("""
            ..DD..
            ..DD..
            ......
            ..DD..
            ..DD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])

    def test_falha_parcial_nao_conta(self):
        # Metade da largura ainda é tátil: fração 0.5, não fica abaixo do limiar.
        labels = grid("""
            ..DD..
            ..D...
            ..D...
            ..DD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])

    def test_duas_interrupcoes_de_perto_para_longe(self):
        labels = grid("""
            ..DD..
            ......
            ......
            ..DD..
            ......
            ......
            ..DD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [(5, 3), (2, 3)])

    def test_trilha_que_termina_sem_alerta(self):
        # A trilha some e não volta até o topo: interrupção.
        labels = grid("""
            ......
            ......
            ..DD..
            ..DD..
            ..DD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [(1, 3)])

    def test_trilha_que_termina_em_alerta(self):
        # Caso especial do plano: direcional que termina em alerta está certo.
        labels = grid("""
            ......
            ......
            ..AA..
            ..DD..
            ..DD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])

    def test_alerta_no_meio_conta_como_tatil(self):
        labels = grid("""
            ..DD..
            ..DD..
            .AAAA.
            .AAAA.
            ..DD..
            ..DD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])

    def test_pe_cobrindo_o_comeco_e_ignorado(self):
        # Linhas de baixo sem piso tátil: o pé da pessoa em cima da trilha.
        labels = grid("""
            ..DD..
            ..DD..
            ..DD..
            ......
            ......
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])

    def test_perspectiva_trilha_mais_estreita_ao_longe(self):
        labels = grid("""
            ...D...
            ...D...
            ..DD...
            ..DDD..
            ..DDD..
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])


class TestOutrasDirecoes(TrackTestCase):
    """Trilhas horizontais e diagonais."""

    def test_horizontal_continua(self):
        labels = grid("""
            ........
            DDDDDDDD
            DDDDDDDD
            ........
        """)
        self.assertEqual(find_gaps(labels, HORIZONTAL), [])

    def test_horizontal_com_interrupcao(self):
        labels = grid("""
            ........
            DDD..DDD
            DDD..DDD
            ........
        """)
        self.assertEqual(find_gaps(labels, HORIZONTAL), [(2, 4)])

    def test_horizontal_que_acaba_no_meio_nao_conta(self):
        # Sem "perto" e "longe" na horizontal, as pontas são ignoradas.
        labels = grid("""
            ........
            DDDDD...
            DDDDD...
            ........
        """)
        self.assertEqual(find_gaps(labels, HORIZONTAL), [])

    def test_diagonal_continua(self):
        labels = grid("""
            .....D
            ....D.
            ...D..
            ..D...
            .D....
            D.....
        """)
        self.assertEqual(find_gaps(labels, DIAGONAL), [])

    def test_diagonal_com_interrupcao(self):
        labels = grid("""
            .....D
            ....D.
            ......
            ......
            .D....
            D.....
        """)
        # Centro dos blocos (2, 3) e (3, 2).
        self.assertEqual(find_gaps(labels, DIAGONAL), [(3, 3)])


class TestFormatoDaTrilha(TrackTestCase):
    """Ramificações e ruído fora da trilha."""

    def test_curva_em_L_nao_e_interrupcao(self):
        # A ramificação para a direita fica de fora das colunas da trilha.
        labels = grid("""
            ..AADDDD
            ..AADDDD
            ..DD....
            ..DD....
            ..DD....
            ..DD....
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [])

    def test_ruido_fora_da_trilha_nao_atrapalha(self):
        labels = grid("""
            ..DD....
            ..DD...D
            ......D.
            ........
            ..DD....
            ..DD....
        """)
        self.assertEqual(find_gaps(labels, VERTICAL), [(3, 3)])

    def test_sem_piso_tatil(self):
        self.assertEqual(find_gaps(np.zeros((5, 6), np.uint8), VERTICAL), [])

    def test_grade_vazia(self):
        self.assertEqual(find_gaps(np.zeros((0, 6), np.uint8), VERTICAL), [])


class TestEntrada(TrackTestCase):
    """Entradas inválidas e parâmetros."""

    def test_saida_e_lista_de_tuplas_de_int(self):
        labels = grid("""
            .DD.
            ....
            ....
            .DD.
        """)
        gaps = find_gaps(labels, VERTICAL)
        self.assertIsInstance(gaps, list)
        for row, col in gaps:
            self.assertIsInstance(row, int)
            self.assertIsInstance(col, int)

    def test_nao_altera_a_entrada(self):
        labels = grid("""
            .DD.
            ....
            ....
            .DD.
        """)
        copia = labels.copy()
        find_gaps(labels, VERTICAL)
        np.testing.assert_array_equal(labels, copia)

    def test_formato_errado(self):
        with self.assertRaises(ValueError):
            find_gaps(np.zeros((2, 3, 4), np.uint8), VERTICAL)

    def test_orientacao_invalida(self):
        with self.assertRaises(ValueError):
            find_gaps(grid(".D."), np.nan)

    def test_parametro_nao_definido(self):
        with mock.patch.object(config, "GAP_MIN_ROWS", None):
            with self.assertRaises(ValueError):
                find_gaps(grid(".D."), VERTICAL)

    def test_k_maior_ignora_falha_menor(self):
        labels = grid("""
            ..DD..
            ..DD..
            ......
            ......
            ..DD..
            ..DD..
        """)
        with mock.patch.object(config, "GAP_MIN_ROWS", 3):
            self.assertEqual(find_gaps(labels, VERTICAL), [])


class TestAuxiliares(TrackTestCase):
    """largest_region e trail_orientation."""

    def test_maior_regiao(self):
        labels = grid("""
            D...DD
            ....DD
            ....DD
        """)
        esperado = np.zeros(labels.shape, dtype=bool)
        esperado[:, 4:] = True
        np.testing.assert_array_equal(largest_region(labels), esperado)

    def test_maior_regiao_inclui_alerta(self):
        labels = grid("""
            AAD
            ...
        """)
        np.testing.assert_array_equal(largest_region(labels)[0], [True] * 3)

    def test_orientacao_mais_frequente_da_trilha(self):
        labels = grid("""
            .DD.
            .DD.
            .AA.
        """)
        orientation = np.array([
            [45.0, 0.0, 0.0, 90.0],
            [45.0, 0.0, 45.0, 90.0],
            [45.0, 90.0, 90.0, 90.0],  # alerta e calçada não contam
        ])
        self.assertEqual(trail_orientation(labels, orientation), 0.0)

    def test_orientacao_sem_bloco_direcional(self):
        labels = grid("""
            .AA.
        """)
        self.assertIsNone(trail_orientation(labels, np.zeros(labels.shape)))

    def test_orientacao_formatos_diferentes(self):
        with self.assertRaises(ValueError):
            trail_orientation(grid(".D."), np.zeros((2, 3)))


class TestConfirmGaps(unittest.TestCase):
    """O aviso só sai depois de vários quadros seguidos com interrupção."""

    def setUp(self):
        for name, value in (("GAP_CONFIRM_FRAMES", 5), ("GAP_HOLD_FRAMES", 3)):
            patch = mock.patch.object(config, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def active(self, frames):
        """Aviso quadro a quadro. Em frames, X = com interrupção, . = sem."""
        history = [[(1, 7)] if ch == "X" else [] for ch in frames]
        return "".join(
            "S" if confirm_gaps(history[: i + 1]) else "-" for i in range(len(history))
        )

    def test_sem_historico(self):
        self.assertFalse(confirm_gaps([]))

    def test_menos_quadros_que_o_minimo(self):
        self.assertEqual(self.active("XXXX"), "----")

    def test_confirma_no_quinto_quadro_seguido(self):
        self.assertEqual(self.active("XXXXX"), "----S")

    def test_falha_no_meio_recomeca_a_contagem(self):
        self.assertEqual(self.active("XXXX.XXXX"), "---------")

    def test_aviso_continua_e_depois_some(self):
        self.assertEqual(self.active("XXXXX....."), "----SSSS--")

    def test_aviso_dura_enquanto_a_interrupcao_aparece(self):
        self.assertEqual(self.active("X" * 12), "----" + "S" * 8)


if __name__ == "__main__":
    unittest.main()
