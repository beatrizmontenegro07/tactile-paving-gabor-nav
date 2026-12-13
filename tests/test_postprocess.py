"""Testes de clean_mask (src/postprocess.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_postprocess -v
"""

import unittest

import numpy as np

from src import config
from src.postprocess import clean_mask, majority_vote, remove_small_regions

C, D, A = config.COMUM, config.DIRECIONAL, config.ALERTA


def trail():
    """Grade 13 x 15 (a dos vídeos do grupo) com trilha vertical de 3 blocos."""
    labels = np.zeros((13, 15), np.uint8)
    labels[:, 6:9] = D
    return labels


class TestMorfologia(unittest.TestCase):
    def test_trilha_limpa_nao_muda(self):
        np.testing.assert_array_equal(clean_mask(trail(), []), trail())

    def test_bloco_isolado_some(self):
        labels = trail()
        labels[3, 1] = A
        labels[10, 13] = D
        np.testing.assert_array_equal(clean_mask(labels, []), trail())

    def test_furo_na_trilha_e_tapado(self):
        labels = trail()
        labels[6, 7] = C
        np.testing.assert_array_equal(clean_mask(labels, []), trail())

    def test_interrupcao_de_verdade_continua(self):
        # Falha de MORPH_KERNEL_SIZE linhas: find_gaps precisa enxergar.
        labels = trail()
        labels[5 : 5 + config.MORPH_KERNEL_SIZE] = C
        np.testing.assert_array_equal(clean_mask(labels, []), labels)

    def test_faixa_perto_da_borda_nao_se_estica(self):
        labels = np.zeros((13, 15), np.uint8)
        labels[1:5, :] = A  # sobra uma linha de calçada acima
        np.testing.assert_array_equal(clean_mask(labels, []), labels)

    def test_cruzamento_direcional_e_alerta(self):
        labels = trail()
        labels[5:8, :] = A
        np.testing.assert_array_equal(clean_mask(labels, []), labels)


class TestRegioes(unittest.TestCase):
    def test_limite_de_tamanho(self):
        labels = np.zeros((13, 15), np.uint8)
        labels[0, : config.MIN_REGION_BLOCKS] = D
        labels[5, : config.MIN_REGION_BLOCKS - 1] = D
        cleaned = remove_small_regions(labels)
        self.assertTrue((cleaned[0, : config.MIN_REGION_BLOCKS] == D).all())
        self.assertTrue((cleaned[5] == C).all())

    def test_alerta_pequeno_ligado_a_trilha_fica(self):
        labels = trail()
        labels[6, 9] = A
        self.assertEqual(remove_small_regions(labels)[6, 9], A)


class TestHistorico(unittest.TestCase):
    def test_quadro_ruim_perde_a_votacao(self):
        ruim = np.zeros((13, 15), np.uint8)
        np.testing.assert_array_equal(clean_mask(ruim, [trail()] * 4), trail())

    def test_mudanca_que_dura_vence(self):
        vazio = np.zeros((13, 15), np.uint8)
        history = [trail(), trail(), vazio, vazio]
        np.testing.assert_array_equal(clean_mask(vazio, history), vazio)

    def test_so_conta_os_ultimos_quadros(self):
        vazio = np.zeros((13, 15), np.uint8)
        history = [trail()] * 20 + [vazio] * (config.HISTORY_SIZE - 1)
        np.testing.assert_array_equal(clean_mask(vazio, history), vazio)

    def test_empate_fica_com_o_quadro_atual(self):
        voted = majority_vote([np.array([[A]]), np.array([[D]])])
        self.assertEqual(voted[0, 0], D)

    def test_historico_de_outro_tamanho_e_ignorado(self):
        history = [np.zeros((5, 5), np.uint8)] * 4
        np.testing.assert_array_equal(clean_mask(trail(), history), trail())


class TestSaida(unittest.TestCase):
    def test_formato_tipo_e_rotulos(self):
        labels = np.random.default_rng(0).integers(0, 3, (13, 15))
        cleaned = clean_mask(labels, [])
        self.assertEqual(cleaned.shape, labels.shape)
        self.assertEqual(cleaned.dtype, np.uint8)
        self.assertTrue(set(np.unique(cleaned)) <= {C, D, A})

    def test_nao_altera_as_entradas(self):
        labels = np.random.default_rng(0).integers(0, 3, (13, 15), dtype=np.uint8)
        history = [trail(), trail()]
        copia = labels.copy()
        clean_mask(labels, history)
        np.testing.assert_array_equal(labels, copia)
        self.assertEqual(len(history), 2)
        np.testing.assert_array_equal(history[0], trail())

    def test_grade_vazia(self):
        self.assertEqual(clean_mask(np.zeros((0, 15), np.uint8), []).shape, (0, 15))


if __name__ == "__main__":
    unittest.main()
