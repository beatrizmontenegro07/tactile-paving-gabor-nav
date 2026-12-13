"""Testes de block_features (src/features.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_features -v
"""

import unittest

import numpy as np

from src import config
from src.classify import classify_blocks
from src.features import block_features

N = len(config.ORIENTATIONS_DEG)  # 4 orientações: 0, 45, 90 e 135 graus


def constant_energy(values, height=8, width=8):
    """Mapas de energia constantes: um valor por orientação."""
    values = np.asarray(values, dtype=float).reshape(N, 1, 1)
    return np.broadcast_to(values, (N, height, width)).copy()


class TestBlocos(unittest.TestCase):
    """Divisão em blocos e média de cada bloco."""

    def test_formato_da_grade(self):
        # 480 x 426 px (metade inferior de um quadro do liepe) com blocos de 32.
        energy = np.ones((N, 426, 480))
        features = block_features(energy, 32)
        for key in ("energy", "anisotropy", "orientation"):
            self.assertEqual(features[key].shape, (13, 15), key)

    def test_sobra_e_descartada(self):
        # 10 x 9 px com blocos de 4: cabem 2 x 2 blocos.
        energy = np.ones((N, 10, 9))
        energy[:, 8:, :] = 1000.0  # linhas que sobram embaixo
        energy[:, :, 8:] = 1000.0  # coluna que sobra à direita
        features = block_features(energy, 4)
        self.assertEqual(features["energy"].shape, (2, 2))
        # Blocos todos iguais: energia relativa 1 (a sobra de 1000 não entrou)
        np.testing.assert_allclose(features["energy"], 1.0)

    def test_media_de_cada_bloco(self):
        # Um único mapa diferente de zero, com valores conhecidos por bloco.
        energy = np.zeros((N, 4, 4))
        energy[0] = [
            [1, 3, 10, 10],
            [5, 7, 10, 10],
            [0, 0, 2, 2],
            [0, 4, 2, 2],
        ]
        features = block_features(energy, 2)
        # Médias dos blocos 2x2: 4, 10, 1, 2 (os outros mapas são zero),
        # divididas pela mediana delas, que é 3.
        np.testing.assert_allclose(features["energy"], np.array([[4, 10], [1, 2]]) / 3)

    def test_blocos_independentes(self):
        # Metade esquerda listrada em 0 graus, metade direita em 90 graus.
        energy = np.full((N, 4, 8), 0.1)
        energy[0, :, :4] = 5.0
        energy[2, :, 4:] = 5.0
        features = block_features(energy, 4)
        np.testing.assert_array_equal(features["orientation"], [[0.0, 90.0]])

    def test_imagem_menor_que_um_bloco(self):
        features = block_features(np.ones((N, 20, 20)), 32)
        self.assertEqual(features["energy"].shape, (0, 0))


class TestAtributos(unittest.TestCase):
    """Energia total, anisotropia e orientação dominante."""

    def test_energia_total_e_a_soma(self):
        # Metade dos blocos com soma 10 (1+2+3+4) e metade com soma 20:
        # a mediana é 15, então a energia relativa fica 10/15 e 20/15.
        energy = constant_energy([1.0, 2.0, 3.0, 4.0])
        energy[:, :, energy.shape[2] // 2 :] *= 2
        features = block_features(energy, 4)
        self.assertAlmostEqual(features["energy"].min(), 10 / 15)
        self.assertAlmostEqual(features["energy"].max(), 20 / 15)

    def test_energia_relativa_ao_quadro(self):
        # O bloco típico do quadro (a mediana) vale 1
        features = block_features(constant_energy([1.0, 2.0, 3.0, 4.0]), 4)
        np.testing.assert_allclose(features["energy"], 1.0)

    def test_contraste_do_quadro_nao_muda_a_energia(self):
        # A mesma textura com o dobro de contraste dá a mesma energia relativa
        rng = np.random.default_rng(0)
        energy = rng.uniform(0, 5, (N, 64, 64))
        normal = block_features(energy, 16)["energy"]
        strong = block_features(2 * energy, 16)["energy"]
        np.testing.assert_allclose(normal, strong)

    def test_anisotropia_e_max_sobre_min(self):
        features = block_features(constant_energy([1.0, 2.0, 8.0, 4.0]), 4)
        np.testing.assert_allclose(features["anisotropy"], 8.0)

    def test_textura_igual_em_todas_as_direcoes(self):
        # Caso do alerta: todas as orientações iguais, anisotropia 1.
        features = block_features(constant_energy([3.0, 3.0, 3.0, 3.0]), 4)
        np.testing.assert_allclose(features["anisotropy"], 1.0)

    def test_orientacao_dominante_em_graus(self):
        for i, angle in enumerate(config.ORIENTATIONS_DEG):
            values = np.full(N, 0.5)
            values[i] = 9.0
            features = block_features(constant_energy(values), 4)
            np.testing.assert_array_equal(features["orientation"], angle)

    def test_empate_fica_com_a_primeira_orientacao(self):
        features = block_features(constant_energy([2.0, 2.0, 2.0, 2.0]), 4)
        np.testing.assert_array_equal(
            features["orientation"], config.ORIENTATIONS_DEG[0]
        )


class TestDivisaoPorZero(unittest.TestCase):
    """E_min = 0 não pode gerar infinito nem NaN."""

    def test_emin_zero_da_valor_finito(self):
        features = block_features(constant_energy([0.0, 0.0, 5.0, 0.0]), 4)
        anisotropy = features["anisotropy"]
        self.assertTrue(np.all(np.isfinite(anisotropy)))
        np.testing.assert_allclose(anisotropy, 5.0 / config.ANISOTROPY_EPS)

    def test_bloco_todo_zero(self):
        features = block_features(np.zeros((N, 4, 4)), 4)
        np.testing.assert_array_equal(features["energy"], 0.0)
        np.testing.assert_array_equal(features["anisotropy"], 0.0)


class TestEntrada(unittest.TestCase):
    """Entradas inválidas e efeitos colaterais."""

    def test_nao_altera_a_entrada(self):
        rng = np.random.default_rng(0)
        energy = rng.uniform(0, 1, (N, 64, 64))
        copia = energy.copy()
        block_features(energy, 32)
        np.testing.assert_array_equal(energy, copia)

    def test_aceita_float32(self):
        # gabor_energy trabalha com imagens float32.
        energy = np.ones((N, 64, 64), dtype=np.float32)
        features = block_features(energy, 32)
        np.testing.assert_allclose(features["energy"], 1.0)  # blocos iguais

    def test_formato_errado(self):
        with self.assertRaises(ValueError):
            block_features(np.ones((64, 64)), 32)

    def test_numero_de_orientacoes_errado(self):
        with self.assertRaises(ValueError):
            block_features(np.ones((3, 64, 64)), 32)

    def test_tamanho_de_bloco_invalido(self):
        with self.assertRaises(ValueError):
            block_features(np.ones((N, 64, 64)), 0)


class TestIntegracao(unittest.TestCase):
    """block_features ligado a classify_blocks."""

    def test_tres_classes(self):
        # Três blocos lado a lado: liso, listrado (uma direção) e bolinhas.
        energy = np.zeros((N, 4, 12))
        energy[:, :, 0:4] = 0.05  # comum: pouca energia
        energy[:, :, 4:8] = 0.2
        energy[0, :, 4:8] = 4.0  # direcional: só 0 graus forte
        energy[:, :, 8:12] = 2.0  # alerta: todas fortes
        features = block_features(energy, 4)
        labels = classify_blocks(features, {"energy": 1.0, "anisotropy": 3.0})
        np.testing.assert_array_equal(
            labels, [[config.COMUM, config.DIRECIONAL, config.ALERTA]]
        )


if __name__ == "__main__":
    unittest.main()
