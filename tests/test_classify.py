"""Testes de classify_blocks (src/classify.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_classify -v
"""

import unittest

import numpy as np

from src import config
from src.classify import classify_blocks

# Limiares fictícios, usados só nos testes (os reais vêm da calibração).
THR = {"energy": 1.0, "anisotropy": 3.0}


def make_features(energy, anisotropy):
    """Monta o dicionário de atributos no formato de block_features."""
    energy = np.asarray(energy, dtype=float)
    anisotropy = np.asarray(anisotropy, dtype=float)
    return {
        "energy": energy,
        "anisotropy": anisotropy,
        "orientation": np.zeros_like(energy),
    }


class TestRegras(unittest.TestCase):
    """As três regras da seção 2.4 do plano."""

    def test_energia_baixa_e_comum(self):
        # Sem textura forte, a anisotropia não importa.
        features = make_features([[0.1, 0.5, 0.9]], [[9.0, 1.0, 3.0]])
        labels = classify_blocks(features, THR)
        np.testing.assert_array_equal(labels, [[config.COMUM] * 3])

    def test_energia_alta_e_anisotropia_alta_e_direcional(self):
        features = make_features([[2.0, 5.0]], [[4.0, 10.0]])
        labels = classify_blocks(features, THR)
        np.testing.assert_array_equal(labels, [[config.DIRECIONAL] * 2])

    def test_energia_alta_e_anisotropia_baixa_e_alerta(self):
        features = make_features([[2.0, 5.0]], [[1.0, 2.9]])
        labels = classify_blocks(features, THR)
        np.testing.assert_array_equal(labels, [[config.ALERTA] * 2])

    def test_grade_mista(self):
        # Mesmo exemplo da explicação didática.
        features = make_features(
            [[0.1, 2.0, 2.0], [1.0, 1.0, 0.3]],
            [[9.0, 5.0, 1.2], [3.0, 2.9, 9.0]],
        )
        labels = classify_blocks(features, THR)
        np.testing.assert_array_equal(labels, [[0, 1, 2], [1, 2, 0]])


class TestLimiares(unittest.TestCase):
    """Valores exatamente iguais ao limiar contam como "alto"."""

    def test_energia_igual_ao_limiar_tem_textura(self):
        features = make_features([[1.0]], [[1.0]])
        self.assertEqual(classify_blocks(features, THR)[0, 0], config.ALERTA)

    def test_anisotropia_igual_ao_limiar_e_direcional(self):
        features = make_features([[2.0]], [[3.0]])
        self.assertEqual(classify_blocks(features, THR)[0, 0], config.DIRECIONAL)

    def test_trocar_limiar_muda_o_resultado(self):
        features = make_features([[2.0]], [[4.0]])
        self.assertEqual(classify_blocks(features, THR)[0, 0], config.DIRECIONAL)
        mais_exigente = {"energy": 1.0, "anisotropy": 5.0}
        self.assertEqual(
            classify_blocks(features, mais_exigente)[0, 0], config.ALERTA
        )


class TestSaida(unittest.TestCase):
    """Formato da grade de rótulos."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.features = make_features(
            rng.uniform(0, 3, (13, 15)), rng.uniform(1, 6, (13, 15))
        )

    def test_mesmo_formato_da_entrada(self):
        self.assertEqual(classify_blocks(self.features, THR).shape, (13, 15))

    def test_tipo_uint8_para_o_opencv(self):
        self.assertEqual(classify_blocks(self.features, THR).dtype, np.uint8)

    def test_so_tem_rotulos_validos(self):
        valores = set(np.unique(classify_blocks(self.features, THR)))
        self.assertTrue(
            valores <= {config.COMUM, config.DIRECIONAL, config.ALERTA}
        )

    def test_nao_altera_a_entrada(self):
        energia = self.features["energy"].copy()
        anisotropia = self.features["anisotropy"].copy()
        classify_blocks(self.features, THR)
        np.testing.assert_array_equal(self.features["energy"], energia)
        np.testing.assert_array_equal(self.features["anisotropy"], anisotropia)

    def test_aceita_listas(self):
        features = {"energy": [[2.0]], "anisotropy": [[4.0]]}
        self.assertEqual(classify_blocks(features, THR)[0, 0], config.DIRECIONAL)

    def test_grade_vazia(self):
        features = make_features(np.zeros((0, 15)), np.zeros((0, 15)))
        self.assertEqual(classify_blocks(features, THR).shape, (0, 15))


class TestCasosEspeciais(unittest.TestCase):
    """Entradas inválidas ou incompletas."""

    def test_nan_vira_comum(self):
        # Na dúvida, não marcar piso tátil.
        features = make_features([[np.nan, 2.0]], [[4.0, np.nan]])
        labels = classify_blocks(features, THR)
        self.assertEqual(labels[0, 0], config.COMUM)
        self.assertEqual(labels[0, 1], config.ALERTA)

    def test_anisotropia_infinita_e_direcional(self):
        # Pode acontecer se E_min for 0 em block_features.
        features = make_features([[2.0]], [[np.inf]])
        self.assertEqual(classify_blocks(features, THR)[0, 0], config.DIRECIONAL)

    def test_limiar_de_energia_nao_definido(self):
        features = make_features([[2.0]], [[4.0]])
        with self.assertRaises(ValueError):
            classify_blocks(features, {"energy": None, "anisotropy": 3.0})

    def test_limiar_de_anisotropia_nao_definido(self):
        features = make_features([[2.0]], [[4.0]])
        with self.assertRaises(ValueError):
            classify_blocks(features, {"energy": 1.0, "anisotropy": None})

    def test_limiar_ausente(self):
        features = make_features([[2.0]], [[4.0]])
        with self.assertRaises(ValueError):
            classify_blocks(features, {"energy": 1.0})

    def test_config_ainda_sem_calibracao(self):
        # Hoje config.THRESHOLDS está com None; quando os limiares forem
        # calibrados, este teste deve ser removido.
        if None not in config.THRESHOLDS.values():
            self.skipTest("limiares já calibrados")
        features = make_features([[2.0]], [[4.0]])
        with self.assertRaises(ValueError):
            classify_blocks(features, config.THRESHOLDS)

    def test_formatos_diferentes(self):
        features = make_features(np.ones((2, 3)), np.ones((3, 2)))
        with self.assertRaises(ValueError):
            classify_blocks(features, THR)


if __name__ == "__main__":
    unittest.main()
