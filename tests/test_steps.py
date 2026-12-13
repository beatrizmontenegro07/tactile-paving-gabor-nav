"""Testes de detect_step (src/steps.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_steps -v
"""

import unittest

import numpy as np

from src import config
from src.steps import confirm_step, detect_step


def step_image(row=600, slope=0.0, width=480):
    """Chão claro em cima e escuro embaixo, com a divisa em row (no centro)."""
    rows, cols = np.mgrid[0:853, 0:480]
    border = row + slope * (cols - 240)
    image = np.where(rows < border, 0.7, 0.3).astype(np.float32)
    image[:, width:] = 0.7
    return image


class TestDetectStep(unittest.TestCase):
    def test_chao_liso(self):
        self.assertIsNone(detect_step(np.full((853, 480), 0.5, np.float32)))

    def test_chao_com_ruido(self):
        noise = np.random.default_rng(0).normal(0.5, 0.1, (853, 480))
        self.assertIsNone(detect_step(noise.astype(np.float32)))

    def test_degrau_horizontal(self):
        self.assertAlmostEqual(detect_step(step_image()), 600, delta=5)

    def test_degrau_escuro_para_claro(self):
        self.assertAlmostEqual(detect_step(1 - step_image()), 600, delta=5)

    def test_degrau_inclinado(self):
        for angle in (-25, 20, 30):
            image = step_image(slope=np.tan(np.deg2rad(angle)))
            self.assertAlmostEqual(detect_step(image), 600, delta=15, msg=angle)

    def test_borda_curta_nao_e_degrau(self):
        self.assertIsNone(detect_step(step_image(width=150)))

    def test_degrau_fora_da_regiao_de_interesse(self):
        self.assertIsNone(detect_step(step_image(row=200)))


class TestConfirmStep(unittest.TestCase):
    def test_exige_quadros_seguidos(self):
        n = config.STEP_MIN_FRAMES
        self.assertFalse(confirm_step([]))
        self.assertFalse(confirm_step([600] * (n - 1)))
        self.assertTrue(confirm_step([None] + [600] * n))
        self.assertFalse(confirm_step([600] * (n - 1) + [None]))


if __name__ == "__main__":
    unittest.main()
