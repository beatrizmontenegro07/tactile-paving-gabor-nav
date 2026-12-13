"""Testes de preprocess (src/preprocessing.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_preprocessing -v
"""

import unittest

import cv2
import numpy as np

from src import config
from src.preprocessing import preprocess, resize_to_width


def random_frame(height=1024, width=576):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


class TestPreprocess(unittest.TestCase):
    def test_tipo_e_faixa(self):
        gray, _ = preprocess(random_frame())
        self.assertEqual(gray.dtype, np.float32)
        self.assertEqual(gray.ndim, 2)
        self.assertGreaterEqual(gray.min(), 0.0)
        self.assertLessEqual(gray.max(), 1.0)

    def test_largura_fixa_e_proporcao(self):
        # Tamanhos dos vídeos: liepe, piso-desgastado e piso (que é ampliado).
        for height, width in ((1024, 576), (1280, 720), (640, 352)):
            gray, _ = preprocess(random_frame(height, width))
            self.assertEqual(gray.shape[1], config.FRAME_WIDTH)
            self.assertEqual(
                gray.shape[0], round(height * config.FRAME_WIDTH / width)
            )

    def test_roi_e_a_metade_inferior(self):
        gray, (r0, r1, c0, c1) = preprocess(random_frame())
        self.assertEqual((r0, r1, c0, c1), (426, 853, 0, 480))
        self.assertEqual(gray[r0:r1, c0:c1].shape, (427, 480))

    def test_nao_altera_o_quadro(self):
        frame = random_frame()
        copia = frame.copy()
        preprocess(frame)
        np.testing.assert_array_equal(frame, copia)

    def test_clahe_recupera_contraste_na_sombra(self):
        # A mesma textura no claro e na sombra (4 vezes mais escura).
        texture = np.tile(np.repeat([100, 140], 12), (960, 20)).astype(np.float32)
        texture[480:] /= 4
        frame = cv2.cvtColor(texture.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        gray, _ = preprocess(frame)
        antes = texture[600:900].std() / texture[60:360].std()
        depois = gray[600:900].std() / gray[60:360].std()
        self.assertGreater(depois, antes)

    def test_entrada_invalida(self):
        for frame in (None, np.zeros((10, 10), np.uint8)):
            with self.assertRaises(ValueError):
                preprocess(frame)


class TestResize(unittest.TestCase):
    def test_mascara_nao_ganha_rotulos_novos(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[:, 50:] = 2
        resized = resize_to_width(mask, 37, cv2.INTER_NEAREST)
        self.assertEqual(set(np.unique(resized)), {0, 2})


if __name__ == "__main__":
    unittest.main()
