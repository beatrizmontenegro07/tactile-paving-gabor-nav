"""Testes dos rótulos (src/dataset.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_dataset -v
"""

import unittest

import numpy as np

from src import config
from src.dataset import CLASS_IDS, block_labels, build_mask, load_annotations


class TestAnotacoes(unittest.TestCase):
    def test_campos_validos(self):
        for name, a in load_annotations().items():
            self.assertIn(a["conjunto"], ("calibracao", "teste", "youtube"), name)
            self.assertIn(a["base"], ("azul", "nenhuma"), name)
            for polygon in a["poligonos"]:
                self.assertIn(polygon["classe"], CLASS_IDS, name)
                self.assertGreaterEqual(len(polygon["pontos"]), 3, name)

    def test_calibracao_e_teste_vem_de_videos_diferentes(self):
        videos = {"calibracao": set(), "teste": set(), "youtube": set()}
        for a in load_annotations().values():
            videos[a["conjunto"]].add(a["video"])
        self.assertFalse(videos["calibracao"] & videos["teste"])


class TestMascara(unittest.TestCase):
    def test_cor_e_poligonos(self):
        image = np.full((200, 200, 3), 128, np.uint8)
        image[:, 80:140] = (200, 100, 20)  # faixa azul (BGR)
        whole_width = lambda r0, r1: [[0, r0], [199, r0], [199, r1], [0, r1]]
        mask = build_mask(
            image,
            {
                "base": "azul",
                "poligonos": [
                    {"classe": "alerta", "pontos": whole_width(0, 50)},
                    {"classe": "comum", "pontos": whole_width(150, 199)},
                ],
            },
        )
        self.assertEqual(mask[20, 110], config.ALERTA)
        self.assertEqual(mask[20, 10], config.COMUM)  # polígono só vale no azul
        self.assertEqual(mask[100, 110], config.DIRECIONAL)
        self.assertEqual(mask[180, 110], config.COMUM)  # tinta sem relevo


class TestBlocos(unittest.TestCase):
    def test_mesma_grade_do_sistema(self):
        mask = np.zeros((1024, 576), np.uint8)
        self.assertEqual(block_labels(mask, 32).shape, (13, 15))

    def test_classe_da_maioria(self):
        # Já na largura final; a região de interesse começa na linha 64.
        mask = np.zeros((128, config.FRAME_WIDTH), np.uint8)
        mask[64:96, 0:20] = 1  # 20 de 32 colunas: maioria
        mask[64:96, 32:44] = 2  # 12 de 32 colunas: minoria
        labels = block_labels(mask, 32)
        self.assertEqual(labels[0, 0], 1)
        self.assertEqual(labels[0, 1], 0)


if __name__ == "__main__":
    unittest.main()
