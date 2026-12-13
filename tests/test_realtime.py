"""Testes de run e draw_overlay (src/realtime.py).

Executar a partir da raiz do repositório:
    python -m unittest tests.test_realtime -v

O Gabor (Fellype) e os limiares (calibração) são substituídos por versões
falsas, para testar o laço de vídeo sem depender deles.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from src import config
from src import realtime
from src.realtime import draw_overlay, run

SIZE = config.BLOCK_SIZE
FAKE_THRESHOLDS = {"energy": 1.0, "anisotropy": 3.0}


def fake_gabor_energy(gray, bank):
    """Energia falsa: uma faixa vertical de "piso direcional" no meio."""
    h, w = gray.shape
    energy = np.full((len(config.ORIENTATIONS_DEG), h, w), 0.1, dtype=np.float32)
    energy[0, :, w // 2 - 2 * SIZE : w // 2 + 2 * SIZE] = 5.0  # só 0° forte
    return energy


def write_video(path, n_frames, width=576, height=1024):
    """Grava um vídeo curto de ruído, só para o laço ter o que ler."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height)
    )
    rng = np.random.default_rng(0)
    for _ in range(n_frames):
        writer.write(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))
    writer.release()


def count_frames(path):
    capture = cv2.VideoCapture(str(path))
    n = 0
    while capture.read()[0]:
        n += 1
    capture.release()
    return n


class TestDrawOverlay(unittest.TestCase):
    """Desenho da sobreposição."""

    def setUp(self):
        self.image = np.full((200, 160, 3), 128, dtype=np.uint8)  # cinza
        self.roi = (100, 200, 0, 160)  # metade de baixo

    def test_bloco_direcional_fica_esverdeado(self):
        labels = np.zeros((3, 5), np.uint8)
        labels[0, 1] = config.DIRECIONAL
        out = draw_overlay(self.image, labels, self.roi, [], None, 10.0)
        b, g, r = out[100 + SIZE // 2, SIZE + SIZE // 2].astype(int)
        self.assertGreater(g, b)
        self.assertGreater(g, r)

    def test_bloco_de_alerta_fica_amarelado(self):
        labels = np.zeros((3, 5), np.uint8)
        labels[1, 2] = config.ALERTA
        out = draw_overlay(self.image, labels, self.roi, [], None, 10.0)
        b, g, r = out[100 + SIZE + SIZE // 2, 2 * SIZE + SIZE // 2].astype(int)
        self.assertGreater(g, b)
        self.assertGreater(r, b)

    def test_calcada_comum_nao_e_pintada(self):
        labels = np.zeros((3, 5), np.uint8)
        out = draw_overlay(self.image, labels, self.roi, [], None, 10.0)
        # Fora do texto do FPS e da linha da região, nada muda
        np.testing.assert_array_equal(out[120:, :], self.image[120:, :])

    def test_interrupcao_desenha_vermelho(self):
        labels = np.zeros((3, 5), np.uint8)
        out = draw_overlay(self.image, labels, self.roi, [(1, 2)], None, 10.0)
        # Borda do quadrado vermelho, no canto do bloco (1, 2)
        y, x = 100 + SIZE, 2 * SIZE
        self.assertEqual(tuple(out[y + SIZE // 2, x]), config.COLOR_INTERRUPCAO)

    def test_degrau_desenha_linha_azul(self):
        labels = np.zeros((3, 5), np.uint8)
        out = draw_overlay(self.image, labels, self.roi, [], 150, 10.0)
        self.assertEqual(tuple(out[150, 80]), config.COLOR_DEGRAU)

    def test_nao_altera_a_entrada(self):
        copia = self.image.copy()
        labels = np.ones((3, 5), np.uint8)
        draw_overlay(self.image, labels, self.roi, [(0, 0)], 150, 10.0)
        np.testing.assert_array_equal(self.image, copia)


class TestRun(unittest.TestCase):
    """O laço de vídeo, com Gabor e limiares falsos."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        patches = [
            mock.patch.object(realtime, "build_bank", return_value=None),
            mock.patch.object(realtime, "gabor_energy", fake_gabor_energy),
            mock.patch.object(config, "THRESHOLDS", FAKE_THRESHOLDS),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_salva_um_quadro_de_saida_por_quadro_lido(self):
        video = self.tmp / "teste.mp4"
        write_video(video, n_frames=6)
        fps = run(str(video), show=False, output_dir=self.tmp / "saida")

        saida = self.tmp / "saida" / "teste_resultado.mp4"
        self.assertTrue(saida.exists())
        self.assertEqual(count_frames(saida), 6)
        self.assertGreater(fps, 0)

    def test_saida_tem_a_largura_de_trabalho(self):
        video = self.tmp / "teste.mp4"
        write_video(video, n_frames=2)
        run(str(video), show=False, output_dir=self.tmp)

        capture = cv2.VideoCapture(str(self.tmp / "teste_resultado.mp4"))
        ok, frame = capture.read()
        capture.release()
        self.assertTrue(ok)
        self.assertEqual(frame.shape[1], config.FRAME_WIDTH)

    def test_trilha_aparece_verde_na_saida(self):
        video = self.tmp / "teste.mp4"
        write_video(video, n_frames=3)
        run(str(video), show=False, output_dir=self.tmp)

        capture = cv2.VideoCapture(str(self.tmp / "teste_resultado.mp4"))
        ok, frame = capture.read()
        capture.release()
        # Centro da imagem, um pouco abaixo do meio: dentro da faixa falsa
        h, w = frame.shape[:2]
        b, g, r = frame[int(h * 0.75), w // 2].astype(int)
        self.assertGreater(g, b + 30)
        self.assertGreater(g, r + 30)

    def test_video_inexistente(self):
        with self.assertRaises(IOError):
            run(str(self.tmp / "nao_existe.mp4"), show=False, output_dir=self.tmp)


if __name__ == "__main__":
    unittest.main()
