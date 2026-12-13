"""Testes de src/evaluate.py.

Executar a partir da raiz do repositório:
    python -m unittest tests.test_evaluate -v
"""

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")  # salva figuras sem abrir janela

import cv2
import numpy as np

from src import config
from src import evaluate
from src.evaluate import (
    confusion_matrix,
    evaluate_gaps,
    measure_fps,
    plot_energy_anisotropy,
    save_pipeline_figures,
)

C, D, A = config.COMUM, config.DIRECIONAL, config.ALERTA


class BaseTest(unittest.TestCase):
    """Salva as figuras numa pasta temporária e esconde os prints."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = io.StringIO()  # guarda o que as funções imprimem
        for patcher in (mock.patch.object(evaluate, "IMAGES_DIR", self.dir),
                        mock.patch("sys.stdout", self.out)):
            patcher.start()
            self.addCleanup(patcher.stop)


class TestConfusionMatrix(BaseTest):
    def test_conta_cada_par(self):
        real = np.array([C, C, D, D, A, A])
        pred = np.array([C, D, D, D, A, D])
        expected = np.array([
            [1, 1, 0],  # comum: 1 certo, 1 virou direcional
            [0, 2, 0],  # direcional: 2 certos
            [0, 1, 1],  # alerta: 1 certo, 1 virou direcional
        ])
        np.testing.assert_array_equal(confusion_matrix(real, pred), expected)

    def test_tudo_certo_so_tem_diagonal(self):
        labels = np.array([C, D, A, A, C])
        np.testing.assert_array_equal(confusion_matrix(labels, labels), np.diag([2, 1, 2]))

    def test_aceita_grades_2d(self):
        real = np.array([[C, D], [A, C]])
        self.assertEqual(confusion_matrix(real, real).sum(), 4)

    def test_imprime_acuracia_e_salva_figura(self):
        confusion_matrix(np.array([C, C, D, A]), np.array([C, D, D, A]))
        self.assertIn("Acurácia", self.out.getvalue())
        self.assertTrue((self.dir / "matriz_confusao.png").exists())


class TestEvaluateGaps(BaseTest):
    def test_calcula_perdas_e_imprime_linha(self):
        result = evaluate_gaps(n_real=3, n_hits=2, n_false_alarms=1)
        self.assertEqual(result, {"acertos": 2, "perdas": 1, "alarmes_falsos": 1})
        self.assertIn("| 3 | 2 | 1 | 1 |", self.out.getvalue())


class TestMeasureFps(BaseTest):
    def test_usa_a_largura_pedida_e_depois_restaura(self):
        original = config.FRAME_WIDTH
        widths = []

        def fake_run(source, show):
            widths.append(config.FRAME_WIDTH)
            return 12.5

        with mock.patch.object(evaluate.realtime, "run", side_effect=fake_run):
            self.assertEqual(measure_fps("video.mp4", 320), 12.5)
        self.assertEqual(widths, [320])
        self.assertEqual(config.FRAME_WIDTH, original)


class TestFiguras(BaseTest):
    def test_grafico_energia_anisotropia(self):
        features = {"energy": np.array([1.0, 9.0, 9.0]), "anisotropy": np.array([1.5, 6.0, 1.2])}
        with mock.patch.object(config, "THRESHOLDS", {"energy": 5.0, "anisotropy": 3.0}):
            plot_energy_anisotropy(features, np.array([C, D, A]))
        self.assertTrue((self.dir / "energia_anisotropia.png").exists())

    def test_figuras_do_pipeline(self):
        # Foto sintética com listras verticais no meio (trilha direcional)
        photo = np.full((960, 540, 3), 128, np.uint8)
        for x in range(200, 340, 16):
            photo[:, x : x + 8] = 40
        path = self.dir / "foto.jpg"
        cv2.imwrite(str(path), photo)

        # power_spectrum falso (ainda não implementado pelo Fellype)
        with mock.patch.object(config, "THRESHOLDS", {"energy": 1.0, "anisotropy": 2.0}), \
                mock.patch.object(evaluate, "power_spectrum", side_effect=np.abs):
            save_pipeline_figures(str(path))

        for name in ("1_preprocessamento", "2_gabor", "3_espectro", "4_mascara", "5_resultado"):
            self.assertTrue((self.dir / f"pipeline_{name}.png").exists(), name)


if __name__ == "__main__":
    unittest.main()
