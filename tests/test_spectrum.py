"""Testes do espectro de potencia 2D (src/spectrum.py).

Executar a partir da raiz do repositorio:
    python -m unittest tests.test_spectrum -v
"""

import unittest

import numpy as np

from src.spectrum import power_spectrum


class TestPowerSpectrum(unittest.TestCase):
    """Espectro de potencia calculado para blocos em tons de cinza."""

    def test_formato_tipo_valores_finitos_e_nao_negativos(self):
        block = np.random.default_rng(0).integers(0, 256, (32, 24), dtype=np.uint8)

        spectrum = power_spectrum(block)

        self.assertEqual(spectrum.shape, block.shape)
        self.assertTrue(np.issubdtype(spectrum.dtype, np.floating))
        self.assertTrue(np.isrealobj(spectrum))
        self.assertTrue(np.all(np.isfinite(spectrum)))
        self.assertTrue(np.all(spectrum >= 0))

    def test_bloco_constante_produz_espectro_zero(self):
        block = np.full((16, 20), 128, dtype=np.uint8)

        spectrum = power_spectrum(block)

        np.testing.assert_allclose(spectrum, 0.0, atol=1e-12)

    def test_listras_periodicas_produzem_picos_simetrico_perpendiculares(self):
        size = 64
        rows = np.arange(size)[:, np.newaxis]
        block = np.broadcast_to(
            np.cos(2 * np.pi * rows / 8), (size, size)
        ).copy()

        spectrum = power_spectrum(block)

        center = (size // 2, size // 2)
        peak = np.unravel_index(np.argmax(spectrum), spectrum.shape)
        symmetric_peak = (
            (2 * center[0] - peak[0]) % size,
            (2 * center[1] - peak[1]) % size,
        )

        self.assertEqual(peak[1], center[1])
        self.assertEqual(abs(peak[0] - center[0]), 8)
        np.testing.assert_allclose(
            spectrum[peak], spectrum[symmetric_peak], rtol=1e-12, atol=1e-12
        )

    def test_nao_altera_o_bloco_de_entrada(self):
        block = np.random.default_rng(1).integers(0, 256, (20, 18), dtype=np.uint8)
        original = block.copy()

        power_spectrum(block)

        np.testing.assert_array_equal(block, original)


if __name__ == "__main__":
    unittest.main()
