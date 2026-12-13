"""Testes dos filtros de Gabor (src/gabor.py).

Executar a partir da raiz do repositorio:
    python -m unittest tests.test_gabor -v
"""

import unittest
import sys
from unittest.mock import patch

import numpy as np

from src import config
sys.modules.setdefault("config", config)
from src.gabor import build_bank, gabor_kernel


class TestGaborKernel(unittest.TestCase):
    """Geracao de um kernel 2D pelo filtro de Gabor."""

    def test_formato_centralizado_e_dimensoes_impares(self):
        kernel = gabor_kernel(8.0, 0.0, 2.0, 0.5, 0.0)

        self.assertEqual(kernel.ndim, 2)
        self.assertEqual(kernel.shape, (13, 13))
        self.assertEqual(kernel.shape[0] % 2, 1)
        self.assertEqual(kernel.shape[1] % 2, 1)

    def test_valores_seguem_a_formula(self):
        lam, theta, sigma, gamma, psi = 6.0, np.pi / 4, 2.0, 0.75, np.pi / 5
        radius = int(np.ceil(3 * sigma))
        coords = np.arange(-radius, radius + 1)
        x, y = np.meshgrid(coords, coords)

        x_prime = x * np.cos(theta) + y * np.sin(theta)
        y_prime = -x * np.sin(theta) + y * np.cos(theta)
        expected = np.exp(
            -(x_prime**2 + gamma**2 * y_prime**2) / (2 * sigma**2)
        ) * np.cos(2 * np.pi * x_prime / lam + psi)

        kernel = gabor_kernel(lam, theta, sigma, gamma, psi)
        np.testing.assert_allclose(kernel, expected)

    def test_centro_e_exatamente_um_quando_psi_zero(self):
        kernel = gabor_kernel(8.0, np.pi / 3, 3.0, 0.5, 0.0)
        center = (kernel.shape[0] // 2, kernel.shape[1] // 2)
        np.testing.assert_allclose(kernel[center], 1.0)

    def test_psi_pi_sobre_2_inverte_a_fase_na_origem(self):
        kernel = gabor_kernel(8.0, 0.0, 3.0, 0.5, np.pi / 2)
        center = (kernel.shape[0] // 2, kernel.shape[1] // 2)
        np.testing.assert_allclose(kernel[center], 0.0, atol=1e-12)

    def test_kernel_e_finito_sem_valores_nan(self):
        kernel = gabor_kernel(8.0, np.deg2rad(45), 9.0, 0.5, 0.0)
        self.assertTrue(np.all(np.isfinite(kernel)))
        self.assertFalse(np.isnan(kernel).any())

    def test_kernel_e_numerico_e_float(self):
        kernel = gabor_kernel(8.0, 0.0, 2.0, 0.5, 0.0)
        self.assertTrue(np.issubdtype(kernel.dtype, np.floating))
        self.assertTrue(np.isrealobj(kernel))


class TestBuildBank(unittest.TestCase):
    """Construcao do banco organizado por orientacao e escala."""

    def test_formato_4_orientacoes_por_2_escalas(self):
        bank = build_bank()

        self.assertEqual(len(bank), len(config.ORIENTATIONS_DEG))
        for row in bank:
            self.assertEqual(len(row), len(config.LAMBDAS))

    def test_kernel_de_cada_posicao_seguro_parametros_configurados(self):
        bank = build_bank()

        for i, angle_deg in enumerate(config.ORIENTATIONS_DEG):
            theta = np.deg2rad(angle_deg)
            for j, lambd in enumerate(config.LAMBDAS):
                expected = gabor_kernel(
                    lam=lambd,
                    theta=theta,
                    sigma=config.SIGMA,
                    gamma=config.GAMMA,
                    psi=config.PSI,
                )
                np.testing.assert_allclose(bank[i][j], expected)

    def test_banco_tem_kernels_bidimensionais_e_finitos(self):
        bank = build_bank()

        for kernels in bank:
            for kernel in kernels:
                self.assertEqual(kernel.ndim, 2)
                self.assertEqual(kernel.shape[0], kernel.shape[1])
                self.assertTrue(np.all(np.isfinite(kernel)))

    def test_orientacoes_produzem_kernels_diferentes(self):
        bank = build_bank()

        for i in range(1, len(bank)):
            diferente = not np.allclose(bank[0][0], bank[i][0])
            self.assertTrue(diferente)

    def test_escalas_produzem_kernels_diferentes(self):
        bank = build_bank()

        if len(config.LAMBDAS) >= 2:
            self.assertFalse(np.allclose(bank[0][0], bank[0][1]))

    def test_erro_quando_parametro_do_banco_e_none(self):
        parametros = ("LAMBDAS", "SIGMA", "GAMMA", "PSI")

        for parametro in parametros:
            with self.subTest(parametro=parametro):
                with patch.object(config, parametro, None):
                    with self.assertRaises(ValueError):
                        build_bank()

    def test_build_bank_nao_altera_a_configuracao(self):
        valores = (
            tuple(config.ORIENTATIONS_DEG),
            tuple(config.LAMBDAS),
            config.SIGMA,
            config.GAMMA,
            config.PSI,
        )
        build_bank()
        atuais = (
            tuple(config.ORIENTATIONS_DEG),
            tuple(config.LAMBDAS),
            config.SIGMA,
            config.GAMMA,
            config.PSI,
        )
        self.assertEqual(valores, atuais)


if __name__ == "__main__":
    unittest.main()
