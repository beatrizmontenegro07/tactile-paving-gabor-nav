"""Testes dos filtros de Gabor (src/gabor.py).

Executar a partir da raiz do repositorio:
    python -m unittest tests.test_gabor -v
"""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src import config
from src.gabor import build_bank, gabor_energy, gabor_kernel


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
        expected -= expected.mean()  # o kernel é ajustado para ter média zero

        kernel = gabor_kernel(lam, theta, sigma, gamma, psi)
        np.testing.assert_allclose(kernel, expected)

    def test_centro_e_o_pico_quando_psi_zero(self):
        # Com ψ = 0, gaussiana e cosseno são máximos no centro. Depois do ajuste
        # de média zero o centro deixa de valer exatamente 1, mas continua
        # sendo o maior valor do kernel
        kernel = gabor_kernel(8.0, np.pi / 3, 3.0, 0.5, 0.0)
        center = (kernel.shape[0] // 2, kernel.shape[1] // 2)
        self.assertEqual(kernel[center], kernel.max())

    def test_kernel_tem_media_zero(self):
        # Média zero: uma imagem lisa (sem textura) não gera resposta
        for lam, sigma in [(8.0, 9.0), (14.0, 9.0), (24.0, 10.0)]:
            kernel = gabor_kernel(lam, 0.0, sigma, 0.5, 0.0)
            self.assertAlmostEqual(kernel.mean(), 0.0, places=12)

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


class TestGaborEnergy(unittest.TestCase):
    """Energia dos mapas produzidos pelas respostas dos filtros de Gabor."""

    def test_formato_tipo_finitos_e_quantidade_de_orientacoes(self):
        gray = np.random.default_rng(0).uniform(0, 1, (32, 24)).astype(np.float32)
        bank = build_bank()

        energy = gabor_energy(gray, bank)

        self.assertEqual(energy.shape, (len(config.ORIENTATIONS_DEG), 32, 24))
        self.assertEqual(energy.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(energy)))
        self.assertTrue(np.all(energy >= 0))

    def test_imagem_preta_produz_energia_zero(self):
        gray = np.zeros((16, 16), dtype=np.float32)
        bank = build_bank()

        energy = gabor_energy(gray, bank)

        np.testing.assert_allclose(energy, 0.0, atol=1e-7)

    def test_maximo_combina_as_escalas_de_cada_orientacao(self):
        gray = np.ones((12, 12), dtype=np.float32)
        bank = [
            [np.full((3, 3), 1.0, dtype=np.float32),
             np.full((3, 3), 2.0, dtype=np.float32)]
        ]

        energy = gabor_energy(gray, bank)

        expected_scales = []
        for kernel in bank[0]:
            response = cv2.filter2D(gray, cv2.CV_32F, kernel)
            expected_scales.append(
                cv2.GaussianBlur(
                    np.abs(response),
                    (0, 0),
                    config.ENERGY_BLUR_SIGMA,
                )
            )
        expected = np.maximum.reduce(expected_scales)[np.newaxis, ...]
        np.testing.assert_allclose(energy, expected)

    def test_energia_e_modulo_da_resposta(self):
        gray = np.ones((9, 9), dtype=np.float32)
        bank = [[np.full((3, 3), -1.0, dtype=np.float32)]]

        energy = gabor_energy(gray, bank)

        response = cv2.filter2D(gray, cv2.CV_32F, bank[0][0])
        expected = cv2.GaussianBlur(
            np.abs(response),
            (0, 0),
            config.ENERGY_BLUR_SIGMA,
        )
        np.testing.assert_allclose(energy[0], expected)

    def test_erro_quando_sigma_de_suavizacao_e_none(self):
        gray = np.ones((8, 8), dtype=np.float32)

        with patch.object(config, "ENERGY_BLUR_SIGMA", None):
            with self.assertRaises(ValueError):
                gabor_energy(gray, build_bank())

    def test_reducao_diminui_o_mapa_e_mantem_a_energia(self):
        # Cada ponto do mapa reduzido vale cerca da média de 8x8 px do mapa cheio
        gray = np.random.default_rng(0).uniform(0, 1, (160, 160)).astype(np.float32)
        bank = build_bank()

        full = gabor_energy(gray, bank)
        reduced = gabor_energy(gray, bank, step=8)

        self.assertEqual(reduced.shape, (len(config.ORIENTATIONS_DEG), 20, 20))
        means = full.reshape(-1, 20, 8, 20, 8).mean(axis=(2, 4))
        np.testing.assert_allclose(reduced, means, rtol=0.05)

    def test_erro_quando_a_reducao_nao_divide_a_imagem(self):
        gray = np.ones((20, 24), dtype=np.float32)
        for step in (0, 8):
            with self.subTest(step=step):
                with self.assertRaises(ValueError):
                    gabor_energy(gray, build_bank(), step=step)

    def test_nao_altera_imagem_nem_banco(self):
        rng = np.random.default_rng(0)
        gray = rng.uniform(0, 1, (20, 20)).astype(np.float32)
        bank = build_bank()
        gray_copy = gray.copy()
        bank_copy = [[kernel.copy() for kernel in kernels] for kernels in bank]

        gabor_energy(gray, bank)

        np.testing.assert_array_equal(gray, gray_copy)
        for kernels, kernels_copy in zip(bank, bank_copy):
            for kernel, kernel_copy in zip(kernels, kernels_copy):
                np.testing.assert_array_equal(kernel, kernel_copy)


if __name__ == "__main__":
    unittest.main()
