"""
Конститутивные соотношения нелинейной упругопластической среды класса Борна—Инфельда.
Первичным объектом является лагранжиан L(F, G) с параметром двулучепреломления eta
и регуляризатором delta.

В Stage 0 используется режим linear_limit=True (слабое поле E << E_inf),
при котором система строго сводится к линейному вакууму Максвелла, но интерфейс
готов к общему нелинейному случаю Stage 2.
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, E_INF, EPS0, MU0


def compute_invariants(
    Ex: np.ndarray,
    Ey: np.ndarray,
    Ez: np.ndarray,
    Bx: np.ndarray,
    By: np.ndarray,
    Bz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Вычисление двух лоренц-инвариантов электромагнитного поля:
    F = E^2 - c^2 B^2
    G = c * (E · B)
    """
    E2 = Ex * Ex + Ey * Ey + Ez * Ez
    B2 = Bx * Bx + By * By + Bz * Bz
    EdotB = Ex * Bx + Ey * By + Ez * Bz

    F = E2 - (C_LIGHT * C_LIGHT) * B2
    G = C_LIGHT * EdotB
    return F, G


class BornInfeldConstitutive:
    """
    Обобщённая конституция Борна—Инфельда:
    L(F, G) = eps0 * E_inf^2 * (1 - S),
    S = sqrt(max(1 - F / E_inf^2 - eta * G^2 / E_inf^4, delta)).
    """

    def __init__(
        self,
        eta: float = 1.0,
        delta: float = 1e-6,
        e_inf: float = E_INF,
        linear_limit: bool = True,
    ) -> None:
        if delta <= 0.0 or delta >= 1.0:
            raise ValueError("Параметр регуляризации delta должен быть в интервале (0, 1).")
        if e_inf <= 0.0:
            raise ValueError("Предел текучести E_INF должен быть положительным.")

        self.eta = float(eta)
        self.delta = float(delta)
        self.e_inf = float(e_inf)
        self.linear_limit = bool(linear_limit)

    def compute_S(self, F: np.ndarray, G: np.ndarray) -> np.ndarray:
        """Вычисление безразмерного радикала S с защитной регуляризацией delta."""
        if self.linear_limit:
            return np.ones_like(F, dtype=np.float64)

        e2 = self.e_inf * self.e_inf
        e4 = e2 * e2
        arg = 1.0 - F / e2 - self.eta * (G * G) / e4
        return np.sqrt(np.maximum(arg, self.delta))

    def lagrangian(self, F: np.ndarray, G: np.ndarray) -> np.ndarray:
        """Плотность лагранжиана L(F, G) в Дж/м^3."""
        if self.linear_limit:
            return 0.5 * EPS0 * F

        S = self.compute_S(F, G)
        return EPS0 * (self.e_inf * self.e_inf) * (1.0 - S)

    def update_D_from_EB(self, grid) -> None:
        """
        Вычисление D = dL/dE и запись в grid.Dx, grid.Dy, grid.Dz.
        В Stage 0 (linear_limit=True) точно равно eps0 * E.
        """
        if self.linear_limit:
            np.multiply(grid.Ex, EPS0, out=grid.Dx)
            np.multiply(grid.Ey, EPS0, out=grid.Dy)
            np.multiply(grid.Ez, EPS0, out=grid.Dz)
            return

        raise NotImplementedError("Нелинейный шаг update_D_from_EB запланирован на Stage 2.")

    def update_H_from_EB(self, grid) -> None:
        """
        Вычисление H = -dL/dB и запись в grid.Hx, grid.Hy, grid.Hz.
        В Stage 0 (linear_limit=True) точно равно B / mu0.
        """
        if self.linear_limit:
            inv_mu0 = 1.0 / MU0
            np.multiply(grid.Bx, inv_mu0, out=grid.Hx)
            np.multiply(grid.By, inv_mu0, out=grid.Hy)
            np.multiply(grid.Bz, inv_mu0, out=grid.Hz)
            return

        raise NotImplementedError("Нелинейный шаг update_H_from_EB запланирован на Stage 2.")

    def invert_D_to_E(self, grid) -> None:
        """
        Обращение конститутивного соотношения D -> E после шага Ампера—Максвелла.
        В Stage 0 (linear_limit=True) точно равно E = D / eps0.
        """
        if self.linear_limit:
            inv_eps0 = 1.0 / EPS0
            np.multiply(grid.Dx, inv_eps0, out=grid.Ex)
            np.multiply(grid.Dy, inv_eps0, out=grid.Ey)
            np.multiply(grid.Dz, inv_eps0, out=grid.Ez)
            return

        raise NotImplementedError("Нелинейное обращение D -> E запланировано на Stage 2.")

    def energy_density_at_centers(self, grid) -> np.ndarray:
        """
        Каноническая плотность энергии u = E·D - L в центрах ячеек (Дж/м^3).
        В слабом поле переходит в 0.5 * (eps0 * E^2 + B^2 / mu0).
        """
        (Ex_c, Ey_c, Ez_c), (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()
        F, G = compute_invariants(Ex_c, Ey_c, Ez_c, Bx_c, By_c, Bz_c)

        if self.linear_limit:
            E2 = Ex_c * Ex_c + Ey_c * Ey_c + Ez_c * Ez_c
            B2 = Bx_c * Bx_c + By_c * By_c + Bz_c * Bz_c
            return 0.5 * (EPS0 * E2 + B2 / MU0)

        S = self.compute_S(F, G)
        e2 = self.e_inf * self.e_inf
        coef_E = EPS0 / S
        coef_B = (EPS0 * self.eta * G * C_LIGHT) / (S * e2)

        Dx_c = coef_E * Ex_c + coef_B * Bx_c
        Dy_c = coef_E * Ey_c + coef_B * By_c
        Dz_c = coef_E * Ez_c + coef_B * Bz_c

        EdotD = Ex_c * Dx_c + Ey_c * Dy_c + Ez_c * Dz_c
        L_val = self.lagrangian(F, G)
        return EdotD - L_val
