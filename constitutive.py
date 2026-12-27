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
        if eta < 0.0:
            raise ValueError("Параметр двулучепреломления eta должен быть >= 0.0 (условие причинности).")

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


    def _alpha_scalars_at_centers(
        self,
        Ex_c: np.ndarray,
        Ey_c: np.ndarray,
        Ez_c: np.ndarray,
        Bx_c: np.ndarray,
        By_c: np.ndarray,
        Bz_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Безразмерные скаляры alpha_1 = 1/S и alpha_2 = eta*G/(S*E_inf^2) в центрах ячеек."""
        F, G = compute_invariants(Ex_c, Ey_c, Ez_c, Bx_c, By_c, Bz_c)
        S = self.compute_S(F, G)
        inv_S = 1.0 / S
        alpha_1 = inv_S
        alpha_2 = (self.eta * G * inv_S) / (self.e_inf * self.e_inf)
        return alpha_1, alpha_2

    @staticmethod
    def _center_to_edges(arr_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Интерполяция скаляра из центров ячеек (i+1/2, j+1/2, k+1/2) на рёбра Yee."""
        # Ребро x: (i+1/2, j, k) — среднее по 4 ячейкам (j, j-1) x (k, k-1)
        on_ex = 0.25 * (
            arr_c
            + np.roll(arr_c, 1, axis=1)
            + np.roll(arr_c, 1, axis=2)
            + np.roll(np.roll(arr_c, 1, axis=1), 1, axis=2)
        )
        # Ребро y: (i, j+1/2, k) — среднее по 4 ячейкам (i, i-1) x (k, k-1)
        on_ey = 0.25 * (
            arr_c
            + np.roll(arr_c, 1, axis=0)
            + np.roll(arr_c, 1, axis=2)
            + np.roll(np.roll(arr_c, 1, axis=0), 1, axis=2)
        )
        # Ребро z: (i, j, k+1/2) — среднее по 4 ячейкам (i, i-1) x (j, j-1)
        on_ez = 0.25 * (
            arr_c
            + np.roll(arr_c, 1, axis=0)
            + np.roll(arr_c, 1, axis=1)
            + np.roll(np.roll(arr_c, 1, axis=0), 1, axis=1)
        )
        return on_ex, on_ey, on_ez

    @staticmethod
    def _center_to_faces(arr_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Интерполяция скаляра из центров ячеек (i+1/2, j+1/2, k+1/2) на грани Yee."""
        # Грань x: (i, j+1/2, k+1/2) — среднее по i и i-1
        on_bx = 0.5 * (arr_c + np.roll(arr_c, 1, axis=0))
        # Грань y: (i+1/2, j, k+1/2) — среднее по j и j-1
        on_by = 0.5 * (arr_c + np.roll(arr_c, 1, axis=1))
        # Грань z: (i+1/2, j+1/2, k) — среднее по k и k-1
        on_bz = 0.5 * (arr_c + np.roll(arr_c, 1, axis=2))
        return on_bx, on_by, on_bz

    @staticmethod
    def _B_faces_to_edges(
        Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Усреднение компонент B с граней на соответствующие рёбра (Bx->Ex, By->Ey, Bz->Ez)."""
        # Bx живёт на (i, j+1/2, k+1/2), ребро Ex на (i+1/2, j, k) -> 8 соседних граней (2 по i x 4 по j,k)
        Bx_j0k0 = 0.25 * (
            Bx + np.roll(Bx, 1, axis=1) + np.roll(Bx, 1, axis=2) + np.roll(np.roll(Bx, 1, axis=1), 1, axis=2)
        )
        Bx_on_ex = 0.5 * (Bx_j0k0 + np.roll(Bx_j0k0, -1, axis=0))

        By_i0k0 = 0.25 * (
            By + np.roll(By, 1, axis=0) + np.roll(By, 1, axis=2) + np.roll(np.roll(By, 1, axis=0), 1, axis=2)
        )
        By_on_ey = 0.5 * (By_i0k0 + np.roll(By_i0k0, -1, axis=1))

        Bz_i0j0 = 0.25 * (
            Bz + np.roll(Bz, 1, axis=0) + np.roll(Bz, 1, axis=1) + np.roll(np.roll(Bz, 1, axis=0), 1, axis=1)
        )
        Bz_on_ez = 0.5 * (Bz_i0j0 + np.roll(Bz_i0j0, -1, axis=2))

        return Bx_on_ex, By_on_ey, Bz_on_ez

    @staticmethod
    def _E_edges_to_faces(
        Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Усреднение компонент E с рёбер на соответствующие грани (Ex->Bx, Ey->By, Ez->Bz)."""
        # Ex на (i+1/2, j, k), грань Bx на (i, j+1/2, k+1/2) -> 8 соседних рёбер (2 по i x 4 по j,k)
        Ex_j1k1 = 0.25 * (
            Ex + np.roll(Ex, -1, axis=1) + np.roll(Ex, -1, axis=2) + np.roll(np.roll(Ex, -1, axis=1), -1, axis=2)
        )
        Ex_on_bx = 0.5 * (Ex_j1k1 + np.roll(Ex_j1k1, 1, axis=0))

        Ey_i1k1 = 0.25 * (
            Ey + np.roll(Ey, -1, axis=0) + np.roll(Ey, -1, axis=2) + np.roll(np.roll(Ey, -1, axis=0), -1, axis=2)
        )
        Ey_on_by = 0.5 * (Ey_i1k1 + np.roll(Ey_i1k1, 1, axis=1))

        Ez_i1j1 = 0.25 * (
            Ez + np.roll(Ez, -1, axis=0) + np.roll(Ez, -1, axis=1) + np.roll(np.roll(Ez, -1, axis=0), -1, axis=1)
        )
        Ez_on_bz = 0.5 * (Ez_i1j1 + np.roll(Ez_i1j1, 1, axis=2))

        return Ex_on_bx, Ey_on_by, Ez_on_bz

    def update_D_from_EB(
        self,
        grid,
        B_sync: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """
        Вычисление D = dL/dE и запись в grid.Dx, grid.Dy, grid.Dz.
        """
        if self.linear_limit:
            np.multiply(grid.Ex, EPS0, out=grid.Dx)
            np.multiply(grid.Ey, EPS0, out=grid.Dy)
            np.multiply(grid.Ez, EPS0, out=grid.Dz)
            return

        Bx, By, Bz = (grid.Bx, grid.By, grid.Bz) if B_sync is None else B_sync
        orig_B = (grid.Bx, grid.By, grid.Bz)
        try:
            grid.Bx, grid.By, grid.Bz = Bx, By, Bz
            (Ex_c, Ey_c, Ez_c), (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()
        finally:
            grid.Bx, grid.By, grid.Bz = orig_B

        alpha_1, alpha_2 = self._alpha_scalars_at_centers(Ex_c, Ey_c, Ez_c, Bx_c, By_c, Bz_c)
        a1_x, a1_y, a1_z = self._center_to_edges(alpha_1)
        a2_x, a2_y, a2_z = self._center_to_edges(alpha_2)
        Bx_e, By_e, Bz_e = self._B_faces_to_edges(Bx, By, Bz)

        grid.Dx[:] = EPS0 * (a1_x * grid.Ex + a2_x * C_LIGHT * Bx_e)
        grid.Dy[:] = EPS0 * (a1_y * grid.Ey + a2_y * C_LIGHT * By_e)
        grid.Dz[:] = EPS0 * (a1_z * grid.Ez + a2_z * C_LIGHT * Bz_e)

    def update_H_from_EB(
        self,
        grid,
        E_sync: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """
        Вычисление H = -dL/dB и запись в grid.Hx, grid.Hy, grid.Hz.
        """
        if self.linear_limit:
            inv_mu0 = 1.0 / MU0
            np.multiply(grid.Bx, inv_mu0, out=grid.Hx)
            np.multiply(grid.By, inv_mu0, out=grid.Hy)
            np.multiply(grid.Bz, inv_mu0, out=grid.Hz)
            return

        Ex, Ey, Ez = (grid.Ex, grid.Ey, grid.Ez) if E_sync is None else E_sync
        orig_E = (grid.Ex, grid.Ey, grid.Ez)
        try:
            grid.Ex, grid.Ey, grid.Ez = Ex, Ey, Ez
            (Ex_c, Ey_c, Ez_c), (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()
        finally:
            grid.Ex, grid.Ey, grid.Ez = orig_E

        alpha_1, alpha_2 = self._alpha_scalars_at_centers(Ex_c, Ey_c, Ez_c, Bx_c, By_c, Bz_c)
        a1_x, a1_y, a1_z = self._center_to_faces(alpha_1)
        a2_x, a2_y, a2_z = self._center_to_faces(alpha_2)
        Ex_f, Ey_f, Ez_f = self._E_edges_to_faces(Ex, Ey, Ez)

        eps0_c2 = EPS0 * C_LIGHT * C_LIGHT
        inv_c = 1.0 / C_LIGHT
        grid.Hx[:] = eps0_c2 * (a1_x * grid.Bx - a2_x * inv_c * Ex_f)
        grid.Hy[:] = eps0_c2 * (a1_y * grid.By - a2_y * inv_c * Ey_f)
        grid.Hz[:] = eps0_c2 * (a1_z * grid.Bz - a2_z * inv_c * Ez_f)

    def invert_D_to_E(
        self,
        grid,
        B_sync: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        tol: float = 1e-13,
        max_iter: int = 60,
    ) -> None:
        """
        Обращение конститутивного соотношения D -> E после шага Ампера—Максвелла
        векторизованным методом Ньютона с аналитическим 3x3 якобианом.
        """
        if self.linear_limit:
            inv_eps0 = 1.0 / EPS0
            np.multiply(grid.Dx, inv_eps0, out=grid.Ex)
            np.multiply(grid.Dy, inv_eps0, out=grid.Ey)
            np.multiply(grid.Dz, inv_eps0, out=grid.Ez)
            return

        Bx_raw, By_raw, Bz_raw = (grid.Bx, grid.By, grid.Bz) if B_sync is None else B_sync
        # Совмещаем B в точки расположения E/D на рёбрах Yee для локальной согласованности
        Bx_e, By_e, Bz_e = self._B_faces_to_edges(Bx_raw, By_raw, Bz_raw)

        # Стартуем с текущего E^n (оно уже близко к E^{n+1})
        Ex = grid.Ex.copy()
        Ey = grid.Ey.copy()
        Ez = grid.Ez.copy()

        Dx_t, Dy_t, Dz_t = grid.Dx, grid.Dy, grid.Dz
        D_norm = np.sqrt(Dx_t * Dx_t + Dy_t * Dy_t + Dz_t * Dz_t)
        scale_D = np.maximum(D_norm, EPS0 * self.e_inf * 1e-15)

        e2 = self.e_inf * self.e_inf
        e4 = e2 * e2
        c2 = C_LIGHT * C_LIGHT
        B2 = Bx_e * Bx_e + By_e * By_e + Bz_e * Bz_e

        rel_err = np.inf
        for _ in range(max_iter):
            E2 = Ex * Ex + Ey * Ey + Ez * Ez
            EdotB = Ex * Bx_e + Ey * By_e + Ez * Bz_e
            F = E2 - c2 * B2
            G = C_LIGHT * EdotB

            arg = 1.0 - F / e2 - self.eta * (G * G) / e4
            S = np.sqrt(np.maximum(arg, self.delta))
            inv_S = 1.0 / S
            inv_S3 = inv_S * inv_S * inv_S

            # Вектор D_calc(E) = eps0 * (E / S + (eta * G * c / (S * e2)) * B)
            k_g = (self.eta * G * C_LIGHT) / e2
            Dx_c = EPS0 * inv_S * (Ex + k_g * Bx_e)
            Dy_c = EPS0 * inv_S * (Ey + k_g * By_e)
            Dz_c = EPS0 * inv_S * (Ez + k_g * Bz_e)

            Rx = Dx_c - Dx_t
            Ry = Dy_c - Dy_t
            Rz = Dz_c - Dz_t

            R_norm = np.sqrt(Rx * Rx + Ry * Ry + Rz * Rz)
            rel_err = float(np.max(R_norm / scale_D))
            if rel_err <= tol:
                break

            # Аналитический якобиан J_ij = dD_i / dE_j:
            # S_arg > delta => d(1/S)/dE_j = (1/S^3) * (E_j / e2 + eta * G * c * B_j / e4)
            active = (arg > self.delta).astype(np.float64)
            Ux = Ex + k_g * Bx_e
            Uy = Ey + k_g * By_e
            Uz = Ez + k_g * Bz_e

            # Вектор W_j = d(1/S)/dE_j
            coef_w = active * inv_S3 / e2
            Wx = coef_w * Ux
            Wy = coef_w * Uy
            Wz = coef_w * Uz

            # Внешние произведения: EPS0 * (inv_S * I + U (x) W + inv_S * (eta * c^2 / e2) * B (x) B)
            k_bb = EPS0 * inv_S * (self.eta * c2 / e2)
            Jxx = EPS0 * (inv_S + Ux * Wx) + k_bb * Bx_e * Bx_e
            Jxy = EPS0 * (Ux * Wy) + k_bb * Bx_e * By_e
            Jxz = EPS0 * (Ux * Wz) + k_bb * Bx_e * Bz_e

            Jyx = EPS0 * (Uy * Wx) + k_bb * By_e * Bx_e
            Jyy = EPS0 * (inv_S + Uy * Wy) + k_bb * By_e * By_e
            Jyz = EPS0 * (Uy * Wz) + k_bb * By_e * Bz_e

            Jzx = EPS0 * (Uz * Wx) + k_bb * Bz_e * Bx_e
            Jzy = EPS0 * (Uz * Wy) + k_bb * Bz_e * By_e
            Jzz = EPS0 * (inv_S + Uz * Wz) + k_bb * Bz_e * Bz_e

            # Аналитическое обращение 3x3 по правилу Крамера (алгебраические дополнения)
            Cxx = Jyy * Jzz - Jyz * Jzy
            Cxy = Jxz * Jzy - Jxy * Jzz
            Cxz = Jxy * Jyz - Jxz * Jyy

            Cyx = Jyz * Jzx - Jyx * Jzz
            Cyy = Jxx * Jzz - Jxz * Jzx
            Cyz = Jxz * Jyx - Jxx * Jyz

            Czx = Jyx * Jzy - Jyy * Jzx
            Czy = Jxy * Jzx - Jxx * Jzy
            Czz = Jxx * Jyy - Jxy * Jyx

            detJ = Jxx * Cxx + Jxy * Cyx + Jxz * Czx
            inv_det = 1.0 / detJ

            dEx = (Cxx * Rx + Cxy * Ry + Cxz * Rz) * inv_det
            dEy = (Cyx * Rx + Cyy * Ry + Cyz * Rz) * inv_det
            dEz = (Czx * Rx + Czy * Ry + Czz * Rz) * inv_det

            # Ограничение радиуса шага (trust-region) для защиты от 2-цикла на изломе arg = delta
            step_norm = np.sqrt(dEx * dEx + dEy * dEy + dEz * dEz)
            max_step = 0.05 * self.e_inf
            scale_step = np.minimum(1.0, max_step / np.maximum(step_norm, 1e-300))

            Ex -= dEx * scale_step
            Ey -= dEy * scale_step
            Ez -= dEz * scale_step

        else:
            raise RuntimeError(
                f"Метод Ньютона в invert_D_to_E не сошёлся за {max_iter} итераций: "
                f"max относительная невязка = {rel_err:.3e} > {tol:.3e}."
            )

        grid.Ex[:] = Ex
        grid.Ey[:] = Ey
        grid.Ez[:] = Ez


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
