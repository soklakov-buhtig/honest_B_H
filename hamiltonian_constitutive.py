"""
Гамильтонова конституция упругопластической среды u(w) с переменной скоростью света
v(w) = c / n(w) и пределом насыщения поля E_inf (Stage 4.1).

Первичным объектом является гладкая вогнутая плотность энергии u(w) от полной
базовой плотности энергии w = D^2 / (2 * eps0) + B^2 / (2 * mu0) >= 0:
    E = du/dD = D / (eps0 * n(w)),
    H = du/dB = B / (mu0 * n(w)),
    n(w) = 1 / u'(w) >= 1.
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, E_INF, EPS0, MU0


class HamiltonianConstitutive:
    """
    Монотонная гамильтонова конституция (критерий устойчивости Друкера):
    - Режим А (var_c=False): линейный вакуум Максвелла, n(w) = 1.
    - Режим Б (var_c=True, saturation=False): степенной волновод без насыщения,
      n(w) = (1 + w / U0)^p, p = alpha / (2 * (1 + alpha)).
    - Режим В (var_c=True, saturation=True): предел текучести E_sat = E_inf / sqrt(alpha),
      n(w) = sqrt(1 + 2 * alpha * w / U0).
    """

    def __init__(
        self,
        var_c: bool = True,
        saturation: bool = True,
        alpha: float = 1.0,
        e_inf: float = E_INF,
    ) -> None:
        if alpha <= 0.0:
            raise ValueError("Коэффициент нелинейной связи alpha должен быть > 0.0.")
        if e_inf <= 0.0:
            raise ValueError("Предел насыщения E_INF должен быть положительным.")

        self.var_c = bool(var_c)
        self.saturation = bool(saturation)
        self.alpha = float(alpha)
        self.e_inf = float(e_inf)

        # Совместимость с FDTDMaxwellSolver: при var_c=True включается экстраполяция 2-го порядка
        self.linear_limit = not self.var_c

    @property
    def u0(self) -> float:
        """Характерная плотность энергии насыщения U0 = eps0 * E_inf^2 (Дж/м^3)."""
        return EPS0 * self.e_inf * self.e_inf

    @property
    def power_p(self) -> float:
        """Показатель степени p = alpha / (2 * (1 + alpha)) в (0, 0.5) для Режима Б."""
        return self.alpha / (2.0 * (1.0 + self.alpha))

    def refractive_index(self, w: np.ndarray) -> np.ndarray:
        """Эффективный показатель преломления n(w) = 1 / u'(w) >= 1."""
        if not self.var_c:
            return np.ones_like(w, dtype=np.float64)

        w_pos = np.maximum(w, 0.0)
        x = w_pos / self.u0

        if self.saturation:
            return np.sqrt(1.0 + 2.0 * self.alpha * x)

        return np.power(1.0 + x, self.power_p)

    def energy_density(self, w: np.ndarray) -> np.ndarray:
        """Каноническая плотность энергии u(w) в Дж/м^3 (u(0) = 0)."""
        w_pos = np.maximum(w, 0.0)
        if not self.var_c:
            return w_pos

        u0 = self.u0
        x = w_pos / u0

        if self.saturation:
            return (u0 / self.alpha) * (np.sqrt(1.0 + 2.0 * self.alpha * x) - 1.0)

        p = self.power_p
        one_minus_p = 1.0 - p
        return (u0 / one_minus_p) * (np.power(1.0 + x, one_minus_p) - 1.0)

    def phase_velocities_ratio(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Отношения фазовых скоростей малых возмущений к c: (v_parallel / c, v_perp / c).
        Гарантирует 0 < v_parallel <= v_perp <= c.
        """
        if not self.var_c:
            ones = np.ones_like(w, dtype=np.float64)
            return ones, ones

        w_pos = np.maximum(w, 0.0)
        x = w_pos / self.u0

        if self.saturation:
            n = np.sqrt(1.0 + 2.0 * self.alpha * x)
            v_perp_c = 1.0 / n
            v_par_c = 1.0 / (n * n)
            return v_par_c, v_perp_c

        p = self.power_p
        base = 1.0 + x
        v_perp_c = np.power(base, -p)
        v_par_c = np.power(base, -p - 0.5) * np.sqrt(1.0 + (1.0 - 2.0 * p) * x)
        return v_par_c, v_perp_c
    @staticmethod
    def _B_faces_to_edges(
        Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Усреднение компонент B с граней на соответствующие рёбра (Bx->Ex, By->Ey, Bz->Ez)."""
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
    def _vec_edges_to_faces(
        Vx: np.ndarray, Vy: np.ndarray, Vz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Усреднение компонент векторного поля с рёбер на соответствующие грани."""
        Vx_j1k1 = 0.25 * (
            Vx + np.roll(Vx, -1, axis=1) + np.roll(Vx, -1, axis=2) + np.roll(np.roll(Vx, -1, axis=1), -1, axis=2)
        )
        Vx_on_bx = 0.5 * (Vx_j1k1 + np.roll(Vx_j1k1, 1, axis=0))

        Vy_i1k1 = 0.25 * (
            Vy + np.roll(Vy, -1, axis=0) + np.roll(Vy, -1, axis=2) + np.roll(np.roll(Vy, -1, axis=0), -1, axis=2)
        )
        Vy_on_by = 0.5 * (Vy_i1k1 + np.roll(Vy_i1k1, 1, axis=1))

        Vz_i1j1 = 0.25 * (
            Vz + np.roll(Vz, -1, axis=0) + np.roll(Vz, -1, axis=1) + np.roll(np.roll(Vz, -1, axis=0), -1, axis=1)
        )
        Vz_on_bz = 0.5 * (Vz_i1j1 + np.roll(Vz_i1j1, 1, axis=2))

        return Vx_on_bx, Vy_on_by, Vz_on_bz

    @staticmethod
    def _w_on_each_edge(
        Dx: np.ndarray,
        Dy: np.ndarray,
        Dz: np.ndarray,
        Bx: np.ndarray,
        By: np.ndarray,
        Bz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Вычисление w = D^2/(2*eps0) + B^2/(2*mu0) отдельно в центрах каждого из 3 типов рёбер."""
        inv_2eps0 = 0.5 / EPS0
        inv_2mu0 = 0.5 / MU0

        Bx_ex, By_ey, Bz_ez = HamiltonianConstitutive._B_faces_to_edges(Bx, By, Bz)

        Bx_ey = 0.5 * (Bx + np.roll(Bx, 1, axis=2))
        Bx_ez = 0.5 * (Bx + np.roll(Bx, 1, axis=1))

        By_ex = 0.5 * (By + np.roll(By, 1, axis=2))
        By_ez = 0.5 * (By + np.roll(By, 1, axis=0))

        Bz_ex = 0.5 * (Bz + np.roll(Bz, 1, axis=1))
        Bz_ey = 0.5 * (Bz + np.roll(Bz, 1, axis=0))

        Dy_ex = 0.25 * (
            Dy + np.roll(Dy, -1, axis=0) + np.roll(Dy, 1, axis=1) + np.roll(np.roll(Dy, -1, axis=0), 1, axis=1)
        )
        Dz_ex = 0.25 * (
            Dz + np.roll(Dz, -1, axis=0) + np.roll(Dz, 1, axis=2) + np.roll(np.roll(Dz, -1, axis=0), 1, axis=2)
        )

        Dx_ey = 0.25 * (
            Dx + np.roll(Dx, 1, axis=0) + np.roll(Dx, -1, axis=1) + np.roll(np.roll(Dx, 1, axis=0), -1, axis=1)
        )
        Dz_ey = 0.25 * (
            Dz + np.roll(Dz, -1, axis=1) + np.roll(Dz, 1, axis=2) + np.roll(np.roll(Dz, -1, axis=1), 1, axis=2)
        )

        Dx_ez = 0.25 * (
            Dx + np.roll(Dx, 1, axis=0) + np.roll(Dx, -1, axis=2) + np.roll(np.roll(Dx, 1, axis=0), -1, axis=2)
        )
        Dy_ez = 0.25 * (
            Dy + np.roll(Dy, 1, axis=1) + np.roll(Dy, -1, axis=2) + np.roll(np.roll(Dy, 1, axis=1), -1, axis=2)
        )

        w_ex = inv_2eps0 * (Dx * Dx + Dy_ex * Dy_ex + Dz_ex * Dz_ex) + inv_2mu0 * (
            Bx_ex * Bx_ex + By_ex * By_ex + Bz_ex * Bz_ex
        )
        w_ey = inv_2eps0 * (Dx_ey * Dx_ey + Dy * Dy + Dz_ey * Dz_ey) + inv_2mu0 * (
            Bx_ey * Bx_ey + By_ey * By_ey + Bz_ey * Bz_ey
        )
        w_ez = inv_2eps0 * (Dx_ez * Dx_ez + Dy_ez * Dy_ez + Dz * Dz) + inv_2mu0 * (
            Bx_ez * Bx_ez + By_ez * By_ez + Bz_ez * Bz_ez
        )

        return w_ex, w_ey, w_ez

    @staticmethod
    def _w_on_each_face(
        Dx: np.ndarray,
        Dy: np.ndarray,
        Dz: np.ndarray,
        Bx: np.ndarray,
        By: np.ndarray,
        Bz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Вычисление w = D^2/(2*eps0) + B^2/(2*mu0) отдельно в центрах каждого из 3 типов граней."""
        inv_2eps0 = 0.5 / EPS0
        inv_2mu0 = 0.5 / MU0

        Dx_bx, Dy_by, Dz_bz = HamiltonianConstitutive._vec_edges_to_faces(Dx, Dy, Dz)

        Dy_bx = 0.5 * (Dy + np.roll(Dy, -1, axis=2))
        Dz_bx = 0.5 * (Dz + np.roll(Dz, -1, axis=1))

        Dx_by = 0.5 * (Dx + np.roll(Dx, -1, axis=2))
        Dz_by = 0.5 * (Dz + np.roll(Dz, -1, axis=0))

        Dx_bz = 0.5 * (Dx + np.roll(Dx, -1, axis=1))
        Dy_bz = 0.5 * (Dy + np.roll(Dy, -1, axis=0))

        By_bx = 0.25 * (
            By + np.roll(By, 1, axis=0) + np.roll(By, -1, axis=1) + np.roll(np.roll(By, 1, axis=0), -1, axis=1)
        )
        Bz_bx = 0.25 * (
            Bz + np.roll(Bz, 1, axis=0) + np.roll(Bz, -1, axis=2) + np.roll(np.roll(Bz, 1, axis=0), -1, axis=2)
        )

        Bx_by = 0.25 * (
            Bx + np.roll(Bx, -1, axis=0) + np.roll(Bx, 1, axis=1) + np.roll(np.roll(Bx, -1, axis=0), 1, axis=1)
        )
        Bz_by = 0.25 * (
            Bz + np.roll(Bz, 1, axis=1) + np.roll(Bz, -1, axis=2) + np.roll(np.roll(Bz, 1, axis=1), -1, axis=2)
        )

        Bx_bz = 0.25 * (
            Bx + np.roll(Bx, -1, axis=0) + np.roll(Bx, 1, axis=2) + np.roll(np.roll(Bx, -1, axis=0), 1, axis=2)
        )
        By_bz = 0.25 * (
            By + np.roll(By, -1, axis=1) + np.roll(By, 1, axis=2) + np.roll(np.roll(By, -1, axis=1), 1, axis=2)
        )

        w_bx = inv_2eps0 * (Dx_bx * Dx_bx + Dy_bx * Dy_bx + Dz_bx * Dz_bx) + inv_2mu0 * (
            Bx * Bx + By_bx * By_bx + Bz_bx * Bz_bx
        )
        w_by = inv_2eps0 * (Dx_by * Dx_by + Dy_by * Dy_by + Dz_by * Dz_by) + inv_2mu0 * (
            Bx_by * Bx_by + By * By + Bz_by * Bz_by
        )
        w_bz = inv_2eps0 * (Dx_bz * Dx_bz + Dy_bz * Dy_bz + Dz_bz * Dz_bz) + inv_2mu0 * (
            Bx_bz * Bx_bz + By_bz * By_bz + Bz * Bz
        )

        return w_bx, w_by, w_bz

    def update_D_from_EB(
        self,
        grid,
        B_sync: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """
        Стартовая синхронизация полей D и E при инициализации FDTDMaxwellSolver:
        - Если бездивергентное D^0 уже задано инициализатором (тор, гауссов пакет),
          сохраняем D^0 без изменений и пересчитываем согласованное E^0 = du/dD.
        - Если D^0 не задано (плоская/стоячая волна), восстанавливаем D^0 = eps0 * n(w) * E^0.
        """
        if not self.var_c:
            np.multiply(grid.Ex, EPS0, out=grid.Dx)
            np.multiply(grid.Ey, EPS0, out=grid.Dy)
            np.multiply(grid.Ez, EPS0, out=grid.Dz)
            return

        has_D = bool(np.any(grid.Dx) or np.any(grid.Dy) or np.any(grid.Dz))
        if has_D:
            self.invert_D_to_E(grid, B_sync=B_sync)
            return

        Bx, By, Bz = (grid.Bx, grid.By, grid.Bz) if B_sync is None else B_sync
        Dx = EPS0 * grid.Ex
        Dy = EPS0 * grid.Ey
        Dz = EPS0 * grid.Ez

        for _ in range(25):
            w_ex, w_ey, w_ez = self._w_on_each_edge(Dx, Dy, Dz, Bx, By, Bz)
            n_ex = self.refractive_index(w_ex)
            n_ey = self.refractive_index(w_ey)
            n_ez = self.refractive_index(w_ez)
            Dx = 0.5 * Dx + 0.5 * (EPS0 * n_ex * grid.Ex)
            Dy = 0.5 * Dy + 0.5 * (EPS0 * n_ey * grid.Ey)
            Dz = 0.5 * Dz + 0.5 * (EPS0 * n_ez * grid.Ez)

        grid.Dx[:] = Dx
        grid.Dy[:] = Dy
        grid.Dz[:] = Dz


    def update_H_from_EB(
        self,
        grid,
        E_sync: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """
        Вычисление H = du/dB = B / (mu0 * n(w_face)) на гранях Yee и запись в grid.Hx, Hy, Hz.
        """
        inv_mu0 = 1.0 / MU0
        if not self.var_c:
            np.multiply(grid.Bx, inv_mu0, out=grid.Hx)
            np.multiply(grid.By, inv_mu0, out=grid.Hy)
            np.multiply(grid.Bz, inv_mu0, out=grid.Hz)
            return

        w_bx, w_by, w_bz = self._w_on_each_face(
            grid.Dx, grid.Dy, grid.Dz, grid.Bx, grid.By, grid.Bz
        )
        n_bx = self.refractive_index(w_bx)
        n_by = self.refractive_index(w_by)
        n_bz = self.refractive_index(w_bz)

        grid.Hx[:] = (grid.Bx * inv_mu0) / n_bx
        grid.Hy[:] = (grid.By * inv_mu0) / n_by
        grid.Hz[:] = (grid.Bz * inv_mu0) / n_bz

    def invert_D_to_E(
        self,
        grid,
        B_sync: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """
        Явный расчёт E = du/dD = D / (eps0 * n(w_edge)) без итераций Ньютона.
        При переданном B_sync (экстраполированном на t^{n+1}) сохраняет 2-й порядок по времени.
        """
        inv_eps0 = 1.0 / EPS0
        if not self.var_c:
            np.multiply(grid.Dx, inv_eps0, out=grid.Ex)
            np.multiply(grid.Dy, inv_eps0, out=grid.Ey)
            np.multiply(grid.Dz, inv_eps0, out=grid.Ez)
            return

        Bx, By, Bz = (grid.Bx, grid.By, grid.Bz) if B_sync is None else B_sync
        w_ex, w_ey, w_ez = self._w_on_each_edge(grid.Dx, grid.Dy, grid.Dz, Bx, By, Bz)

        n_ex = self.refractive_index(w_ex)
        n_ey = self.refractive_index(w_ey)
        n_ez = self.refractive_index(w_ez)

        grid.Ex[:] = (grid.Dx * inv_eps0) / n_ex
        grid.Ey[:] = (grid.Dy * inv_eps0) / n_ey
        grid.Ez[:] = (grid.Dz * inv_eps0) / n_ez

    def energy_density_at_centers(self, grid) -> np.ndarray:
        """Каноническая плотность энергии u(w) в центрах ячеек (Дж/м^3)."""
        Dx_c, Dy_c, Dz_c = self._vec_edges_to_centers(grid.Dx, grid.Dy, grid.Dz)
        (_, _, _), (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()

        D2_c = Dx_c * Dx_c + Dy_c * Dy_c + Dz_c * Dz_c
        B2_c = Bx_c * Bx_c + By_c * By_c + Bz_c * Bz_c
        w_c = (0.5 / EPS0) * D2_c + (0.5 / MU0) * B2_c
        return self.energy_density(w_c)

    def field_optics_at_centers(self, grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Диагностика оптических параметров в центрах ячеек: (n(w), v_parallel / c, v_perp / c)."""
        Dx_c, Dy_c, Dz_c = self._vec_edges_to_centers(grid.Dx, grid.Dy, grid.Dz)
        (_, _, _), (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()

        D2_c = Dx_c * Dx_c + Dy_c * Dy_c + Dz_c * Dz_c
        B2_c = Bx_c * Bx_c + By_c * By_c + Bz_c * Bz_c
        w_c = (0.5 / EPS0) * D2_c + (0.5 / MU0) * B2_c

        n_c = self.refractive_index(w_c)
        v_par_c, v_perp_c = self.phase_velocities_ratio(w_c)
        return n_c, v_par_c, v_perp_c

    @staticmethod
    def _vec_edges_to_centers(
        Vx: np.ndarray, Vy: np.ndarray, Vz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Усреднение рёберных компонент (Ex, Ey, Ez) в центры ячеек (i+1/2, j+1/2, k+1/2)."""
        Vx_c = 0.25 * (
            Vx + np.roll(Vx, -1, axis=1) + np.roll(Vx, -1, axis=2) + np.roll(np.roll(Vx, -1, axis=1), -1, axis=2)
        )
        Vy_c = 0.25 * (
            Vy + np.roll(Vy, -1, axis=0) + np.roll(Vy, -1, axis=2) + np.roll(np.roll(Vy, -1, axis=0), -1, axis=2)
        )
        Vz_c = 0.25 * (
            Vz + np.roll(Vz, -1, axis=0) + np.roll(Vz, -1, axis=1) + np.roll(np.roll(Vz, -1, axis=0), -1, axis=1)
        )
        return Vx_c, Vy_c, Vz_c
