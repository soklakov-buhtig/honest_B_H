"""
3D FDTD-интегратор (схема leapfrog на сетке Yee).
Порядок обновления на каждом шаге:
1. B^{n+1/2} = B^{n-1/2} - dt * curl(E^n)
2. D^{n+1}   = D^n       + dt * curl(H^{n+1/2})
3. Обращение D^{n+1} -> E^{n+1}
4. Пересчёт H^{n+1} из конституции (для синхронной диагностики)
"""

from __future__ import annotations

from collections.abc import Callable
import numpy as np

from constitutive import BornInfeldConstitutive
from grid import YeeGrid3D
from initializers import (
    init_gaussian_packet,
    init_plane_pulse,
    init_plane_wave,
    init_standing_wave,
    init_toroidal_vortex,
)

__all__ = [
    "FDTDMaxwellSolver",
    "init_gaussian_packet",
    "init_plane_pulse",
    "init_plane_wave",
    "init_standing_wave",
    "init_toroidal_vortex",
]



class FDTDMaxwellSolver:
    """Векторный FDTD-солвер уравнений Максвелла—Плебаньского."""

    def __init__(
        self,
        grid: YeeGrid3D,
        constitutive: BornInfeldConstitutive,
        boundary: str | None = None,
    ) -> None:
        effective_boundary = grid.boundary if boundary is None else boundary
        if effective_boundary not in ("periodic", "sponge"):
            raise ValueError("Поддерживаются только граничные условия 'periodic' или 'sponge'.")
        if effective_boundary != grid.boundary:
            raise ValueError(
                f"Несовпадение граничных условий солвера ({effective_boundary}) и сетки ({grid.boundary})."
            )

        self.grid = grid
        self.constitutive = constitutive
        self.boundary = effective_boundary
        self.step_count = 0
        self.time_s = 0.0

        # Буферы предыдущего шага для временной экстраполяции 2-го порядка при linear_limit=False
        self._E_prev: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        # Синхронизация буферов D и H из начальных E^0 и B^{-1/2}
        self.constitutive.update_D_from_EB(self.grid)
        self.constitutive.update_H_from_EB(self.grid)

    def step(self) -> None:
        """Один полный шаг по времени dt."""
        dt = self.grid.dt
        is_nonlinear = not self.constitutive.linear_limit

        if is_nonlinear:
            Bx_prev = self.grid.Bx.copy()
            By_prev = self.grid.By.copy()
            Bz_prev = self.grid.Bz.copy()
        else:
            Bx_prev = By_prev = Bz_prev = None

        # 1. Обновление B^{n+1/2} из уравнения Фарадея: dB/dt = -curl(E^n)
        curlEx, curlEy, curlEz = self.grid.curl_E()
        self.grid.Bx -= dt * curlEx
        self.grid.By -= dt * curlEy
        self.grid.Bz -= dt * curlEz

        if self.boundary == "sponge":
            self.grid.Bx *= self.grid.damp_Bx
            self.grid.By *= self.grid.damp_By
            self.grid.Bz *= self.grid.damp_Bz

        # 2. Вычисление H^{n+1/2} из обновлённого B^{n+1/2}
        if is_nonlinear:
            if self._E_prev is None:
                E_half = (self.grid.Ex, self.grid.Ey, self.grid.Ez)
            else:
                E_half = (
                    1.5 * self.grid.Ex - 0.5 * self._E_prev[0],
                    1.5 * self.grid.Ey - 0.5 * self._E_prev[1],
                    1.5 * self.grid.Ez - 0.5 * self._E_prev[2],
                )
            self.constitutive.update_H_from_EB(self.grid, E_sync=E_half)
            self._E_prev = (
                self.grid.Ex.copy(),
                self.grid.Ey.copy(),
                self.grid.Ez.copy(),
            )
        else:
            self.constitutive.update_H_from_EB(self.grid)

        # 3. Обновление D^{n+1} из уравнения Ампера—Максвелла: dD/dt = curl(H^{n+1/2})
        curlHx, curlHy, curlHz = self.grid.curl_H()
        self.grid.Dx += dt * curlHx
        self.grid.Dy += dt * curlHy
        self.grid.Dz += dt * curlHz

        if self.boundary == "sponge":
            self.grid.Dx *= self.grid.damp_Dx
            self.grid.Dy *= self.grid.damp_Dy
            self.grid.Dz *= self.grid.damp_Dz

        # 4. Обращение конституции D^{n+1} -> E^{n+1}
        if is_nonlinear:
            if self.step_count == 0:
                B_next = (self.grid.Bx, self.grid.By, self.grid.Bz)
            else:
                B_next = (
                    1.5 * self.grid.Bx - 0.5 * Bx_prev,
                    1.5 * self.grid.By - 0.5 * By_prev,
                    1.5 * self.grid.Bz - 0.5 * Bz_prev,
                )
            self.constitutive.invert_D_to_E(self.grid, B_sync=B_next)
        else:
            self.constitutive.invert_D_to_E(self.grid)

        self.step_count += 1
        self.time_s += dt


    def run(
        self,
        n_steps: int,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[np.ndarray]:
        """
        Пакетный прогон n_steps шагов.
        Возвращает историю 1D-профилей поперечного поля по оси z для диагностики скорости.
        """
        if n_steps < 1:
            raise ValueError("Число шагов n_steps должно быть >= 1.")

        ix = self.grid.nx // 2
        iy = self.grid.ny // 2
        history_profiles: list[np.ndarray] = [self.grid.Ex[ix, iy, :].copy()]

        for s in range(1, n_steps + 1):
            self.step()
            history_profiles.append(self.grid.Ex[ix, iy, :].copy())
            if progress_callback is not None:
                progress_callback(s, n_steps)

        return history_profiles
