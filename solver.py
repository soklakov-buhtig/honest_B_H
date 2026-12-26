"""
3D FDTD-интегратор (схема leapfrog на сетке Yee) и инициализатор плоской волны.
Порядок обновления на каждом шаге:
1. B^{n+1/2} = B^{n-1/2} - dt * curl(E^n)
2. D^{n+1}   = D^n       + dt * curl(H^{n+1/2})
3. Обращение D^{n+1} -> E^{n+1}
4. Пересчёт H^{n+1} из конституции (для синхронной диагностики)
"""

from __future__ import annotations

from collections.abc import Callable
import numpy as np

from constants import C_LIGHT, E_INF
from constitutive import BornInfeldConstitutive
from grid import YeeGrid3D


def init_plane_wave(
    grid: YeeGrid3D,
    amplitude_ratio: float = 1e-6,
    direction: str = "z",
    polarization_angle: float = 0.0,
    wavelength_cells: int = 16,
) -> dict[str, float]:
    """
    Инициализация линейно поляризованной плоской волны строго на узлах Yee-сетки
    со сдвигом на полшага по пространству и времени (t = 0 для E, t = -dt/2 для B).

    По умолчанию распространяется вдоль +z (direction='z'):
    - при polarization_angle = 0.0: E вдоль +x, B вдоль +y (правая тройка E x B || +z)
    - при polarization_angle = pi/2: E вдоль +y, B вдоль -x
    """
    if direction != "z":
        raise ValueError("В Stage 0 поддерживается распространение вдоль direction='z'.")
    if grid.nz % wavelength_cells != 0:
        raise ValueError(
            f"Для периодических ГУ число ячеек nz={grid.nz} должно делиться "
            f"на wavelength_cells={wavelength_cells} без остатка."
        )

    grid.reset_fields()

    E0 = float(amplitude_ratio) * E_INF
    B0 = E0 / C_LIGHT

    wavelength_m = wavelength_cells * grid.dz
    k = 2.0 * np.pi / wavelength_m
    # Точная сеточная частота моды Yee (исключает паразитную встречную волну при старте)
    omega = (2.0 / grid.dt) * float(np.arcsin(grid.cfl * np.sin(0.5 * k * grid.dz)))


    # Координаты узлов на сетке Yee вдоль оси z
    z_idx = np.arange(grid.nz, dtype=np.float64)
    z_e = z_idx * grid.dz  # Ex, Ey находятся в целых плоскостях k * dz
    z_b = (z_idx + 0.5) * grid.dz  # Bx, By находятся в полуцелых плоскостях (k + 1/2) * dz

    cos_a = float(np.cos(polarization_angle))
    sin_a = float(np.sin(polarization_angle))

    # E^0 в момент времени t = 0
    phase_e = k * z_e
    wave_e = E0 * np.sin(phase_e)

    # B^{-1/2} в момент времени t = -dt / 2 и на полуцелых узлах z + dz/2
    phase_b = k * z_b - omega * (-0.5 * grid.dt)
    wave_b = B0 * np.sin(phase_b)

    # Заполнение 3D массивов (однородно по x и y)
    grid.Ex[:, :, :] = (cos_a * wave_e)[None, None, :]
    grid.Ey[:, :, :] = (sin_a * wave_e)[None, None, :]
    grid.Ez.fill(0.0)

    # Для волны вдоль +z: B = (k_hat x E) / c => Bx = -Ey/c, By = Ex/c
    grid.Bx[:, :, :] = (-sin_a * wave_b)[None, None, :]
    grid.By[:, :, :] = (cos_a * wave_b)[None, None, :]
    grid.Bz.fill(0.0)

    return {
        "E0": E0,
        "B0": B0,
        "k": k,
        "omega": omega,
        "wavelength_m": wavelength_m,
    }


class FDTDMaxwellSolver:
    """Векторный FDTD-солвер уравнений Максвелла—Плебаньского."""

    def __init__(
        self,
        grid: YeeGrid3D,
        constitutive: BornInfeldConstitutive,
        boundary: str = "periodic",
    ) -> None:
        if boundary != "periodic":
            raise ValueError("В Stage 0 поддерживаются только граничные условия boundary='periodic'.")

        self.grid = grid
        self.constitutive = constitutive
        self.boundary = boundary
        self.step_count = 0
        self.time_s = 0.0

        # Синхронизация буферов D и H из начальных E^0 и B^{-1/2}
        self.constitutive.update_D_from_EB(self.grid)
        self.constitutive.update_H_from_EB(self.grid)

    def step(self) -> None:
        """Один полный шаг по времени dt."""
        dt = self.grid.dt

        # 1. Обновление B^{n+1/2} из уравнения Фарадея: dB/dt = -curl(E^n)
        curlEx, curlEy, curlEz = self.grid.curl_E()
        self.grid.Bx -= dt * curlEx
        self.grid.By -= dt * curlEy
        self.grid.Bz -= dt * curlEz

        # 2. Вычисление H^{n+1/2} из обновлённого B^{n+1/2}
        self.constitutive.update_H_from_EB(self.grid)

        # 3. Обновление D^{n+1} из уравнения Ампера—Максвелла: dD/dt = curl(H^{n+1/2})
        curlHx, curlHy, curlHz = self.grid.curl_H()
        self.grid.Dx += dt * curlHx
        self.grid.Dy += dt * curlHy
        self.grid.Dz += dt * curlHz

        # 4. Обращение конституции D^{n+1} -> E^{n+1}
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
