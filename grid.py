"""
3D декартова разнесённая сетка Yee (FDTD) и дискретные векторные операторы.
Stage 0: периодические граничные условия, строго вещественные массивы float64,
никаких скалярных полей порядка и комплексных чисел.
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, CFL_MAX_3D, fm_to_m


class YeeGrid3D:
    """
    Трёхмерная сетка Yee с шагами dx = dy = dz.

    Размещение компонент на ячейке (i, j, k):
    - Ex: (i + 1/2, j, k)
    - Ey: (i, j + 1/2, k)
    - Ez: (i, j, k + 1/2)
    - Bx: (i, j + 1/2, k + 1/2)
    - By: (i + 1/2, j, k + 1/2)
    - Bz: (i + 1/2, j + 1/2, k)

    Дивергенция B вычисляется в центрах ячеек (i + 1/2, j + 1/2, k + 1/2),
    дивергенция D — в целых узлах сетки (i, j, k).
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        box_size_fm: float,
        cfl: float = 0.5,
    ) -> None:
        if nx < 8 or ny < 8 or nz < 8:
            raise ValueError("Размер сетки должен быть не меньше 8 по каждой оси.")
        if not (0.0 < cfl < CFL_MAX_3D):
            raise ValueError(
                f"Число Куранта cfl={cfl} должно быть в интервале (0, {CFL_MAX_3D:.4f})."
            )

        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.shape = (self.nx, self.ny, self.nz)

        self.box_size_fm = float(box_size_fm)
        self.box_size_m = float(fm_to_m(self.box_size_fm))

        # Кубические ячейки (ориентир по оси nx, если сетка кубическая)
        self.dx = self.box_size_m / self.nx
        self.dy = self.dx
        self.dz = self.dx
        self.dx_fm = self.box_size_fm / self.nx

        self.cfl = float(cfl)
        self.dt = self.cfl * self.dx / C_LIGHT

        # Эволюционирующие поля на сетке Yee (строго float64)
        self.Ex = np.zeros(self.shape, dtype=np.float64)
        self.Ey = np.zeros(self.shape, dtype=np.float64)
        self.Ez = np.zeros(self.shape, dtype=np.float64)

        self.Bx = np.zeros(self.shape, dtype=np.float64)
        self.By = np.zeros(self.shape, dtype=np.float64)
        self.Bz = np.zeros(self.shape, dtype=np.float64)

        self.Dx = np.zeros(self.shape, dtype=np.float64)
        self.Dy = np.zeros(self.shape, dtype=np.float64)
        self.Dz = np.zeros(self.shape, dtype=np.float64)

        # Производное поле H (вычисляется из конституции, не имеет своего шага эволюции)
        self.Hx = np.zeros(self.shape, dtype=np.float64)
        self.Hy = np.zeros(self.shape, dtype=np.float64)
        self.Hz = np.zeros(self.shape, dtype=np.float64)

    def reset_fields(self) -> None:
        """Обнуление всех массивов полей."""
        for arr in (
            self.Ex,
            self.Ey,
            self.Ez,
            self.Bx,
            self.By,
            self.Bz,
            self.Dx,
            self.Dy,
            self.Dz,
            self.Hx,
            self.Hy,
            self.Hz,
        ):
            arr.fill(0.0)

    def curl_E(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Ротор E в точках расположения B: (i, j+1/2, k+1/2) и циклич.
        Использует разности вперёд с периодическими граничными условиями.
        """
        dEz_dy = (np.roll(self.Ez, -1, axis=1) - self.Ez) / self.dy
        dEy_dz = (np.roll(self.Ey, -1, axis=2) - self.Ey) / self.dz
        curl_x = dEz_dy - dEy_dz

        dEx_dz = (np.roll(self.Ex, -1, axis=2) - self.Ex) / self.dz
        dEz_dx = (np.roll(self.Ez, -1, axis=0) - self.Ez) / self.dx
        curl_y = dEx_dz - dEz_dx

        dEy_dx = (np.roll(self.Ey, -1, axis=0) - self.Ey) / self.dx
        dEx_dy = (np.roll(self.Ex, -1, axis=1) - self.Ex) / self.dy
        curl_z = dEy_dx - dEx_dy

        return curl_x, curl_y, curl_z

    def curl_H(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Ротор H в точках расположения D / E: (i+1/2, j, k) и циклич.
        Использует разности назад с периодическими граничными условиями.
        """
        dHz_dy = (self.Hz - np.roll(self.Hz, 1, axis=1)) / self.dy
        dHy_dz = (self.Hy - np.roll(self.Hy, 1, axis=2)) / self.dz
        curl_x = dHz_dy - dHy_dz

        dHx_dz = (self.Hx - np.roll(self.Hx, 1, axis=2)) / self.dz
        dHz_dx = (self.Hz - np.roll(self.Hz, 1, axis=0)) / self.dx
        curl_y = dHx_dz - dHz_dx

        dHy_dx = (self.Hy - np.roll(self.Hy, 1, axis=0)) / self.dx
        dHx_dy = (self.Hx - np.roll(self.Hx, 1, axis=1)) / self.dy
        curl_z = dHy_dx - dHx_dy

        return curl_x, curl_y, curl_z

    def div_B(self) -> np.ndarray:
        """
        Дивергенция B в центрах ячеек (i+1/2, j+1/2, k+1/2).
        Разности вперёд по граням ячейки.
        """
        dBx_dx = (np.roll(self.Bx, -1, axis=0) - self.Bx) / self.dx
        dBy_dy = (np.roll(self.By, -1, axis=1) - self.By) / self.dy
        dBz_dz = (np.roll(self.Bz, -1, axis=2) - self.Bz) / self.dz
        return dBx_dx + dBy_dy + dBz_dz

    def div_D(self) -> np.ndarray:
        """
        Дивергенция D в целых узлах (i, j, k).
        Разности назад по рёбрам, сходящимся в узел.
        """
        dDx_dx = (self.Dx - np.roll(self.Dx, 1, axis=0)) / self.dx
        dDy_dy = (self.Dy - np.roll(self.Dy, 1, axis=1)) / self.dy
        dDz_dz = (self.Dz - np.roll(self.Dz, 1, axis=2)) / self.dz
        return dDx_dx + dDy_dy + dDz_dz

    def fields_at_cell_centers(
        self,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ]:
        """
        Симметричная пространственная интерполяция E и B в центры ячеек (i+1/2, j+1/2, k+1/2)
        для согласованного вычисления инвариантов F, G и плотности энергии.
        """
        # E задано на рёбрах -> усреднение по 4 рёбрам грани/ячейки
        Ex_c = 0.25 * (
            self.Ex
            + np.roll(self.Ex, -1, axis=1)
            + np.roll(self.Ex, -1, axis=2)
            + np.roll(np.roll(self.Ex, -1, axis=1), -1, axis=2)
        )
        Ey_c = 0.25 * (
            self.Ey
            + np.roll(self.Ey, -1, axis=0)
            + np.roll(self.Ey, -1, axis=2)
            + np.roll(np.roll(self.Ey, -1, axis=0), -1, axis=2)
        )
        Ez_c = 0.25 * (
            self.Ez
            + np.roll(self.Ez, -1, axis=0)
            + np.roll(self.Ez, -1, axis=1)
            + np.roll(np.roll(self.Ez, -1, axis=0), -1, axis=1)
        )

        # B задано на гранях -> усреднение по 2 противоположным граням ячейки
        Bx_c = 0.5 * (self.Bx + np.roll(self.Bx, -1, axis=0))
        By_c = 0.5 * (self.By + np.roll(self.By, -1, axis=1))
        Bz_c = 0.5 * (self.Bz + np.roll(self.Bz, -1, axis=2))

        return (Ex_c, Ey_c, Ez_c), (Bx_c, By_c, Bz_c)
