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
        boundary: str = "periodic",
        sponge_layers: int = 8,
        sponge_gamma_dt: float = 0.8,
        sponge_order: int = 3,
    ) -> None:
        if nx < 8 or ny < 8 or nz < 8:
            raise ValueError("Размер сетки должен быть не меньше 8 по каждой оси.")
        if not (0.0 < cfl < CFL_MAX_3D):
            raise ValueError(
                f"Число Куранта cfl={cfl} должно быть в интервале (0, {CFL_MAX_3D:.4f})."
            )
        if boundary not in ("periodic", "sponge"):
            raise ValueError("Поддерживаются только boundary='periodic' или 'sponge'.")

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

        self.boundary = boundary
        self.sponge_layers = int(sponge_layers) if boundary == "sponge" else 0
        self.sponge_gamma_dt = float(sponge_gamma_dt) if boundary == "sponge" else 0.0
        self.sponge_order = int(sponge_order)

        if boundary == "sponge":
            if self.sponge_layers < 2 or 2 * self.sponge_layers >= min(self.nx, self.ny, self.nz):
                raise ValueError(
                    f"Толщина sponge_layers={self.sponge_layers} должна быть >= 2 и меньше половины сетки."
                )
            if self.sponge_gamma_dt <= 0.0:
                raise ValueError("Параметр затухания sponge_gamma_dt должен быть > 0.")

        # Первичные эволюционирующие поля на сетке Yee (строго float64)
        self.Ex = np.zeros(self.shape, dtype=np.float64)
        self.Ey = np.zeros(self.shape, dtype=np.float64)
        self.Ez = np.zeros(self.shape, dtype=np.float64)

        self.Bx = np.zeros(self.shape, dtype=np.float64)
        self.By = np.zeros(self.shape, dtype=np.float64)
        self.Bz = np.zeros(self.shape, dtype=np.float64)

        # Переменная шага Ампера и производное поле H (не имеет своего шага эволюции)
        self.Dx = np.zeros(self.shape, dtype=np.float64)
        self.Dy = np.zeros(self.shape, dtype=np.float64)
        self.Dz = np.zeros(self.shape, dtype=np.float64)

        self.Hx = np.zeros(self.shape, dtype=np.float64)
        self.Hy = np.zeros(self.shape, dtype=np.float64)
        self.Hz = np.zeros(self.shape, dtype=np.float64)

        # Маски затухания для поглощающего слоя (отдельной маски damp_E нет)
        self.damp_Dx, self.damp_Dy, self.damp_Dz = self._build_edge_damping_masks()
        self.damp_Bx, self.damp_By, self.damp_Bz = self._build_face_damping_masks()

    @property
    def interior_slice(self) -> tuple[slice, slice, slice]:
        """Срез внутренней рабочей области (вне поглощающего слоя sponge)."""
        pad = self.sponge_layers
        if pad == 0:
            return (slice(0, self.nx), slice(0, self.ny), slice(0, self.nz))
        return (
            slice(pad, self.nx - pad),
            slice(pad, self.ny - pad),
            slice(pad, self.nz - pad),
        )

    def _damping_factor_1d(self, coords: np.ndarray, n_cells: int) -> np.ndarray:
        """Множитель exp(-gamma * dt) вдоль одной оси. Вне sponge-слоя возвращает 1.0."""
        pad = self.sponge_layers
        if pad <= 0 or self.sponge_gamma_dt <= 0.0:
            return np.ones_like(coords, dtype=np.float64)

        dist_left = np.maximum(0.0, pad - coords)
        dist_right = np.maximum(0.0, coords - (n_cells - pad))
        depth = np.maximum(dist_left, dist_right) / float(pad)
        gamma_dt = self.sponge_gamma_dt * (depth ** self.sponge_order)
        return np.exp(-gamma_dt)

    def _build_edge_damping_masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Маски затухания exp(-gamma * dt) на рёбрах Yee (для Dx, Dy, Dz)."""
        if self.boundary != "sponge":
            ones = np.ones(self.shape, dtype=np.float64)
            return ones, ones, ones

        i_int = np.arange(self.nx, dtype=np.float64)
        j_int = np.arange(self.ny, dtype=np.float64)
        k_int = np.arange(self.nz, dtype=np.float64)
        i_half, j_half, k_half = i_int + 0.5, j_int + 0.5, k_int + 0.5

        dx_m = (
            self._damping_factor_1d(i_half, self.nx)[:, None, None]
            * self._damping_factor_1d(j_int, self.ny)[None, :, None]
            * self._damping_factor_1d(k_int, self.nz)[None, None, :]
        )
        dy_m = (
            self._damping_factor_1d(i_int, self.nx)[:, None, None]
            * self._damping_factor_1d(j_half, self.ny)[None, :, None]
            * self._damping_factor_1d(k_int, self.nz)[None, None, :]
        )
        dz_m = (
            self._damping_factor_1d(i_int, self.nx)[:, None, None]
            * self._damping_factor_1d(j_int, self.ny)[None, :, None]
            * self._damping_factor_1d(k_half, self.nz)[None, None, :]
        )
        return dx_m, dy_m, dz_m

    def _build_face_damping_masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Маски затухания exp(-gamma * dt) на гранях Yee (для Bx, By, Bz)."""
        if self.boundary != "sponge":
            ones = np.ones(self.shape, dtype=np.float64)
            return ones, ones, ones

        i_int = np.arange(self.nx, dtype=np.float64)
        j_int = np.arange(self.ny, dtype=np.float64)
        k_int = np.arange(self.nz, dtype=np.float64)
        i_half, j_half, k_half = i_int + 0.5, j_int + 0.5, k_int + 0.5

        bx_m = (
            self._damping_factor_1d(i_int, self.nx)[:, None, None]
            * self._damping_factor_1d(j_half, self.ny)[None, :, None]
            * self._damping_factor_1d(k_half, self.nz)[None, None, :]
        )
        by_m = (
            self._damping_factor_1d(i_half, self.nx)[:, None, None]
            * self._damping_factor_1d(j_int, self.ny)[None, :, None]
            * self._damping_factor_1d(k_half, self.nz)[None, None, :]
        )
        bz_m = (
            self._damping_factor_1d(i_half, self.nx)[:, None, None]
            * self._damping_factor_1d(j_half, self.ny)[None, :, None]
            * self._damping_factor_1d(k_int, self.nz)[None, None, :]
        )
        return bx_m, by_m, bz_m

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
    def curl_from_edges(
        self, fx: np.ndarray, fy: np.ndarray, fz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Дискретный ротор поля на рёбрах Yee -> результат на гранях Yee (разности вперёд)."""
        dfz_dy = (np.roll(fz, -1, axis=1) - fz) / self.dy
        dfy_dz = (np.roll(fy, -1, axis=2) - fy) / self.dz
        curl_x = dfz_dy - dfy_dz

        dfx_dz = (np.roll(fx, -1, axis=2) - fx) / self.dz
        dfz_dx = (np.roll(fz, -1, axis=0) - fz) / self.dx
        curl_y = dfx_dz - dfz_dx

        dfy_dx = (np.roll(fy, -1, axis=0) - fy) / self.dx
        dfx_dy = (np.roll(fx, -1, axis=1) - fx) / self.dy
        curl_z = dfy_dx - dfx_dy

        return curl_x, curl_y, curl_z

    def curl_from_faces(
        self, gx: np.ndarray, gy: np.ndarray, gz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Дискретный ротор поля на гранях Yee -> результат на рёбрах Yee (разности назад)."""
        dgz_dy = (gz - np.roll(gz, 1, axis=1)) / self.dy
        dgy_dz = (gy - np.roll(gy, 1, axis=2)) / self.dz
        curl_x = dgz_dy - dgy_dz

        dgx_dz = (gx - np.roll(gx, 1, axis=2)) / self.dz
        dgz_dx = (gz - np.roll(gz, 1, axis=0)) / self.dx
        curl_y = dgx_dz - dgz_dx

        dgy_dx = (gy - np.roll(gy, 1, axis=0)) / self.dx
        dgx_dy = (gx - np.roll(gx, 1, axis=1)) / self.dy
        curl_z = dgy_dx - dgx_dy

        return curl_x, curl_y, curl_z

    def curl_E(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ротор E в точках расположения B: (i, j+1/2, k+1/2) и циклич."""
        return self.curl_from_edges(self.Ex, self.Ey, self.Ez)

    def curl_H(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ротор H в точках расположения D / E: (i+1/2, j, k) и циклич."""
        return self.curl_from_faces(self.Hx, self.Hy, self.Hz)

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
