"""
Генераторы начальных электромагнитных конфигураций на сетке Yee:
- плоская волна (init_plane_wave);
- плоский гауссов цуг (init_plane_pulse);
- дискретно-бездивергентный 3D-гауссов волновой пакет (init_gaussian_packet);
- стоячая волна (init_standing_wave);
- локализованный 3D тороидально-полоидальный узел (init_toroidal_vortex).
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, E_INF, EPS0, fm_to_m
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
    omega = (2.0 / grid.dt) * float(np.arcsin(grid.cfl * np.sin(0.5 * k * grid.dz)))

    z_idx = np.arange(grid.nz, dtype=np.float64)
    z_e = z_idx * grid.dz
    z_b = (z_idx + 0.5) * grid.dz

    cos_a = float(np.cos(polarization_angle))
    sin_a = float(np.sin(polarization_angle))

    phase_e = k * z_e
    wave_e = E0 * np.sin(phase_e)

    phase_b = k * z_b - omega * (-0.5 * grid.dt)
    wave_b = B0 * np.sin(phase_b)

    grid.Ex[:, :, :] = (cos_a * wave_e)[None, None, :]
    grid.Ey[:, :, :] = (sin_a * wave_e)[None, None, :]
    grid.Ez.fill(0.0)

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


def init_plane_pulse(
    grid: YeeGrid3D,
    amplitude_ratio: float = 1e-6,
    center_z_fm: float | None = None,
    waist_z_fm: float | None = None,
    polarization_angle: float = 0.0,
    wavelength_cells: int = 12,
    background_B_T: tuple[float, float, float] | None = None,
) -> dict[str, float]:
    """
    Калибровочный плоский гауссов волновой цуг вдоль +z (однородный по x и y).
    Используется для проверки коэффициента отражения от поглощающего слоя sponge.
    """
    grid.reset_fields()

    E0 = float(amplitude_ratio) * E_INF
    B0 = E0 / C_LIGHT

    wavelength_m = wavelength_cells * grid.dz
    k = 2.0 * np.pi / wavelength_m
    omega = (2.0 / grid.dt) * float(np.arcsin(grid.cfl * np.sin(0.5 * k * grid.dz)))

    z0_m = 0.5 * grid.box_size_m if center_z_fm is None else float(fm_to_m(center_z_fm))
    w0_m = (0.5 * wavelength_m) if waist_z_fm is None else float(fm_to_m(waist_z_fm))

    z_idx = np.arange(grid.nz, dtype=np.float64)
    z_e = z_idx * grid.dz
    z_b = (z_idx + 0.5) * grid.dz

    env_e = np.exp(-0.5 * ((z_e - z0_m) / w0_m) ** 2)
    wave_e = E0 * env_e * np.sin(k * (z_e - z0_m))

    v_phase = omega / k
    z0_b = z0_m - 0.5 * v_phase * grid.dt
    env_b = np.exp(-0.5 * ((z_b - z0_b) / w0_m) ** 2)
    wave_b = B0 * env_b * np.sin(k * (z_b - z0_m) + 0.5 * omega * grid.dt)

    cos_a = float(np.cos(polarization_angle))
    sin_a = float(np.sin(polarization_angle))

    grid.Ex[:, :, :] = (cos_a * wave_e)[None, None, :]
    grid.Ey[:, :, :] = (sin_a * wave_e)[None, None, :]
    grid.Ez.fill(0.0)

    grid.Bx[:, :, :] = (-sin_a * wave_b)[None, None, :]
    grid.By[:, :, :] = (cos_a * wave_b)[None, None, :]
    grid.Bz.fill(0.0)

    if background_B_T is not None:
        grid.Bx += float(background_B_T[0])
        grid.By += float(background_B_T[1])
        grid.Bz += float(background_B_T[2])

    return {
        "E0": E0,
        "B0": B0,
        "k": k,
        "omega": omega,
        "wavelength_m": wavelength_m,
        "waist_m": w0_m,
    }


def init_gaussian_packet(
    grid: YeeGrid3D,
    amplitude_ratio: float = 1e-6,
    center_fm: tuple[float, float, float] | None = None,
    waist_fm: float | None = None,
    polarization_angle: float = 0.0,
    wavelength_cells: int = 12,
) -> dict[str, float]:
    """
    Дискретно-бездивергентный 3D-гауссов волновой пакет, бегущий вдоль +z.
    """
    grid.reset_fields()

    E0 = float(amplitude_ratio) * E_INF
    B0 = E0 / C_LIGHT

    wavelength_m = wavelength_cells * grid.dz
    k = 2.0 * np.pi / wavelength_m
    omega = (2.0 / grid.dt) * float(np.arcsin(grid.cfl * np.sin(0.5 * k * grid.dz)))
    v_phase = omega / k

    if center_fm is None:
        cx, cy, cz = 0.5 * grid.box_size_m, 0.5 * grid.box_size_m, 0.5 * grid.box_size_m
    else:
        cx, cy, cz = float(fm_to_m(center_fm[0])), float(fm_to_m(center_fm[1])), float(fm_to_m(center_fm[2]))

    w0_m = (0.5 * wavelength_m) if waist_fm is None else float(fm_to_m(waist_fm))
    inv_2w2 = 0.5 / (w0_m * w0_m)

    cos_a = float(np.cos(polarization_angle))
    sin_a = float(np.sin(polarization_angle))

    A0 = -B0 / k
    C0 = (EPS0 * E0) / k

    i_int = np.arange(grid.nx, dtype=np.float64) * grid.dx
    j_int = np.arange(grid.ny, dtype=np.float64) * grid.dy
    k_int = np.arange(grid.nz, dtype=np.float64) * grid.dz

    i_half = i_int + 0.5 * grid.dx
    j_half = j_int + 0.5 * grid.dy
    k_half = k_int + 0.5 * grid.dz

    cz_b = cz - 0.5 * v_phase * grid.dt
    phase_shift_b = 0.5 * omega * grid.dt

    r2_ax = (i_half[:, None, None] - cx) ** 2 + (j_int[None, :, None] - cy) ** 2 + (k_int[None, None, :] - cz_b) ** 2
    z_ax = k_int[None, None, :] - cz
    Ax = (cos_a * A0) * np.exp(-r2_ax * inv_2w2) * np.cos(k * z_ax + phase_shift_b)

    r2_ay = (i_int[:, None, None] - cx) ** 2 + (j_half[None, :, None] - cy) ** 2 + (k_int[None, None, :] - cz_b) ** 2
    Ay = (sin_a * A0) * np.exp(-r2_ay * inv_2w2) * np.cos(k * z_ax + phase_shift_b)

    Az = np.zeros(grid.shape, dtype=np.float64)
    grid.Bx, grid.By, grid.Bz = grid.curl_from_edges(Ax, Ay, Az)

    r2_cx = (i_int[:, None, None] - cx) ** 2 + (j_half[None, :, None] - cy) ** 2 + (k_half[None, None, :] - cz) ** 2
    z_c = k_half[None, None, :] - cz
    Cx = (-sin_a * C0) * np.exp(-r2_cx * inv_2w2) * np.cos(k * z_c)

    r2_cy = (i_half[:, None, None] - cx) ** 2 + (j_int[None, :, None] - cy) ** 2 + (k_half[None, None, :] - cz) ** 2
    Cy = (cos_a * C0) * np.exp(-r2_cy * inv_2w2) * np.cos(k * z_c)

    Cz = np.zeros(grid.shape, dtype=np.float64)

    grid.Dx, grid.Dy, grid.Dz = grid.curl_from_faces(Cx, Cy, Cz)
    inv_eps0 = 1.0 / EPS0
    np.multiply(grid.Dx, inv_eps0, out=grid.Ex)
    np.multiply(grid.Dy, inv_eps0, out=grid.Ey)
    np.multiply(grid.Dz, inv_eps0, out=grid.Ez)

    return {
        "E0": E0,
        "B0": B0,
        "k": k,
        "omega": omega,
        "wavelength_m": wavelength_m,
        "waist_m": w0_m,
    }

def init_standing_wave(
    grid: YeeGrid3D,
    amplitude_ratio: float = 0.1,
    polarization_angle: float = 0.0,
    wavelength_cells: int = 16,
) -> dict[str, float]:
    """
    Инициализация стоячей электромагнитной волны на периодической сетке Yee.
    """
    if grid.nz % wavelength_cells != 0:
        raise ValueError(
            f"Для периодических ГУ nz={grid.nz} должно делиться на wavelength_cells={wavelength_cells}."
        )

    grid.reset_fields()

    E0 = float(amplitude_ratio) * E_INF
    B0 = E0 / C_LIGHT

    wavelength_m = wavelength_cells * grid.dz
    k = 2.0 * np.pi / wavelength_m
    omega = (2.0 / grid.dt) * float(np.arcsin(grid.cfl * np.sin(0.5 * k * grid.dz)))

    z_idx = np.arange(grid.nz, dtype=np.float64)
    z_e = z_idx * grid.dz
    z_b = (z_idx + 0.5) * grid.dz

    cos_a = float(np.cos(polarization_angle))
    sin_a = float(np.sin(polarization_angle))

    wave_e = E0 * np.sin(k * z_e)
    wave_b = -B0 * np.cos(k * z_b) * np.sin(-0.5 * omega * grid.dt)

    grid.Ex[:, :, :] = (cos_a * wave_e)[None, None, :]
    grid.Ey[:, :, :] = (sin_a * wave_e)[None, None, :]
    grid.Ez.fill(0.0)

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


def init_toroidal_vortex(
    grid: YeeGrid3D,
    constitutive: BornInfeldConstitutive,
    amplitude_ratio: float = 0.35,
    radius_fm: float = 4.5,
    twist_kappa: float | None = None,
    p_toroidal: int = 2,
    q_poloidal: int = 5,
    include_electric: bool = True,
    center_fm: tuple[float, float, float] | None = None,
    envelope_type: str = "spherical",
    tube_aspect_ratio: float = 0.45,
) -> dict[str, object]:
    """
    Инициализация локализованного тороидально-полоидального 3D электромагнитного вихря
    с намоткой тороидального узла (p, q) строго через дискретные роторы потенциалов на узлах Yee.
    Поддерживает две формы огибающей:
      - envelope_type='spherical': сферическая гауссиана exp(-r^2 / (2 R0^2));
      - envelope_type='toroidal': кольцевая тороидальная огибающая exp(-[(rho - R0)^2 + z^2] / (2 a^2)),
        где a = tube_aspect_ratio * R0 (0.10 <= tube_aspect_ratio <= 0.75).
    """
    if radius_fm <= 0.0:
        raise ValueError("Радиус ядра вихря radius_fm должен быть > 0.")
    if p_toroidal < 0 or q_poloidal < 0 or (p_toroidal + q_poloidal) < 1:
        raise ValueError("Числа витков узла должны удовлетворять p_toroidal >= 0, q_poloidal >= 0 и p + q >= 1.")
    if twist_kappa is not None and not (0.0 <= twist_kappa <= 1.0):
        raise ValueError("Параметр зацепления twist_kappa должен быть в интервале [0, 1].")
    if envelope_type not in ("spherical", "toroidal"):
        raise ValueError("Параметр envelope_type должен быть 'spherical' или 'toroidal'.")
    if not (0.10 <= tube_aspect_ratio <= 0.75):
        raise ValueError("Относительная толщина трубки tube_aspect_ratio должна быть в интервале [0.10, 0.75].")

    grid.reset_fields()

    if center_fm is None:
        cx = cy = cz = 0.5 * grid.box_size_m
    else:
        cx = float(fm_to_m(center_fm[0]))
        cy = float(fm_to_m(center_fm[1]))
        cz = float(fm_to_m(center_fm[2]))

    R0 = float(fm_to_m(radius_fm))
    inv_2R2 = 0.5 / (R0 * R0)
    a_tube = float(tube_aspect_ratio) * R0
    inv_2a2 = 0.5 / (a_tube * a_tube)
    is_toroidal_env = envelope_type == "toroidal"

    use_legacy_kappa = twist_kappa is not None
    p_weight = 1.0 if use_legacy_kappa else float(p_toroidal)
    kappa_base = (
        float(twist_kappa)
        if use_legacy_kappa
        else (float(q_poloidal) / float(p_toroidal) if p_toroidal > 0 else float("inf"))
    )

    i_int = np.arange(grid.nx, dtype=np.float64) * grid.dx
    j_int = np.arange(grid.ny, dtype=np.float64) * grid.dy
    k_int = np.arange(grid.nz, dtype=np.float64) * grid.dz

    i_half = i_int + 0.5 * grid.dx
    j_half = j_int + 0.5 * grid.dy
    k_half = k_int + 0.5 * grid.dz

    def _envelope_and_q(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> tuple[np.ndarray, np.ndarray | float]:
        rho = np.sqrt(dx * dx + dy * dy)
        if is_toroidal_env:
            d_tube2 = (rho - R0) ** 2 + dz * dz
            env = np.exp(-d_tube2 * inv_2a2)
        else:
            r2 = dx * dx + dy * dy + dz * dz
            env = np.exp(-r2 * inv_2R2)

        if use_legacy_kappa:
            return env, kappa_base
        if q_poloidal == 0:
            return env, 0.0
        phi = np.arctan2(dy, dx)
        theta = np.arctan2(dz, rho - R0)
        q_eff = float(q_poloidal) * (1.0 + 0.35 * np.cos(p_toroidal * phi - q_poloidal * theta))
        return env, q_eff

    def _toroidal_poloidal_field(
        x_ax: np.ndarray, y_ax: np.ndarray, z_ax: np.ndarray,
        x_ay: np.ndarray, y_ay: np.ndarray, z_ay: np.ndarray,
        x_az: np.ndarray, y_az: np.ndarray, z_az: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx1, dy1, dz1 = x_ax[:, None, None] - cx, y_ax[None, :, None] - cy, z_ax[None, None, :] - cz
        env1, q1 = _envelope_and_q(dx1, dy1, dz1)
        vx = env1 * (-p_weight * dy1 + q1 * (dx1 * dz1) / R0)

        dx2, dy2, dz2 = x_ay[:, None, None] - cx, y_ay[None, :, None] - cy, z_ay[None, None, :] - cz
        env2, q2 = _envelope_and_q(dx2, dy2, dz2)
        vy = env2 * (p_weight * dx2 + q2 * (dy2 * dz2) / R0)

        dx3, dy3, dz3 = x_az[:, None, None] - cx, y_az[None, :, None] - cy, z_az[None, None, :] - cz
        env3, q3 = _envelope_and_q(dx3, dy3, dz3)
        vz = env3 * (q3 * (R0 * R0 - dx3 * dx3 - dy3 * dy3) / R0)

        return vx, vy, vz

    B_target = (float(amplitude_ratio) * E_INF) / C_LIGHT

    if include_electric:
        # 1. Электрический потенциал C на гранях Yee -> D^0 = curl_from_faces(C)
        Cx_raw, Cy_raw, Cz_raw = _toroidal_poloidal_field(
            i_int, j_half, k_half,
            i_half, j_int, k_half,
            i_half, j_half, k_int,
        )
        Dx_raw, Dy_raw, Dz_raw = grid.curl_from_faces(Cx_raw, Cy_raw, Cz_raw)

        D_peak_raw = float(np.max(np.sqrt(Dx_raw ** 2 + Dy_raw ** 2 + Dz_raw ** 2)))
        if D_peak_raw <= 0.0:
            raise RuntimeError("Нулевой ротор при генерации электрического вихря.")

        D_target = EPS0 * float(amplitude_ratio) * E_INF
        scale_C = D_target / D_peak_raw

        grid.Dx[:] = Dx_raw * scale_C
        grid.Dy[:] = Dy_raw * scale_C
        grid.Dz[:] = Dz_raw * scale_C

        # 2. Векторный потенциал A ~ D^0 на рёбрах Yee -> B^{-1/2} = curl_from_edges(A)
        Bx_raw, By_raw, Bz_raw = grid.curl_from_edges(grid.Dx, grid.Dy, grid.Dz)

        B_peak_raw = float(np.max(np.sqrt(Bx_raw ** 2 + By_raw ** 2 + Bz_raw ** 2)))
        if B_peak_raw <= 0.0:
            raise RuntimeError("Нулевой ротор при генерации магнитной обмотки вихря.")

        scale_A = B_target / B_peak_raw
        Ax = grid.Dx * scale_A
        Ay = grid.Dy * scale_A
        Az = grid.Dz * scale_A
        grid.Bx[:] = Bx_raw * scale_A
        grid.By[:] = By_raw * scale_A
        grid.Bz[:] = Bz_raw * scale_A

        # 3. Начальное приближение и точное нелинейное обращение D^0 -> E^0
        inv_eps0 = 1.0 / EPS0
        np.multiply(grid.Dx, inv_eps0, out=grid.Ex)
        np.multiply(grid.Dy, inv_eps0, out=grid.Ey)
        np.multiply(grid.Dz, inv_eps0, out=grid.Ez)
        constitutive.invert_D_to_E(grid)
    else:
        # Резервный контрольный режим: только магнитный потенциал A на рёбрах Yee (D^0 = 0)
        Ax_raw, Ay_raw, Az_raw = _toroidal_poloidal_field(
            i_half, j_int, k_int,
            i_int, j_half, k_int,
            i_int, j_int, k_half,
        )
        Bx_raw, By_raw, Bz_raw = grid.curl_from_edges(Ax_raw, Ay_raw, Az_raw)

        B_peak_raw = float(np.max(np.sqrt(Bx_raw ** 2 + By_raw ** 2 + Bz_raw ** 2)))
        if B_peak_raw <= 0.0:
            raise RuntimeError("Нулевой ротор при генерации магнитного вихря.")

        scale_A = B_target / B_peak_raw
        Ax = Ax_raw * scale_A
        Ay = Ay_raw * scale_A
        Az = Az_raw * scale_A
        grid.Bx[:] = Bx_raw * scale_A
        grid.By[:] = By_raw * scale_A
        grid.Bz[:] = Bz_raw * scale_A

        grid.Dx.fill(0.0)
        grid.Dy.fill(0.0)
        grid.Dz.fill(0.0)
        grid.Ex.fill(0.0)
        grid.Ey.fill(0.0)
        grid.Ez.fill(0.0)

    E0_peak = float(np.max(np.sqrt(grid.Ex ** 2 + grid.Ey ** 2 + grid.Ez ** 2)))
    B0_peak = float(np.max(np.sqrt(grid.Bx ** 2 + grid.By ** 2 + grid.Bz ** 2)))

    return {
        "E0": E0_peak,
        "B0": B0_peak,
        "radius_m": R0,
        "twist_kappa": kappa_base,
        "p_toroidal": int(p_toroidal),
        "q_poloidal": int(q_poloidal),
        "envelope_type": envelope_type,
        "tube_aspect_ratio": float(tube_aspect_ratio),
        "A_edges": (Ax, Ay, Az),
    }
