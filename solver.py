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

    # E^0 при t = 0
    env_e = np.exp(-0.5 * ((z_e - z0_m) / w0_m) ** 2)
    wave_e = E0 * env_e * np.sin(k * (z_e - z0_m))

    # B^{-1/2} при t = -dt/2 (сдвиг центра огибающей на v_phase * (-dt/2))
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
    Задаётся строго через дискретные роторы векторных потенциалов A (на рёбрах)
    и C (на гранях):
      B^{-1/2} = curl_from_edges(A(t = -dt/2))
      D^0      = curl_from_faces(C(t = 0)),   E^0 = D^0 / eps0.
    Обеспечивает max|div B| = 0 и max|div D| = 0 на уровне машинной точности.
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

    # Нормировка амплитуд потенциалов так, чтобы в центре пакета |E| ~ E0 и |B| ~ B0
    # d_z [A0 * cos(k*z)] = -k * A0 * sin(k*z) => для B_y = +B0*sin(k*z) берём A0 = -B0 / k
    # d_z [C0 * cos(k*z)] = -k * C0 * sin(k*z) => для D_x = -d_z C_y = +eps0*E0*sin(k*z) берём C0 = +(eps0*E0)/k
    A0 = -B0 / k
    C0 = (EPS0 * E0) / k

    i_int = np.arange(grid.nx, dtype=np.float64) * grid.dx
    j_int = np.arange(grid.ny, dtype=np.float64) * grid.dy
    k_int = np.arange(grid.nz, dtype=np.float64) * grid.dz

    i_half = i_int + 0.5 * grid.dx
    j_half = j_int + 0.5 * grid.dy
    k_half = k_int + 0.5 * grid.dz

    # 1. Векторный потенциал A(t = -dt/2) на рёбрах Yee (как E)
    cz_b = cz - 0.5 * v_phase * grid.dt
    phase_shift_b = 0.5 * omega * grid.dt

    # Ax на (i+1/2, j, k)
    r2_ax = (i_half[:, None, None] - cx) ** 2 + (j_int[None, :, None] - cy) ** 2 + (k_int[None, None, :] - cz_b) ** 2
    z_ax = k_int[None, None, :] - cz
    Ax = (cos_a * A0) * np.exp(-r2_ax * inv_2w2) * np.cos(k * z_ax + phase_shift_b)

    # Ay на (i, j+1/2, k)
    r2_ay = (i_int[:, None, None] - cx) ** 2 + (j_half[None, :, None] - cy) ** 2 + (k_int[None, None, :] - cz_b) ** 2
    Ay = (sin_a * A0) * np.exp(-r2_ay * inv_2w2) * np.cos(k * z_ax + phase_shift_b)

    Az = np.zeros(grid.shape, dtype=np.float64)

    grid.Bx, grid.By, grid.Bz = grid.curl_from_edges(Ax, Ay, Az)

    # 2. Электрический потенциал C(t = 0) на гранях Yee (как B)
    # Для D = curl_from_faces(C) вдоль поляризации (cos_a, sin_a, 0):
    # Cx задаёт Dy = d_z Cx => амплитуда -sin_a * C0; Cy задаёт Dx = -d_z Cy => амплитуда +cos_a * C0
    # Cx на (i, j+1/2, k+1/2)
    r2_cx = (i_int[:, None, None] - cx) ** 2 + (j_half[None, :, None] - cy) ** 2 + (k_half[None, None, :] - cz) ** 2
    z_c = k_half[None, None, :] - cz
    Cx = (-sin_a * C0) * np.exp(-r2_cx * inv_2w2) * np.cos(k * z_c)

    # Cy на (i+1/2, j, k+1/2)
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
    Инициализация стоячей электромагнитной волны (суммы двух встречных волн вдоль +z и -z)
    на периодической сетке Yee. В стоячей волне F = E^2 - c^2 B^2 != 0, что возбуждает
    нелинейное самовоздействие и квадратичный сдвиг частоты ~ (E0 / E_inf)^2.

    В момент t = 0: E^0(z) = E0 * sin(k * z);
    в момент t = -dt/2: B^{-1/2}(z) = -(E0 / c) * sin(omega * dt / 2) * cos(k * z).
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

    # Сумма встречных волн:
    # E_+(z, t) + E_-(z, t) = 0.5*E0*[sin(kz - wt) + sin(kz + wt)] = E0 * sin(kz) * cos(wt)
    # B_+(z, t) + B_-(z, t) = 0.5*B0*[sin(kz - wt) - sin(kz + wt)] = -B0 * cos(kz) * sin(wt)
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
) -> dict[str, object]:
    """
    Инициализация локализованного тороидально-полоидального 3D электромагнитного вихря
    с намоткой тороидального узла (p, q) строго через дискретные роторы потенциалов на узлах Yee:
      - A(r) на рёбрах Yee -> B^{-1/2} = curl_from_edges(A) на гранях Yee;
      - C(r) на гранях Yee -> D^0 = curl_from_faces(C) на рёбрах Yee (если include_electric=True),
        после чего E^0 восстанавливается нелинейным методом Ньютона invert_D_to_E.

    При явной передаче twist_kappa (без p_toroidal/q_poloidal) сохраняет режим Stage 3.
    Обеспечивает max|div B| = 0 и max|div D| = 0 на старте с машинной точностью.
    """
    if radius_fm <= 0.0:
        raise ValueError("Радиус ядра вихря radius_fm должен быть > 0.")
    if p_toroidal < 0 or q_poloidal < 0 or (p_toroidal + q_poloidal) < 1:
        raise ValueError("Числа витков узла должны удовлетворять p_toroidal >= 0, q_poloidal >= 0 и p + q >= 1.")
    if twist_kappa is not None and not (0.0 <= twist_kappa <= 1.0):
        raise ValueError("Параметр зацепления twist_kappa должен быть в интервале [0, 1].")

    grid.reset_fields()

    if center_fm is None:
        cx = cy = cz = 0.5 * grid.box_size_m
    else:
        cx = float(fm_to_m(center_fm[0]))
        cy = float(fm_to_m(center_fm[1]))
        cz = float(fm_to_m(center_fm[2]))

    R0 = float(fm_to_m(radius_fm))
    inv_2R2 = 0.5 / (R0 * R0)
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

    def _effective_q_weight(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray | float:
        if use_legacy_kappa:
            return kappa_base
        if q_poloidal == 0:
            return 0.0
        rho = np.sqrt(dx * dx + dy * dy)
        phi = np.arctan2(dy, dx)
        theta = np.arctan2(dz, rho - R0)
        return float(q_poloidal) * (1.0 + 0.35 * np.cos(p_toroidal * phi - q_poloidal * theta))

    def _toroidal_poloidal_field(
        x_ax: np.ndarray, y_ax: np.ndarray, z_ax: np.ndarray,
        x_ay: np.ndarray, y_ay: np.ndarray, z_ay: np.ndarray,
        x_az: np.ndarray, y_az: np.ndarray, z_az: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx1, dy1, dz1 = x_ax[:, None, None] - cx, y_ax[None, :, None] - cy, z_ax[None, None, :] - cz
        r2_1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1
        q1 = _effective_q_weight(dx1, dy1, dz1)
        vx = np.exp(-r2_1 * inv_2R2) * (-p_weight * dy1 + q1 * (dx1 * dz1) / R0)

        dx2, dy2, dz2 = x_ay[:, None, None] - cx, y_ay[None, :, None] - cy, z_ay[None, None, :] - cz
        r2_2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2
        q2 = _effective_q_weight(dx2, dy2, dz2)
        vy = np.exp(-r2_2 * inv_2R2) * (p_weight * dx2 + q2 * (dy2 * dz2) / R0)

        dx3, dy3, dz3 = x_az[:, None, None] - cx, y_az[None, :, None] - cy, z_az[None, None, :] - cz
        r2_3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3
        q3 = _effective_q_weight(dx3, dy3, dz3)
        vz = np.exp(-r2_3 * inv_2R2) * (q3 * (R0 * R0 - dx3 * dx3 - dy3 * dy3) / R0)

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
        "A_edges": (Ax, Ay, Az),
    }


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
