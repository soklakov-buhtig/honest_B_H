"""
Диагностика полей, сохранение инвариантов, контроль дивергенций
и измерение фазовой скорости волны на 3D-сетке Yee.
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, LAMBDA_C_FM, R_VAC_FM
from constitutive import BornInfeldConstitutive
from grid import YeeGrid3D

def _synchronized_energy_density(
    grid: YeeGrid3D, constitutive: BornInfeldConstitutive
) -> np.ndarray:
    """
    Плотность энергии в центрах ячеек (Дж/м^3) с синхронизацией магнитного поля
    по времени: B^n = B^{n-1/2} - 0.5 * dt * curl(E^n).
    """
    curlEx, curlEy, curlEz = grid.curl_E()
    half_dt = 0.5 * grid.dt

    orig_Bx, orig_By, orig_Bz = grid.Bx, grid.By, grid.Bz
    try:
        grid.Bx = orig_Bx - half_dt * curlEx
        grid.By = orig_By - half_dt * curlEy
        grid.Bz = orig_Bz - half_dt * curlEz
        u_density = constitutive.energy_density_at_centers(grid)
    finally:
        grid.Bx, grid.By, grid.Bz = orig_Bx, orig_By, orig_Bz

    return u_density


def total_energy(grid: YeeGrid3D, constitutive: BornInfeldConstitutive) -> float:
    """Полная электромагнитная энергия во всём расчётном объёме (Дж)."""
    u_density = _synchronized_energy_density(grid, constitutive)
    cell_volume = grid.dx * grid.dy * grid.dz
    return float(np.sum(u_density) * cell_volume)


def interior_energy(grid: YeeGrid3D, constitutive: BornInfeldConstitutive) -> float:
    """
    Электромагнитная энергия строго во внутренней рабочей зоне (interior_slice),
    за вычетом поглощающего слоя sponge (Дж).
    """
    u_density = _synchronized_energy_density(grid, constitutive)
    u_int = u_density[grid.interior_slice]
    cell_volume = grid.dx * grid.dy * grid.dz
    return float(np.sum(u_int) * cell_volume)


def max_divergences(grid: YeeGrid3D) -> tuple[float, float]:
    """
    Максимальные по модулю значения дискретных дивергенций:
    - max|div B| (Тл / м)
    - max|div D| (Кл / м^3)
    При boundary='sponge' срез interior_slice применяется ДО взятия максимума.
    """
    divB = grid.div_B()[grid.interior_slice]
    divD = grid.div_D()[grid.interior_slice]
    return float(np.max(np.abs(divB))), float(np.max(np.abs(divD)))


def measure_phase_velocity(
    profiles: list[np.ndarray],
    dz: float,
    dt: float,
    wavelength_cells: int,
) -> float:
    """
    Оценка фазовой скорости волны вдоль оси z по сдвигу фазы основной пространственной
    гармоники (мода m = nz / wavelength_cells) между первым и последним шагом.
    """
    if len(profiles) < 2:
        raise ValueError("Для измерения скорости нужно минимум 2 временных среза.")

    nz = len(profiles[0])
    mode_idx = nz // wavelength_cells
    k = 2.0 * np.pi / (wavelength_cells * dz)

    # Извлекаем фазу основной моды через вещественные синус- и косинус-проекции
    z_idx = np.arange(nz, dtype=np.float64)
    arg = 2.0 * np.pi * mode_idx * z_idx / nz
    cos_basis = np.cos(arg)
    sin_basis = np.sin(arg)

    phases = []
    for prof in profiles:
        re_part = float(np.dot(prof, cos_basis))
        im_part = float(np.dot(prof, sin_basis))
        # Для sin(k*z - omega*t) = sin(k*z)cos(wt) - cos(k*z)sin(wt)
        phi = np.arctan2(-re_part, im_part)
        phases.append(phi)

    unwrapped_phases = np.unwrap(np.array(phases, dtype=np.float64))
    total_steps = len(profiles) - 1
    delta_phi = float(unwrapped_phases[-1] - unwrapped_phases[0])
    total_time = total_steps * dt

    omega_measured = delta_phi / total_time
    v_phase = omega_measured / k
    return float(v_phase)


def check_grid_resolution_warnings(grid: YeeGrid3D) -> list[str]:
    """Предупреждения о разрешении физических масштабов на текущей сетке."""
    warnings = []
    if grid.dx_fm > R_VAC_FM / 4.0:
        warnings.append(
            f"Шаг сетки dx = {grid.dx_fm:.2f} фм грубее масштаба ядра r_vac ≈ {R_VAC_FM:.2f} фм "
            f"(на Stage 0 для плоской волны это допустимо, но для Stage 3+ потребуется более мелкий шаг)."
        )
    if grid.box_size_fm < LAMBDA_C_FM:
        warnings.append(
            f"Размер бокса {grid.box_size_fm:.1f} фм меньше комптоновского масштаба "
            f"λ_C ≈ {LAMBDA_C_FM:.1f} фм (корона солитона на Stage 3+ не поместится целиком)."
        )
    return warnings



def packet_energy_center_z(
    grid: YeeGrid3D,
    constitutive: BornInfeldConstitutive,
    background_B_T: tuple[float, float, float] | None = None,
) -> tuple[float, float]:
    """
    Вычисляет z-координату центра масс энергии возмущения (в метрах) во внутренней области
    и долю энергии, приходящуюся на граничный слой шириной 2 ячейки у краёв interior.
    Если задан однородный фон background_B_T, перед расчётом энергии он вычитается.
    Возвращает (z_cm_m, edge_energy_fraction).
    """
    if background_B_T is not None:
        orig_B = (grid.Bx, grid.By, grid.Bz)
        try:
            grid.Bx = orig_B[0] - float(background_B_T[0])
            grid.By = orig_B[1] - float(background_B_T[1])
            grid.Bz = orig_B[2] - float(background_B_T[2])
            u_density = _synchronized_energy_density(grid, constitutive)
        finally:
            grid.Bx, grid.By, grid.Bz = orig_B
    else:
        u_density = _synchronized_energy_density(grid, constitutive)

    u_int = u_density[grid.interior_slice]
    total_u = float(np.sum(u_int))
    if total_u <= 0.0:
        return 0.5 * grid.box_size_m, 0.0

    pad = grid.sponge_layers
    nz_int = u_int.shape[2]
    z_centers = (np.arange(pad, pad + nz_int, dtype=np.float64) + 0.5) * grid.dz

    # Интеграл плотности энергии по поперечным плоскостям (x, y)
    u_z = np.sum(u_int, axis=(0, 1))
    z_cm = float(np.dot(u_z, z_centers) / total_u)

    # Доля энергии в крайних 2 слоях перед входом в sponge (индикатор касания границы)
    if nz_int > 4:
        edge_u = float(np.sum(u_z[:2]) + np.sum(u_z[-2:]))
        edge_frac = edge_u / total_u
    else:
        edge_frac = 0.0

    return z_cm, edge_frac


def measure_packet_group_velocity(
    z_cm_history: list[float], dt: float
) -> float:
    """
    Оценка групповой скорости пакета v_g (м/с) по траектории центра масс энергии
    z_cm_history (записанной строго до касания фронтом границы interior).
    """
    if len(z_cm_history) < 2:
        raise ValueError("Для измерения групповой скорости нужно минимум 2 точки траектории.")

    t_arr = np.arange(len(z_cm_history), dtype=np.float64) * dt
    z_arr = np.array(z_cm_history, dtype=np.float64)
    # Линейная регрессия z_cm(t) = v_g * t + z0 устойчивее разности двух точек
    v_group, _ = np.polyfit(t_arr, z_arr, deg=1)
    return float(v_group)


def measure_reference_reflection(
    grid_sponge: YeeGrid3D,
    grid_ref: YeeGrid3D,
    constitutive: BornInfeldConstitutive,
    initial_interior_energy: float,
) -> float:
    """
    Эталонная оценка коэффициента отражения от поглощающего слоя:
    вычитает поле эталонного прогона в расширенном боксе (grid_ref) из поля
    тестируемого бокса (grid_sponge) внутри их общей области interior_slice
    и нормирует энергию отражённой волны на начальную энергию пакета.
    """
    if initial_interior_energy <= 0.0:
        raise ValueError("Начальная энергия пакета должна быть положительной.")

    pad_s = grid_sponge.sponge_layers
    nx_int = grid_sponge.nx - 2 * pad_s
    ny_int = grid_sponge.ny - 2 * pad_s
    nz_int = grid_sponge.nz - 2 * pad_s

    # Центрированное сопоставление interior_slice сетки grid_sponge с сеткой grid_ref
    off_x = (grid_ref.nx - nx_int) // 2
    off_y = (grid_ref.ny - ny_int) // 2
    off_z = (grid_ref.nz - nz_int) // 2

    sl_s = grid_sponge.interior_slice
    sl_r = (
        slice(off_x, off_x + nx_int),
        slice(off_y, off_y + ny_int),
        slice(off_z, off_z + nz_int),
    )

    # Сохраняем разность полей во временную сетку размером с interior для расчёта энергии
    diff_grid = YeeGrid3D(
        nx=nx_int,
        ny=ny_int,
        nz=nz_int,
        box_size_fm=nx_int * grid_sponge.dx_fm,
        cfl=grid_sponge.cfl,
        boundary="periodic",
    )
    diff_grid.Ex[:] = grid_sponge.Ex[sl_s] - grid_ref.Ex[sl_r]
    diff_grid.Ey[:] = grid_sponge.Ey[sl_s] - grid_ref.Ey[sl_r]
    diff_grid.Ez[:] = grid_sponge.Ez[sl_s] - grid_ref.Ez[sl_r]

    diff_grid.Bx[:] = grid_sponge.Bx[sl_s] - grid_ref.Bx[sl_r]
    diff_grid.By[:] = grid_sponge.By[sl_s] - grid_ref.By[sl_r]
    diff_grid.Bz[:] = grid_sponge.Bz[sl_s] - grid_ref.Bz[sl_r]

    refl_energy = total_energy(diff_grid, constitutive)
    return float(refl_energy / initial_interior_energy)



def measure_standing_wave_frequency(
    profiles: list[np.ndarray],
    dt: float,
    wavelength_cells: int,
) -> float:
    """
    Измерение циклической частоты omega (рад/с) колебаний стоячей волны во времени
    по проекции на основную пространственную моду sin(k * z) и линейной регрессии
    набега фазы по пересечениям нуля.
    """
    if len(profiles) < 10:
        raise ValueError("Для измерения частоты стоячей волны нужно минимум 10 временных шагов.")

    nz = len(profiles[0])
    mode_idx = nz // wavelength_cells
    z_idx = np.arange(nz, dtype=np.float64)
    sin_basis = np.sin(2.0 * np.pi * mode_idx * z_idx / nz)

    # Временной ряд амплитуды стоячей волны A(t) ~ cos(omega * t)
    amp_t = np.array([float(np.dot(prof, sin_basis)) for prof in profiles], dtype=np.float64)

    # Находим моменты смены знака A(t) с линейной интерполяцией положения нуля
    zero_times: list[float] = []
    for n in range(len(amp_t) - 1):
        a0, a1 = amp_t[n], amp_t[n + 1]
        if a0 == 0.0:
            zero_times.append(n * dt)
        elif a0 * a1 < 0.0:
            frac = abs(a0) / (abs(a0) + abs(a1))
            zero_times.append((n + frac) * dt)

    if len(zero_times) < 2:
        raise ValueError("Недостаточно полупериодов колебаний для измерения частоты стоячей волны.")

    # Каждый следующий ноль косинуса сдвинут по фазе на pi радиан
    t_zeros = np.array(zero_times, dtype=np.float64)
    phases = np.pi * np.arange(len(zero_times), dtype=np.float64)
    omega_meas, _ = np.polyfit(t_zeros, phases, deg=1)
    return float(omega_meas)


def effective_core_radius(
    grid: YeeGrid3D, constitutive: BornInfeldConstitutive
) -> float:
    """
    Среднеквадратичный радиус распределения энергии R_eff (в фемтометрах)
    во внутренней рабочей области interior_slice относительно центра масс энергии.
    """
    u_density = _synchronized_energy_density(grid, constitutive)
    u_int = u_density[grid.interior_slice]
    total_u = float(np.sum(u_int))
    if total_u <= 0.0:
        return 0.0

    pad = grid.sponge_layers
    nx_i, ny_i, nz_i = u_int.shape
    x_c = (np.arange(pad, pad + nx_i, dtype=np.float64) + 0.5) * grid.dx_fm
    y_c = (np.arange(pad, pad + ny_i, dtype=np.float64) + 0.5) * grid.dx_fm
    z_c = (np.arange(pad, pad + nz_i, dtype=np.float64) + 0.5) * grid.dx_fm

    u_x = np.sum(u_int, axis=(1, 2))
    u_y = np.sum(u_int, axis=(0, 2))
    u_z = np.sum(u_int, axis=(0, 1))

    x_cm = float(np.dot(u_x, x_c) / total_u)
    y_cm = float(np.dot(u_y, y_c) / total_u)
    z_cm = float(np.dot(u_z, z_c) / total_u)

    r2_mean = (
        float(np.dot(u_x, (x_c - x_cm) ** 2))
        + float(np.dot(u_y, (y_c - y_cm) ** 2))
        + float(np.dot(u_z, (z_c - z_cm) ** 2))
    ) / total_u

    return float(np.sqrt(max(r2_mean, 0.0)))

def field_extrema_in_interior(
    grid: YeeGrid3D, constitutive: BornInfeldConstitutive
) -> dict[str, float]:
    """
    Экстремумы полей и оптических/упругих параметров среды в центрах ячеек
    внутренней рабочей области interior_slice:
    - max_E_ratio: max|E| / E_inf
    - max_cB_ratio: max(c|B|) / E_inf
    - min_S, max_S: экстремумы радикала S (или 1/n(w) для гамильтоновой среды)
    - max_n, min_v_perp_c, min_v_par_c: показатель преломления и минимальные фазовые скорости
    """
    (Ex_c, Ey_c, Ez_c), (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()
    sl = grid.interior_slice

    Ex_i, Ey_i, Ez_i = Ex_c[sl], Ey_c[sl], Ez_c[sl]
    Bx_i, By_i, Bz_i = Bx_c[sl], By_c[sl], Bz_c[sl]

    E_mag = np.sqrt(Ex_i * Ex_i + Ey_i * Ey_i + Ez_i * Ez_i)
    cB_mag = C_LIGHT * np.sqrt(Bx_i * Bx_i + By_i * By_i + Bz_i * Bz_i)

    if hasattr(constitutive, "field_optics_at_centers"):
        n_c, v_par_c, v_perp_c = constitutive.field_optics_at_centers(grid)
        max_n = float(np.max(n_c[sl]))
        min_v_perp_c = float(np.min(v_perp_c[sl]))
        min_v_par_c = float(np.min(v_par_c[sl]))
        return {
            "max_E_ratio": float(np.max(E_mag)) / constitutive.e_inf,
            "max_cB_ratio": float(np.max(cB_mag)) / constitutive.e_inf,
            "min_S": 1.0 / max_n,
            "max_S": 1.0,
            "max_n": max_n,
            "min_v_perp_c": min_v_perp_c,
            "min_v_par_c": min_v_par_c,
        }

    from constitutive import compute_invariants

    F, G = compute_invariants(Ex_i, Ey_i, Ez_i, Bx_i, By_i, Bz_i)
    S = constitutive.compute_S(F, G)

    return {
        "max_E_ratio": float(np.max(E_mag)) / constitutive.e_inf,
        "max_cB_ratio": float(np.max(cB_mag)) / constitutive.e_inf,
        "min_S": float(np.min(S)),
        "max_S": float(np.max(S)),
        "max_n": 1.0,
        "min_v_perp_c": 1.0,
        "min_v_par_c": 1.0,
    }


def magnetic_helicity_from_potential(
    grid: YeeGrid3D,
    Ax: np.ndarray,
    Ay: np.ndarray,
    Az: np.ndarray,
) -> float:
    """
    Вычисление магнитной спиральности H_m = int(A · B) dV во внутренней рабочей области
    interior_slice (с интерполяцией A с рёбер и B с граней в центры ячеек).
    """
    orig_E = (grid.Ex, grid.Ey, grid.Ez)
    try:
        grid.Ex, grid.Ey, grid.Ez = Ax, Ay, Az
        (Ax_c, Ay_c, Az_c), (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()
    finally:
        grid.Ex, grid.Ey, grid.Ez = orig_E

    sl = grid.interior_slice
    dot_AB = Ax_c[sl] * Bx_c[sl] + Ay_c[sl] * By_c[sl] + Az_c[sl] * Bz_c[sl]
    cell_volume = grid.dx * grid.dy * grid.dz
    return float(np.sum(dot_AB) * cell_volume)


def dynamic_hopf_indicator(grid: YeeGrid3D) -> float:
    """
    Качественный сравнительный индикатор числа Хопфа Q_H(t) = H_m(t) / Phi_B(t)^2,
    вычисляемый непосредственно из текущего магнитного поля B(t) через
    восстановление векторного потенциала A_Coulomb в кулоновской калибровке
    (div A = 0, A_hat(k) = i * (k x B_hat(k)) / k^2) на сетке центров ячеек.
    """
    _, (Bx_c, By_c, Bz_c) = grid.fields_at_cell_centers()
    nx, ny, nz = Bx_c.shape

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=grid.dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=grid.dy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=grid.dz)
    Kx, Ky, Kz = np.meshgrid(kx, ky, kz, indexing="ij")
    K2 = Kx * Kx + Ky * Ky + Kz * Kz
    K2_safe = np.where(K2 > 0.0, K2, 1.0)

    Bx_hat = np.fft.fftn(Bx_c)
    By_hat = np.fft.fftn(By_c)
    Bz_hat = np.fft.fftn(Bz_c)

    Ax_hat = 1j * (Ky * Bz_hat - Kz * By_hat) / K2_safe
    Ay_hat = 1j * (Kz * Bx_hat - Kx * Bz_hat) / K2_safe
    Az_hat = 1j * (Kx * By_hat - Ky * Bx_hat) / K2_safe

    Ax_hat[0, 0, 0] = 0.0j
    Ay_hat[0, 0, 0] = 0.0j
    Az_hat[0, 0, 0] = 0.0j

    Ax_c = np.real(np.fft.ifftn(Ax_hat))
    Ay_c = np.real(np.fft.ifftn(Ay_hat))
    Az_c = np.real(np.fft.ifftn(Az_hat))

    sl = grid.interior_slice
    dot_AB = Ax_c[sl] * Bx_c[sl] + Ay_c[sl] * By_c[sl] + Az_c[sl] * Bz_c[sl]
    cell_vol = grid.dx * grid.dy * grid.dz
    helicity = float(np.sum(dot_AB) * cell_vol)

    mid_z = (grid.nz // 2) - grid.sponge_layers
    Bx_mid = Bx_c[sl][:, :, mid_z]
    By_mid = By_c[sl][:, :, mid_z]
    Bz_mid = Bz_c[sl][:, :, mid_z]
    B_mid = np.sqrt(Bx_mid * Bx_mid + By_mid * By_mid + Bz_mid * Bz_mid)
    phi_B = float(np.sum(B_mid) * (grid.dx * grid.dy))
    if phi_B <= 1e-300:
        return 0.0

    return float(helicity / (phi_B * phi_B))

def effective_polarization_charge_profile(
    grid: YeeGrid3D,
    constitutive: BornInfeldConstitutive,
    radii_fm: list[float] | tuple[float, ...],
) -> list[float]:
    """
    Вычисляет безразмерный связанный (поляризационный) поток q_eff(R_k) / Q_0
    внутри вложенных эйлеровых сфер радиусов R_k (в фм) вокруг центра масс энергии,
    нормированный на собственный масштаб модели Q_0 = eps0 * E_inf * r_vac^2:
      q_eff(R) = int_{V_R} eps0 * div(E) dV = -int_{V_R} div(D - eps0 * E) dV
    (при этом свободный заряд строго равен нулю: div D = 0).
    """
    from constants import EPS0, fm_to_m

    r_vac_m = float(fm_to_m(R_VAC_FM))
    q0_scale = EPS0 * constitutive.e_inf * (r_vac_m * r_vac_m)

    u_density = _synchronized_energy_density(grid, constitutive)
    u_int = u_density[grid.interior_slice]
    total_u = float(np.sum(u_int))

    pad = grid.sponge_layers
    nx_i, ny_i, nz_i = u_int.shape
    x_c = (np.arange(pad, pad + nx_i, dtype=np.float64) + 0.5) * grid.dx_fm
    y_c = (np.arange(pad, pad + ny_i, dtype=np.float64) + 0.5) * grid.dx_fm
    z_c = (np.arange(pad, pad + nz_i, dtype=np.float64) + 0.5) * grid.dx_fm

    if total_u > 0.0:
        cx = float(np.dot(np.sum(u_int, axis=(1, 2)), x_c) / total_u)
        cy = float(np.dot(np.sum(u_int, axis=(0, 2)), y_c) / total_u)
        cz = float(np.dot(np.sum(u_int, axis=(0, 1)), z_c) / total_u)
    else:
        cx = cy = cz = 0.5 * grid.box_size_fm

    (Ex_c, Ey_c, Ez_c), _ = grid.fields_at_cell_centers()
    dEx_dx = (Ex_c[2:, 1:-1, 1:-1] - Ex_c[:-2, 1:-1, 1:-1]) / (2.0 * grid.dx)
    dEy_dy = (Ey_c[1:-1, 2:, 1:-1] - Ey_c[1:-1, :-2, 1:-1]) / (2.0 * grid.dy)
    dEz_dz = (Ez_c[1:-1, 1:-1, 2:] - Ez_c[1:-1, 1:-1, :-2]) / (2.0 * grid.dz)
    rho_pol_inner = EPS0 * (dEx_dx + dEy_dy + dEz_dz)

    x_in = (np.arange(1, grid.nx - 1, dtype=np.float64) + 0.5) * grid.dx_fm
    y_in = (np.arange(1, grid.ny - 1, dtype=np.float64) + 0.5) * grid.dx_fm
    z_in = (np.arange(1, grid.nz - 1, dtype=np.float64) + 0.5) * grid.dx_fm

    r2_grid = (
        (x_in[:, None, None] - cx) ** 2
        + (y_in[None, :, None] - cy) ** 2
        + (z_in[None, None, :] - cz) ** 2
    )

    p_inner = max(0, pad - 1)
    sl_in = (
        slice(p_inner, rho_pol_inner.shape[0] - p_inner),
        slice(p_inner, rho_pol_inner.shape[1] - p_inner),
        slice(p_inner, rho_pol_inner.shape[2] - p_inner),
    )
    rho_sub = rho_pol_inner[sl_in]
    r2_sub = r2_grid[sl_in]
    cell_vol = grid.dx * grid.dy * grid.dz

    charges_norm: list[float] = []
    for r_fm in radii_fm:
        q_coulomb = float(np.sum(rho_sub[r2_sub <= (float(r_fm) ** 2)]) * cell_vol)
        charges_norm.append(q_coulomb / q0_scale)

    return charges_norm
