"""
Диагностика полей, сохранение инвариантов, контроль дивергенций
и измерение фазовой скорости волны на 3D-сетке Yee.
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, LAMBDA_C_FM, R_VAC_FM
from constitutive import BornInfeldConstitutive
from grid import YeeGrid3D


def total_energy(grid: YeeGrid3D, constitutive: BornInfeldConstitutive) -> float:
    """
    Полная электромагнитная энергия в расчётном объёме (Дж) с синхронизацией
    магнитного поля по времени: B^n = 0.5 * (B^{n-1/2} + B^{n+1/2}) = B^{n-1/2} - 0.5 * dt * curl(E^n).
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

    cell_volume = grid.dx * grid.dy * grid.dz
    return float(np.sum(u_density) * cell_volume)



def max_divergences(grid: YeeGrid3D) -> tuple[float, float]:
    """
    Максимальные по модулю значения дискретных дивергенций:
    - max|div B| (Тл / м)
    - max|div D| (Кл / м^3)
    """
    divB = grid.div_B()
    divD = grid.div_D()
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
