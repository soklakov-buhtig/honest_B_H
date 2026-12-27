"""
Автоматические тесты приёмки Stage 2 (pytest).
Проверяют:
1. Векторизованное обращение D -> E методом Ньютона (невязка < 1e-13) и положительную
   определённость якобиана J = dD/dE при сильных полях и eta in {0, 1, 2}.
2. Сохранение канонической энергии int(E·D - L) dV в нелинейной стоячей волне.
3. Квадратичный сдвиг частоты стоячей волны delta_omega / omega ~ (E0 / E_inf)^2.
4. Двулучепреломление пробных импульсов на сильном фоне B_bg = 0.3 * E_inf / c:
   отсутствие двулучепреломления при eta = 1 (Бой—Плебаньский) и расщепление
   (v_perp - v_par)/c ~ 0.5 * (eta - 1) * beta^2 при eta = 0 и eta = 2.
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, E_INF, EPS0
from constitutive import BornInfeldConstitutive
from diagnostics import (
    measure_packet_group_velocity,
    measure_standing_wave_frequency,
    packet_energy_center_z,
    total_energy,
)
from grid import YeeGrid3D
from solver import FDTDMaxwellSolver, init_plane_pulse, init_standing_wave


def test_newton_inversion_consistency() -> None:
    """
    Проверка точности обращения D -> E методом Ньютона (< 1e-13) и положительной
    определённости якобиана J в сильных нелинейных полях при eta in {0.0, 1.0, 2.0}.
    """
    rng = np.random.default_rng(42)
    shape = (8, 8, 8)

    for eta in (0.0, 1.0, 2.0):
        const = BornInfeldConstitutive(eta=eta, delta=1e-6, linear_limit=False)
        grid = YeeGrid3D(nx=8, ny=8, nz=8, box_size_fm=8.0, cfl=0.5, boundary="periodic")

        # Генерируем сильное произвольное поле (~0.35 E_inf и ~0.35 E_inf / c)
        E_true = rng.uniform(-0.35, 0.35, size=(3, *shape)) * E_INF
        B_true = rng.uniform(-0.35, 0.35, size=(3, *shape)) * (E_INF / C_LIGHT)

        grid.Ex[:], grid.Ey[:], grid.Ez[:] = E_true[0], E_true[1], E_true[2]
        grid.Bx[:], grid.By[:], grid.Bz[:] = B_true[0], B_true[1], B_true[2]

        # 1. Прямой расчёт D(E_true, B_true)
        const.update_D_from_EB(grid)
        D_saved = (grid.Dx.copy(), grid.Dy.copy(), grid.Dz.copy())

        # 2. Портим начальное приближение E и восстанавливаем через invert_D_to_E
        grid.Ex[:] = E_true[0] * 0.7
        grid.Ey[:] = E_true[1] * 0.7
        grid.Ez[:] = E_true[2] * 0.7
        const.invert_D_to_E(grid, tol=1e-13, max_iter=12)

        # 3. Проверяем невязку D(E_rec, B_true) == D_saved
        const.update_D_from_EB(grid)
        dD_norm = np.sqrt(
            (grid.Dx - D_saved[0]) ** 2
            + (grid.Dy - D_saved[1]) ** 2
            + (grid.Dz - D_saved[2]) ** 2
        )
        D_norm = np.maximum(
            np.sqrt(D_saved[0] ** 2 + D_saved[1] ** 2 + D_saved[2] ** 2),
            EPS0 * E_INF * 1e-15,
        )
        max_rel_err = float(np.max(dD_norm / D_norm))
        assert max_rel_err < 1e-12, f"Ошибка обращения Ньютона при eta={eta}: {max_rel_err:.3e}"

        # 4. Эмпирическая проверка монотонности (положительной определённости J):
        # (D(E + dE) - D(E)) · dE > 0 для малого приращения dE
        dE = rng.uniform(-1e-4, 1e-4, size=(3, *shape)) * E_INF
        grid.Ex[:] = E_true[0] + dE[0]
        grid.Ey[:] = E_true[1] + dE[1]
        grid.Ez[:] = E_true[2] + dE[2]
        const.update_D_from_EB(grid)
        monotonicity = (
            (grid.Dx - D_saved[0]) * dE[0]
            + (grid.Dy - D_saved[1]) * dE[1]
            + (grid.Dz - D_saved[2]) * dE[2]
        )
        assert float(np.min(monotonicity)) > 0.0, f"Нарушена положительная определённость J при eta={eta}"


def test_nonlinear_energy_conservation() -> None:
    """
    Сохранение полной канонической энергии int(E·D - L) dV в нелинейной стоячей волне
    (E0 / E_inf = 0.2) с относительным дрейфом < 1e-4.
    """
    grid = YeeGrid3D(nx=16, ny=16, nz=32, box_size_fm=32.0, cfl=0.5, boundary="periodic")
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=False)

    init_standing_wave(grid=grid, amplitude_ratio=0.2, polarization_angle=0.0, wavelength_cells=16)
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")

    e0 = total_energy(grid, const)
    solver.run(n_steps=120)
    e1 = total_energy(grid, const)

    drift = abs(e1 - e0) / e0
    assert drift < 1e-4, f"Слишком большой дрейф нелинейной энергии: {drift:.3e}"


def test_quadratic_frequency_shift() -> None:
    """
    Нелинейный сдвиг частоты стоячей волны delta_omega / omega масштабируется
    квадратично по амплитуде ~ (E0 / E_inf)^2 при удвоении амплитуды (0.1 -> 0.2).
    """
    shifts = []
    for amp in (0.1, 0.2):
        grid = YeeGrid3D(nx=8, ny=8, nz=32, box_size_fm=32.0, cfl=0.5, boundary="periodic")
        const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=False)
        info = init_standing_wave(
            grid=grid, amplitude_ratio=amp, polarization_angle=0.0, wavelength_cells=16
        )
        solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")
        profiles = solver.run(n_steps=250)

        omega_nl = measure_standing_wave_frequency(profiles, dt=grid.dt, wavelength_cells=16)
        rel_shift = (omega_nl - info["omega"]) / info["omega"]
        shifts.append(rel_shift)

    # При увеличении амплитуды в 2 раза сдвиг частоты должен вырасти в 4 раза (допуск 12%)
    ratio = shifts[1] / shifts[0]
    assert shifts[0] < 0.0 and shifts[1] < 0.0, f"Ожидалось замедление колебаний, получено: {shifts}"
    assert abs(ratio - 4.0) / 4.0 < 0.12, f"Отношение сдвигов частоты {ratio:.3f} != 4.0"


def _measure_probe_speed_on_bg(eta: float, pol_angle: float, beta: float = 0.3) -> float:
    """Вспомогательный прогон пробного импульса на поперечном фоне B_bg = (beta * E_inf / c, 0, 0)."""
    grid = YeeGrid3D(nx=8, ny=8, nz=96, box_size_fm=96.0, cfl=0.5, boundary="periodic")
    const = BornInfeldConstitutive(eta=eta, delta=1e-6, linear_limit=False)
    bg_B = (beta * E_INF / C_LIGHT, 0.0, 0.0)

    init_plane_pulse(
        grid=grid,
        amplitude_ratio=1e-5,
        center_z_fm=24.0,
        waist_z_fm=8.0,
        polarization_angle=pol_angle,
        wavelength_cells=16,
        background_B_T=bg_B,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")

    z0, _ = packet_energy_center_z(grid, const, background_B_T=bg_B)
    z_hist = [z0]
    for _ in range(80):
        solver.step()
        z_now, _ = packet_energy_center_z(grid, const, background_B_T=bg_B)
        z_hist.append(z_now)

    return measure_packet_group_velocity(z_hist, dt=grid.dt) / C_LIGHT


def test_vacuum_birefringence_and_boillat_plebanski() -> None:
    """
    Проверка двулучепреломления в сильном поперечном магнитном поле B_bg = 0.3 * E_inf / c:
    - при eta = 1.0 (Бой—Плебаньский): v_perp == v_par (разность < 1e-4);
    - при eta = 0.0 и eta = 2.0: (v_perp - v_par)/c совпадает с 0.5*(eta - 1)*beta^2 в пределах 10%.
    """
    beta = 0.3

    # 1. Случай Боя—Плебаньского (eta = 1.0): двулучепреломления нет
    v_par_1 = _measure_probe_speed_on_bg(eta=1.0, pol_angle=0.0, beta=beta)
    v_perp_1 = _measure_probe_speed_on_bg(eta=1.0, pol_angle=0.5 * np.pi, beta=beta)
    assert abs(v_perp_1 - v_par_1) < 1e-4, (
        f"Нарушено свойство Боя—Плебаньского при eta=1: v_perp={v_perp_1:.6f}, v_par={v_par_1:.6f}"
    )

    # 2. Случаи eta = 0.0 и eta = 2.0: (v_perp - v_par)/c ~ 0.5 * (eta - 1) * beta^2
    for eta in (0.0, 2.0):
        v_par = _measure_probe_speed_on_bg(eta=eta, pol_angle=0.0, beta=beta)
        v_perp = _measure_probe_speed_on_bg(eta=eta, pol_angle=0.5 * np.pi, beta=beta)
        diff_meas = v_perp - v_par
        diff_theory = 0.5 * (eta - 1.0) * (beta ** 2)
        rel_err = abs(diff_meas - diff_theory) / abs(diff_theory)
        assert rel_err < 0.10, (
            f"Расхождение двулучепреломления при eta={eta}: "
            f"измерено {diff_meas:.5f}, теория {diff_theory:.5f} (ошибка {rel_err*100:.1f}%)"
        )
