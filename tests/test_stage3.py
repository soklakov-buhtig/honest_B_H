"""
Автоматические тесты приёмки Stage 3 (pytest).
Проверяют:
1. Без-источниковость (div B = 0, div D = 0) тороидально-полоидального 3D-вихря на старте
   и в эволюции внутри interior (с учётом кромочного эффекта sponge).
2. Сохранение канонической энергии нелинейного 3D-гауссова пакета (E0/E_inf = 0.35).
3. Диагностику эволюции энергии и эффективного радиуса R_eff(t) 3D-вихря (eta = 1.0 и 0.0)
   в открытом боксе sponge без срывов метода Ньютона, а также ненулевую спиральность H_m.
4. Стресс-тест метода Ньютона и регуляризатора delta = 0.01 на плато насыщения S = sqrt(delta)
   при стоячей волне амплитуды E0 / E_inf = 0.995.
"""

from __future__ import annotations

import numpy as np

from constitutive import BornInfeldConstitutive
from diagnostics import (
    effective_core_radius,
    field_extrema_in_interior,
    interior_energy,
    magnetic_helicity_from_potential,
    max_divergences,
    total_energy,
)
from grid import YeeGrid3D
from solver import (
    FDTDMaxwellSolver,
    init_gaussian_packet,
    init_standing_wave,
    init_toroidal_vortex,
)


def test_toroidal_vortex_divergence_free() -> None:
    """
    Проверка отсутствия источников (div B = 0, div D = 0) смешанного 3D-вихря на старте
    и в эволюции (15 шагов на 48^3, R0 = 4 dx, N_pad = 8).
    """
    grid = YeeGrid3D(
        nx=48,
        ny=48,
        nz=48,
        box_size_fm=48.0,
        cfl=0.5,
        boundary="sponge",
        sponge_layers=8,
        sponge_gamma_dt=0.8,
    )
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=False)

    info = init_toroidal_vortex(
        grid=grid,
        constitutive=const,
        amplitude_ratio=0.35,
        radius_fm=4.0,
        twist_kappa=0.5,
        include_electric=True,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="sponge")

    # 1. На старте внутри interior дивергенции должны быть машинным нулём
    divB_0, divD_0 = max_divergences(grid)
    assert divB_0 < 1e-14, f"Ненулевая div B на старте вихря: {divB_0:.3e}"
    assert divD_0 < 1e-14, f"Ненулевая div D на старте вихря: {divD_0:.3e}"

    # Проверка ненулевой спиральности при twist_kappa = 0.5
    h_m = magnetic_helicity_from_potential(grid, *info["A_edges"])
    assert abs(h_m) > 0.0, "Ожидалась ненулевая магнитная спиральность для скрученного вихря."

    # 2. После 15 шагов эволюции проверяем div B в interior и div D с отступом 2 ячейки от кромки sponge
    solver.run(n_steps=15)
    divB_end, _ = max_divergences(grid)
    assert divB_end < 1e-13, f"Дрейф div B в эволюции вихря: {divB_end:.3e}"

    pad = grid.sponge_layers + 2
    inner_sl = (slice(pad, grid.nx - pad), slice(pad, grid.ny - pad), slice(pad, grid.nz - pad))
    divD_deep = float(np.max(np.abs(grid.div_D()[inner_sl])))
    assert divD_deep < 1e-12, f"Дрейф div D в глубине interior вихря: {divD_deep:.3e}"


def test_strong_3d_packet_energy_conservation() -> None:
    """
    Сохранение канонической энергии нелинейного 3D-пакета (E0 / E_inf = 0.35)
    на периодической сетке 32^3 (40 шагов) с осцилляцией/дрейфом < 1.5e-2.
    """
    grid = YeeGrid3D(nx=32, ny=32, nz=32, box_size_fm=32.0, cfl=0.5, boundary="periodic")
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=False)

    init_gaussian_packet(
        grid=grid,
        amplitude_ratio=0.35,
        waist_fm=4.5,
        polarization_angle=0.0,
        wavelength_cells=10,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")

    e0 = total_energy(grid, const)
    solver.run(n_steps=40)
    e1 = total_energy(grid, const)

    rel_var = abs(e1 - e0) / e0
    assert rel_var < 1.5e-2, f"Слишком большое отклонение энергии 3D-пакета: {rel_var:.3e}"


def test_vortex_derrick_dispersion_diagnostics() -> None:
    """
    Диагностика эволюции энергии и эффективного радиуса R_eff(t) 3D-вихря на сетке 64^3
    (N_pad = 8, R0 = 4.5 dx, 30 шагов) при eta = 1.0 и eta = 0.0 без срывов Ньютона.
    """
    for eta in (1.0, 0.0):
        grid = YeeGrid3D(
            nx=64,
            ny=64,
            nz=64,
            box_size_fm=64.0,
            cfl=0.5,
            boundary="sponge",
            sponge_layers=8,
            sponge_gamma_dt=0.8,
        )
        const = BornInfeldConstitutive(eta=eta, delta=1e-6, linear_limit=False)

        init_toroidal_vortex(
            grid=grid,
            constitutive=const,
            amplitude_ratio=0.35,
            radius_fm=4.5,
            twist_kappa=0.5,
            include_electric=True,
        )
        solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="sponge")

        e0 = interior_energy(grid, const)
        r0 = effective_core_radius(grid, const)
        solver.run(n_steps=30)
        e1 = interior_energy(grid, const)
        r1 = effective_core_radius(grid, const)

        assert np.isfinite(e1) and 0.0 < e1 <= e0 * 1.01
        assert np.isfinite(r1) and r1 > 0.0 and r0 > 0.0


def test_saturation_plateau_stress() -> None:
    """
    Стресс-тест метода Ньютона и регуляризатора delta = 0.01 на плато насыщения
    при стоячей волне амплитуды E0 / E_inf = 0.995 (min S = sqrt(delta) = 0.1).
    """
    grid = YeeGrid3D(nx=16, ny=16, nz=32, box_size_fm=32.0, cfl=0.5, boundary="periodic")
    const = BornInfeldConstitutive(eta=1.0, delta=0.01, linear_limit=False)

    init_standing_wave(grid=grid, amplitude_ratio=0.995, polarization_angle=0.0, wavelength_cells=16)
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")

    ext_0 = field_extrema_in_interior(grid, const)
    assert abs(ext_0["min_S"] - 0.1) < 1e-4, f"Ожидалось плато min_S = 0.1, получено {ext_0['min_S']}"

    solver.run(n_steps=40)
    ext_end = field_extrema_in_interior(grid, const)
    assert np.isfinite(ext_end["max_E_ratio"]) and ext_end["min_S"] >= 0.1 - 1e-6
