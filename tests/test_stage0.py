
"""
Автоматические тесты приёмки Stage 0 (pytest).
Запускаются на быстрой сетке 32^3 за 60 шагов.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from constants import C_LIGHT
from constitutive import BornInfeldConstitutive
from diagnostics import max_divergences, measure_phase_velocity, total_energy
from grid import YeeGrid3D
from solver import FDTDMaxwellSolver, init_plane_wave


def test_no_forbidden_constructs() -> None:
    """
    Проверка строгого соблюдения запретов Stage 0:
    никакого скалярного порядка psi, никаких complex128 в ядре и никаких
    импортов/ссылок на архивные репозитории.
    """
    repo_root = Path(__file__).resolve().parent.parent
    core_files = [
        "constants.py",
        "grid.py",
        "constitutive.py",
        "solver.py",
        "diagnostics.py",
        "app.py",
    ]
    forbidden_patterns = [
        r"\bpsi\b",
        r"complex128",
        r"complex64",
        r"fork_to_gif",
        r"muon3d",
        r"muon3d_B_H",
        r"part_dyn",
        r"lepton-vortex-model",
    ]

    for fname in core_files:
        content = (repo_root / fname).read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert re.search(pat, content) is None, (
                f"Обнаружена запрещённая конструкция '{pat}' в файле {fname}"
            )


def test_plane_wave_speed_and_energy() -> None:
    """
    Проверка распространения плоской волны со скоростью c (с допуском < 2%
    на сеточную дисперсию Yee при wavelength_cells=16) и сохранения энергии.
    """
    grid = YeeGrid3D(nx=32, ny=32, nz=32, box_size_fm=32.0, cfl=0.5)
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=True)

    wavelength_cells = 16
    init_plane_wave(
        grid=grid,
        amplitude_ratio=1e-6,
        direction="z",
        polarization_angle=0.0,
        wavelength_cells=wavelength_cells,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")

    e0 = total_energy(grid, const)
    profiles = solver.run(n_steps=60)
    e1 = total_energy(grid, const)

    v_phase = measure_phase_velocity(profiles, grid.dz, grid.dt, wavelength_cells)
    rel_speed_err = abs(v_phase - C_LIGHT) / C_LIGHT
    assert rel_speed_err < 0.02, f"Ошибка скорости волны {rel_speed_err:.4f} превышает 2%."

    rel_energy_drift = abs(e1 - e0) / e0
    assert rel_energy_drift < 1e-3, f"Слишком большой дрейф энергии: {rel_energy_drift:.4e}"


def test_divergences_preserved() -> None:
    """Проверка сохранения div B = 0 и div D = 0 на уровне машинной точности."""
    grid = YeeGrid3D(nx=32, ny=32, nz=32, box_size_fm=32.0, cfl=0.5)
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=True)

    init_plane_wave(
        grid=grid,
        amplitude_ratio=1e-6,
        direction="z",
        polarization_angle=np.pi / 4.0,
        wavelength_cells=16,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")

    divB_0, divD_0 = max_divergences(grid)
    assert divB_0 < 1e-12
    assert divD_0 < 1e-12

    solver.run(n_steps=60)
    divB_end, divD_end = max_divergences(grid)
    assert divB_end < 1e-11
    assert divD_end < 1e-11


def test_orthogonal_polarizations_identical() -> None:
    """Две ортогональные линейные поляризации (0° и 90°) должны идти одинаково."""
    def _run_pol(angle: float) -> tuple[float, float]:
        grid = YeeGrid3D(nx=32, ny=32, nz=32, box_size_fm=32.0, cfl=0.5)
        const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=True)
        init_plane_wave(
            grid=grid,
            amplitude_ratio=1e-6,
            direction="z",
            polarization_angle=angle,
            wavelength_cells=16,
        )
        solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")
        solver.run(n_steps=60)
        e_max = float(np.max(np.sqrt(grid.Ex**2 + grid.Ey**2 + grid.Ez**2)))
        en = total_energy(grid, const)
        return e_max, en

    emax_0, en_0 = _run_pol(0.0)
    emax_90, en_90 = _run_pol(np.pi / 2.0)

    assert np.isclose(emax_0, emax_90, rtol=1e-12)
    assert np.isclose(en_0, en_90, rtol=1e-12)


def test_eta_invariance_in_weak_field() -> None:
    """
    В слабом поле (E << E_inf) результат на Stage 0 не должен зависеть
    от параметра двулучепреломления eta (eta = 0 против eta = 1).
    """
    def _run_eta(eta_val: float) -> np.ndarray:
        grid = YeeGrid3D(nx=32, ny=32, nz=32, box_size_fm=32.0, cfl=0.5)
        const = BornInfeldConstitutive(eta=eta_val, delta=1e-6, linear_limit=True)
        init_plane_wave(
            grid=grid,
            amplitude_ratio=1e-6,
            direction="z",
            polarization_angle=0.0,
            wavelength_cells=16,
        )
        solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")
        solver.run(n_steps=60)
        return grid.Ex.copy()

    ex_eta0 = _run_eta(0.0)
    ex_eta1 = _run_eta(1.0)
    assert np.allclose(ex_eta0, ex_eta1, rtol=1e-14, atol=0.0)
