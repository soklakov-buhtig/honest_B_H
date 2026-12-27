"""
Автоматические тесты приёмки Stage 1 (pytest).
Проверяют:
1. Отсутствие запрещённых конструкций в обновлённом коде.
2. Дискретную бездивергентность 3D-гауссова пакета на старте и в полёте (в interior).
3. Калибровку поглощающего слоя sponge на плоском импульсе (R_E < 1%).
4. Групповую скорость 3D-пакета (v_g ~ c в пределах 3%) и выход за границу
   с отражением < 2% по эталонному вычитанию полей в interior.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from constants import C_LIGHT
from constitutive import BornInfeldConstitutive
from diagnostics import (
    interior_energy,
    max_divergences,
    measure_packet_group_velocity,
    measure_reference_reflection,
    packet_energy_center_z,
)
from grid import YeeGrid3D
from solver import FDTDMaxwellSolver, init_gaussian_packet, init_plane_pulse


def test_no_forbidden_constructs_stage1() -> None:
    """Проверка отсутствия psi, комплексных чисел и импортов из архивных репозиториев."""
    repo_root = Path(__file__).resolve().parent.parent
    files_to_check = [
        "constants.py",
        "grid.py",
        "constitutive.py",
        "solver.py",
        "diagnostics.py",
        "app.py",
        "tests/test_stage1.py",
    ]
    forbidden_patterns = [
        r"\bpsi\b",
        r"complex128",
        r"complex64",
        r"complex256",
        r"np\.complex_",
        r"fork_to_gif",
        r"muon3d",
        r"muon3d_B_H",
        r"part_dyn",
        r"lepton-vortex-model",
    ]

    for fname in files_to_check:
        content = (repo_root / fname).read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert re.search(pat, content) is None, (
                f"Обнаружена запрещённая конструкция '{pat}' в файле {fname}"
            )


def test_gaussian_packet_discrete_divergence_free() -> None:
    """
    3D-гауссов пакет, построенный через роторы потенциалов A и C, должен иметь
    нулевую дивергенцию B и D на старте и в движении внутри interior_slice.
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
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=True)

    init_gaussian_packet(
        grid=grid,
        amplitude_ratio=1e-6,
        waist_fm=5.0,
        polarization_angle=0.3,
        wavelength_cells=10,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="sponge")

    divB_0, divD_0 = max_divergences(grid)
    assert divB_0 < 1e-14, f"Ненулевая div B на старте: {divB_0:.3e}"
    assert divD_0 < 1e-14, f"Ненулевая div D на старте: {divD_0:.3e}"

    solver.run(n_steps=20)
    divB_end, divD_end = max_divergences(grid)
    assert divB_end < 1e-13, f"Дрейф div B в interior: {divB_end:.3e}"
    assert divD_end < 1e-13, f"Дрейф div D в interior: {divD_end:.3e}"


def test_sponge_calibration_plane_pulse() -> None:
    """
    Калибровка sponge-слоя (N_pad=8, p=3, gamma_max*dt=0.8) на нормальном падении:
    плоский гауссов импульс должен выйти через стенку с остаточной энергией < 1%.
    """
    grid = YeeGrid3D(
        nx=16,
        ny=16,
        nz=48,
        box_size_fm=48.0,
        cfl=0.5,
        boundary="sponge",
        sponge_layers=8,
        sponge_gamma_dt=0.8,
        sponge_order=3,
    )
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=True)

    init_plane_pulse(
        grid=grid,
        amplitude_ratio=1e-6,
        center_z_fm=20.0,
        waist_z_fm=4.0,
        polarization_angle=0.0,
        wavelength_cells=8,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="sponge")

    e_init = interior_energy(grid, const)
    # За 80 шагов при cfl=0.5 импульс проходит 40 ячеек (полностью выходит за границу)
    solver.run(n_steps=80)
    e_after = interior_energy(grid, const)

    refl_ratio = e_after / e_init
    assert refl_ratio < 0.01, f"Слишком высокое отражение от sponge: {refl_ratio * 100:.3f}% >= 1%"


def test_3d_packet_group_velocity_and_exit() -> None:
    """
    Движение 3D-пакета (lambda=12, w0=6 на сетке 64^3, N_pad=8):
    1) Групповая скорость до касания границы близка к c (в пределах 3%).
    2) После выхода через sponge коэффициент отражения по эталонному вычитанию < 2%.
    """
    const = BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=True)

    grid_sponge = YeeGrid3D(
        nx=64,
        ny=64,
        nz=64,
        box_size_fm=64.0,
        cfl=0.5,
        boundary="sponge",
        sponge_layers=8,
        sponge_gamma_dt=0.8,
        sponge_order=3,
    )
    init_gaussian_packet(
        grid=grid_sponge,
        amplitude_ratio=1e-6,
        waist_fm=6.0,
        polarization_angle=0.0,
        wavelength_cells=12,
    )
    solver_s = FDTDMaxwellSolver(grid=grid_sponge, constitutive=const, boundary="sponge")

    e_init = interior_energy(grid_sponge, const)
    z_cm_0, _ = packet_energy_center_z(grid_sponge, const)
    z_cm_hist = [z_cm_0]

    # Эталонный увеличенный бокс 96^3 без влияния границ для точного вычитания отражения
    grid_ref = YeeGrid3D(
        nx=96,
        ny=96,
        nz=96,
        box_size_fm=96.0,
        cfl=0.5,
        boundary="periodic",
    )
    init_gaussian_packet(
        grid=grid_ref,
        amplitude_ratio=1e-6,
        waist_fm=6.0,
        polarization_angle=0.0,
        wavelength_cells=12,
    )
    solver_r = FDTDMaxwellSolver(grid=grid_ref, constitutive=const, boundary="periodic")

    # Первые 14 шагов (~7 ячеек пробега) пакет летит свободно внутри interior (зазор 24 > 3*w0=18)
    for _ in range(14):
        solver_s.step()
        solver_r.step()
        z_cm_now, edge_frac = packet_energy_center_z(grid_sponge, const)
        if edge_frac < 0.01:
            z_cm_hist.append(z_cm_now)

    v_group = measure_packet_group_velocity(z_cm_hist, dt=grid_sponge.dt)
    rel_vg_err = abs(v_group - C_LIGHT) / C_LIGHT
    assert rel_vg_err < 0.03, f"Ошибка групповой скорости 3D-пакета: {rel_vg_err * 100:.2f}%"

    # Продолжаем до 70 шагов (35 ячеек пробега): центр пакета полностью выходит за пределы 64^3
    for _ in range(56):
        solver_s.step()
        solver_r.step()

    refl_ref = measure_reference_reflection(grid_sponge, grid_ref, const, e_init)
    assert refl_ref < 0.02, f"Отражение 3D-пакета по эталонному вычитанию: {refl_ref * 100:.3f}% >= 2%"
