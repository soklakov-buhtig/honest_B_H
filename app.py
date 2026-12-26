"""
Веб-интерфейс Streamlit для 3D-солвера honest_B_H (Stage 0).
Правила:
- Расчёт запускается ТОЛЬКО по явному нажатию кнопки «Run: Linear plane wave».
- Результаты сохраняются в st.session_state; переключение графиков не перезапускает расчёт.
- Никакого скрытого скалярного поля порядка и импортов из старых репозиториев.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from constants import C_LIGHT, CFL_MAX_3D, E_INF
from constitutive import BornInfeldConstitutive
from diagnostics import (
    check_grid_resolution_warnings,
    max_divergences,
    measure_phase_velocity,
    total_energy,
)
from grid import YeeGrid3D
from solver import FDTDMaxwellSolver, init_plane_wave

st.set_page_config(
    page_title="honest_B_H — 3D Maxwell–Plebanski Solver (Stage 0)",
    layout="wide",
)

st.title("honest_B_H — 3D FDTD Солвер (Stage 0: Линейный предел)")
st.caption(
    "Честная 3D Yee-сетка (E, B, D, H). Режим Stage 0: одна декартова сетка, "
    "периодические граничные условия, слабая плоская волна (E << E_∞)."
)

# --- Боковая панель управления ---
with st.sidebar:
    st.header("1. Сетка и время")
    grid_n = st.selectbox("Размер кубической сетки (N³)", options=[16, 24, 32, 48, 64], index=2)
    box_size_fm = st.number_input(
        "Размер бокса L (фм)", min_value=1.0, max_value=2000.0, value=32.0, step=4.0
    )
    cfl = st.slider(
        "Число Куранта (C_CFL)",
        min_value=0.10,
        max_value=float(np.floor(CFL_MAX_3D * 100) / 100),
        value=0.50,
        step=0.05,
    )
    n_steps = st.slider("Количество шагов по времени", min_value=10, max_value=300, value=80, step=10)

    st.header("2. Конституция L(F, G)")
    eta = st.slider(
        "Параметр двулучепреломления η",
        min_value=0.0,
        max_value=2.0,
        value=1.0,
        step=0.05,
        help="η = 1 — полный классический BI (без двулучепреломления); η = 0 — скалярный BI. "
        "На Stage 0 при E << E_∞ система находится в линейном пределе и от η не зависит.",
    )
    delta = st.select_slider(
        "Регуляризатор δ (защита S -> 0)",
        options=[1e-8, 1e-6, 1e-4, 1e-2],
        value=1e-6,
    )
    st.info(f"Предел текучести среды: E_∞ = {E_INF:.3e} В/м\n\nРежим: **Stage 0 (линейный предел)**")

    st.header("3. Начальная плоская волна")
    amp_ratio = st.select_slider(
        "Относительная амплитуда E₀ / E_∞",
        options=[1e-8, 1e-6, 1e-4],
        value=1e-6,
    )
    valid_wavelengths = [w for w in [8, 16, 32] if grid_n % w == 0]
    wavelength_cells = st.selectbox(
        "Длина волны (в ячейках Δz)",
        options=valid_wavelengths,
        index=len(valid_wavelengths) - 1 if len(valid_wavelengths) == 1 else 1,
    )
    pol_deg = st.slider("Угол поляризации (градусы)", min_value=0, max_value=90, value=0, step=15)

    run_clicked = st.button("▶ Run: Linear plane wave", type="primary", use_container_width=True)

# --- Запуск расчёта ТОЛЬКО по нажатию кнопки ---
if run_clicked:
    grid = YeeGrid3D(nx=grid_n, ny=grid_n, nz=grid_n, box_size_fm=box_size_fm, cfl=cfl)
    const = BornInfeldConstitutive(eta=eta, delta=delta, linear_limit=True)

    wave_info = init_plane_wave(
        grid=grid,
        amplitude_ratio=amp_ratio,
        direction="z",
        polarization_angle=np.deg2rad(pol_deg),
        wavelength_cells=wavelength_cells,
    )
    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary="periodic")

    energy_0 = total_energy(grid, const)
    divB_0, divD_0 = max_divergences(grid)

    ix, iy = grid.nx // 2, grid.ny // 2
    cos_a = float(np.cos(np.deg2rad(pol_deg)))
    sin_a = float(np.sin(np.deg2rad(pol_deg)))
    proj_history: list[np.ndarray] = [
        cos_a * grid.Ex[ix, iy, :].copy() + sin_a * grid.Ey[ix, iy, :].copy()
    ]

    progress_bar = st.progress(0, text="Выполняется 3D FDTD расчёт...")

    def _on_progress(step: int, total: int) -> None:
        proj_history.append(
            cos_a * grid.Ex[ix, iy, :].copy() + sin_a * grid.Ey[ix, iy, :].copy()
        )
        if step % max(1, total // 20) == 0 or step == total:
            progress_bar.progress(step / total, text=f"Шаг {step} / {total}")

    solver.run(n_steps=n_steps, progress_callback=_on_progress)
    progress_bar.empty()

    energy_end = total_energy(grid, const)
    divB_end, divD_end = max_divergences(grid)

    v_phase = measure_phase_velocity(
        proj_history,
        dz=grid.dz,
        dt=grid.dt,
        wavelength_cells=wavelength_cells,
    )


    st.session_state["stage0_result"] = {
        "grid_n": grid_n,
        "box_size_fm": box_size_fm,
        "dx_fm": grid.dx_fm,
        "dt": grid.dt,
        "n_steps": n_steps,
        "eta": eta,
        "pol_deg": pol_deg,
        "E0": wave_info["E0"],
        "v_ratio": v_phase / C_LIGHT,
        "energy_0": energy_0,
        "energy_end": energy_end,
        "energy_drift": abs(energy_end - energy_0) / max(energy_0, 1e-300),
        "divB_end": divB_end,
        "divD_end": divD_end,
        "Ex": grid.Ex.copy(),
        "Ey": grid.Ey.copy(),
        "Bx": grid.Bx.copy(),
        "By": grid.By.copy(),
        "warnings": check_grid_resolution_warnings(grid),
    }

# --- Отображение результатов из session_state ---
if "stage0_result" not in st.session_state:
    st.info("Настройте параметры в боковой панели и нажмите **▶ Run: Linear plane wave** для запуска.")
else:
    res = st.session_state["stage0_result"]

    for w in res["warnings"]:
        st.warning(w)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Фазовая скорость v / c", f"{res['v_ratio']:.5f}", delta=f"{(res['v_ratio'] - 1.0)*100:+.2f}%")
    m2.metric("Дрейф энергии |ΔE|/E₀", f"{res['energy_drift']:.2e}")
    m3.metric("max |∇ · B| (Тл/м)", f"{res['divB_end']:.2e}")
    m4.metric("max |∇ · D| (Кл/м³)", f"{res['divD_end']:.2e}")

    tab1, tab2, tab3 = st.tabs(["1D Профиль волны", "2D Срез (плоскость XZ)", "3D Изоповерхности поля"])

    N = res["grid_n"]
    z_coords_fm = np.arange(N) * res["dx_fm"]
    mid = N // 2

    with tab1:
        fig_1d = go.Figure()
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=res["Ex"][mid, mid, :] / res["E0"],
                mode="lines+markers",
                name="Ex / E₀",
            )
        )
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=res["Ey"][mid, mid, :] / res["E0"],
                mode="lines+markers",
                name="Ey / E₀",
            )
        )
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=(res["By"][mid, mid, :] * C_LIGHT) / res["E0"],
                mode="lines",
                line=dict(dash="dash"),
                name="c·By / E₀",
            )
        )
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=(res["Bx"][mid, mid, :] * C_LIGHT) / res["E0"],
                mode="lines",
                line=dict(dash="dot"),
                name="c·Bx / E₀",
            )
        )

        fig_1d.update_layout(
            title=f"Профиль полей вдоль оси z после {res['n_steps']} шагов (поляризация {res['pol_deg']}°)",
            xaxis_title="z (фм)",
            yaxis_title="Нормированная амплитуда",
            height=420,
        )
        st.plotly_chart(fig_1d, use_container_width=True)

    with tab2:
        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            field_choice = st.radio(
                "Компонента для 2D-среза", options=["Ex", "Ey", "Bx", "By"], horizontal=True
            )
        with col_c2:
            normalize_2d = st.checkbox("Нормировать на амплитуду волны (E₀ или B₀)", value=False)

        raw_slice = res[field_choice][:, mid, :].T
        if normalize_2d:
            scale = res["E0"] if field_choice.startswith("E") else (res["E0"] / C_LIGHT)
            slice_2d = raw_slice / scale
            cbar_title = f"{field_choice} / {'E₀' if field_choice.startswith('E') else 'B₀'}"
        else:
            slice_2d = raw_slice
            unit = "В/м" if field_choice.startswith("E") else "Тл"
            cbar_title = f"{field_choice} ({unit})"

        fig_2d = go.Figure(
            data=go.Heatmap(
                z=slice_2d,
                x=z_coords_fm,
                y=z_coords_fm,
                colorscale="RdBu",
                zmid=0.0,
                colorbar=dict(title=cbar_title),
            )
        )
        fig_2d.update_layout(
            title=f"Срез {field_choice} в плоскости XZ (y = {mid * res['dx_fm']:.1f} фм)",
            xaxis_title="x (фм)",
            yaxis_title="z (фм)",
            height=460,
        )
        st.plotly_chart(fig_2d, use_container_width=True)


    with tab3:
        stride = 2 if N > 32 else 1
        st.caption(
            f"3D-визуализация модуля |E| / E₀ (шаг прореживания для рендера: stride = {stride})."
        )
        E_mag = np.sqrt(res["Ex"] ** 2 + res["Ey"] ** 2) / res["E0"]
        E_sub = E_mag[::stride, ::stride, ::stride]
        coords_sub = z_coords_fm[::stride]
        X_g, Y_g, Z_g = np.meshgrid(coords_sub, coords_sub, coords_sub, indexing="ij")

        fig_3d = go.Figure(
            data=go.Isosurface(
                x=X_g.flatten(),
                y=Y_g.flatten(),
                z=Z_g.flatten(),
                value=E_sub.flatten(),
                isomin=0.5,
                isomax=0.95,
                surface_count=3,
                opacity=0.6,
                colorscale="Viridis",
            )
        )
        fig_3d.update_layout(
            title="Изоповерхности |E| / E₀ в 3D-боксе",
            scene=dict(xaxis_title="x (фм)", yaxis_title="y (фм)", zaxis_title="z (фм)"),
            height=540,
        )
        st.plotly_chart(fig_3d, use_container_width=True)
