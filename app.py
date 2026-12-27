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
    effective_core_radius,
    field_extrema_in_interior,
    interior_energy,
    magnetic_helicity_from_potential,
    max_divergences,
    measure_packet_group_velocity,
    measure_phase_velocity,
    measure_standing_wave_frequency,
    packet_energy_center_z,
)
from grid import YeeGrid3D
from solver import (
    FDTDMaxwellSolver,
    init_gaussian_packet,
    init_plane_pulse,
    init_plane_wave,
    init_standing_wave,
    init_toroidal_vortex,
)


st.set_page_config(
    page_title="honest_B_H — 3D Maxwell–Plebanski Solver (Stage 0–1)",
    layout="wide",
)

st.title("honest_B_H — 3D FDTD Солвер (Stage 0–1: Линейная динамика и открытые границы)")
st.caption(
    "Честная 3D Yee-сетка (E, B, D, H). Режим Stage 0–1: слабый предел (E << E_∞), "
    "периодические границы или поглощающий слой (sponge), бездивергентные 3D-пакеты."
)


# --- Боковая панель управления ---
with st.sidebar:
    st.header("1. Сценарий и границы")
    scenario = st.selectbox(
        "Режим задачи",
        options=[
            "Linear plane wave",
            "Nonlinear standing wave",
            "Plane wave packet (1D-envelope)",
            "3D Gaussian wave packet",
            "3D Toroidal-poloidal vortex",
        ],
        index=0,
    )


    default_bc_idx = 0 if scenario == "Linear plane wave" else 1
    boundary = st.selectbox(
        "Граничные условия",
        options=["periodic", "sponge"],
        index=default_bc_idx,
    )

    st.header("2. Сетка и время")
    default_grid_idx = 4 if scenario == "3D Gaussian wave packet" else 2
    grid_n = st.selectbox(
        "Размер кубической сетки (N³)", options=[16, 24, 32, 48, 64], index=default_grid_idx
    )
    box_size_fm = st.number_input(
        "Размер бокса L (фм)", min_value=1.0, max_value=2000.0, value=float(grid_n), step=4.0
    )
    cfl = st.slider(
        "Число Куранта (C_CFL)",
        min_value=0.10,
        max_value=float(np.floor(CFL_MAX_3D * 100) / 100),
        value=0.50,
        step=0.05,
    )
    n_steps = st.slider("Количество шагов по времени", min_value=10, max_value=300, value=80, step=10)

    if boundary == "sponge":
        max_pad = max(2, grid_n // 4)
        sponge_layers = st.slider(
            "Толщина слоя sponge N_pad (ячеек)",
            min_value=2,
            max_value=max_pad,
            value=min(8, max_pad),
            step=1,
        )
        sponge_gamma_dt = st.slider(
            "Затухание на границе (γ_max · Δt)",
            min_value=0.1,
            max_value=2.0,
            value=0.8,
            step=0.1,
        )
    else:
        sponge_layers = 0
        sponge_gamma_dt = 0.0

    st.header("3. Конституция L(F, G)")
    const_mode = st.radio(
        "Режим среды",
        options=["Linear limit (Stage 0–1)", "Nonlinear Born–Infeld (Stage 2–3)"],
        index=1 if scenario in ("Nonlinear standing wave", "3D Toroidal-poloidal vortex") else 0,
    )
    linear_limit = const_mode.startswith("Linear")

    eta = st.slider(
        "Параметр двулучепреломления η",
        min_value=0.0,
        max_value=2.0,
        value=1.0,
        step=0.05,
        help="η = 1 — полный классический BI (без двулучепреломления); η = 0 — скалярный BI.",
    )
    delta = st.select_slider(
        "Регуляризатор δ (защита S -> 0)",
        options=[1e-8, 1e-6, 1e-4, 1e-2],
        value=1e-6,
    )
    bg_beta = 0.0
    if not linear_limit and scenario == "Plane wave packet (1D-envelope)":
        bg_beta = st.slider(
            "Поперечный магнитный фон B_bg / (E_∞/c) вдоль X",
            min_value=0.0,
            max_value=0.5,
            value=0.0,
            step=0.05,
            help="Создаёт сильный фон для проверки двулучепреломления при 0° (|| B_bg) и 90° (⊥ B_bg).",
        )

    st.header("4. Параметры волны / вихря")
    amp_options = [1e-8, 1e-6, 1e-4, 0.05, 0.1, 0.2, 0.35, 0.5, 0.995]
    default_amp = (
        0.35
        if scenario == "3D Toroidal-poloidal vortex"
        else (0.1 if scenario == "Nonlinear standing wave" else 1e-6)
    )
    amp_ratio = st.select_slider(
        "Относительная амплитуда (E₀/E_∞ или cB₀/E_∞)",
        options=amp_options,
        value=default_amp,
    )

    if scenario == "3D Toroidal-poloidal vortex":
        vortex_radius_cells = st.slider(
            "Радиус ядра вихря R₀ (ячеек)", min_value=3.0, max_value=12.0, value=4.5, step=0.5
        )
        twist_kappa = st.slider(
            "Параметр зацепления (крутка κ)", min_value=0.0, max_value=1.0, value=0.5, step=0.1
        )
        vortex_mode = st.radio(
            "Тип 3D-вихря",
            options=["Mixed EM vortex (G ≠ 0)", "Pure magnetic vortex (D⁰ = 0)"],
            index=0,
        )
        wavelength_cells = 12
        waist_cells = int(np.ceil(vortex_radius_cells))
        pol_deg = 0
        if boundary == "sponge":
            min_clearance = int(np.ceil(3.0 * vortex_radius_cells)) + sponge_layers
            half_grid = grid_n // 2
            if half_grid < min_clearance:
                st.warning(
                    f"Зазор от центра ({half_grid} яч.) меньше рекомендуемого "
                    f"3·R₀ + N_pad = {min_clearance} яч."
                )
    elif scenario in ("Linear plane wave", "Nonlinear standing wave"):
        valid_wavelengths = [w for w in [8, 12, 16, 32] if grid_n % w == 0]
        wavelength_cells = st.selectbox(
            "Длина волны λ (в ячейках Δz)",
            options=valid_wavelengths,
            index=len(valid_wavelengths) - 1 if len(valid_wavelengths) == 1 else 1,
        )
        waist_cells = wavelength_cells
        vortex_radius_cells = 4.5
        twist_kappa = 0.5
        vortex_mode = "Mixed EM vortex (G ≠ 0)"
        pol_deg = st.slider("Угол поляризации (градусы)", min_value=0, max_value=90, value=0, step=15)
    else:
        wavelength_cells = st.selectbox(
            "Несущая длина волны λ (ячеек)", options=[8, 10, 12, 16, 24], index=2
        )
        waist_cells = st.slider(
            "Полуширина пакета w₀ (ячеек)", min_value=3, max_value=20, value=6, step=1
        )
        vortex_radius_cells = 4.5
        twist_kappa = 0.5
        vortex_mode = "Mixed EM vortex (G ≠ 0)"
        if boundary == "sponge":
            min_clearance = 3 * waist_cells + sponge_layers
            half_grid = grid_n // 2
            if half_grid < min_clearance:
                st.warning(
                    f"Зазор от центра ({half_grid} яч.) меньше рекомендуемого "
                    f"3·w₀ + N_pad = {min_clearance} яч. (хвост пакета касается слоя на старте)."
                )
        pol_deg = st.slider("Угол поляризации (градусы)", min_value=0, max_value=90, value=0, step=15)

    run_clicked = st.button("▶ Run simulation", type="primary", use_container_width=True)


# --- Запуск расчёта ТОЛЬКО по нажатию кнопки ---
if run_clicked:
    grid = YeeGrid3D(
        nx=grid_n,
        ny=grid_n,
        nz=grid_n,
        box_size_fm=box_size_fm,
        cfl=cfl,
        boundary=boundary,
        sponge_layers=sponge_layers,
        sponge_gamma_dt=sponge_gamma_dt,
    )
    const = BornInfeldConstitutive(eta=eta, delta=delta, linear_limit=linear_limit)

    pol_rad = np.deg2rad(pol_deg)
    waist_fm = waist_cells * grid.dx_fm
    bg_B_vec = (bg_beta * E_INF / C_LIGHT, 0.0, 0.0) if bg_beta > 0.0 else None

    if scenario == "Linear plane wave":
        wave_info = init_plane_wave(
            grid=grid,
            amplitude_ratio=amp_ratio,
            direction="z",
            polarization_angle=pol_rad,
            wavelength_cells=wavelength_cells,
        )
    elif scenario == "Nonlinear standing wave":
        wave_info = init_standing_wave(
            grid=grid,
            amplitude_ratio=amp_ratio,
            polarization_angle=pol_rad,
            wavelength_cells=wavelength_cells,
        )
    elif scenario == "Plane wave packet (1D-envelope)":
        wave_info = init_plane_pulse(
            grid=grid,
            amplitude_ratio=amp_ratio,
            waist_z_fm=waist_fm,
            polarization_angle=pol_rad,
            wavelength_cells=wavelength_cells,
            background_B_T=bg_B_vec,
        )
     elif scenario == "3D Toroidal-poloidal vortex":
        wave_info = init_toroidal_vortex(
            grid=grid,
            constitutive=const,
            amplitude_ratio=amp_ratio,
            radius_fm=vortex_radius_cells * grid.dx_fm,
            twist_kappa=twist_kappa,
            include_electric=vortex_mode.startswith("Mixed"),
        )
    else:
        wave_info = init_gaussian_packet(
            grid=grid,
            amplitude_ratio=amp_ratio,
            waist_fm=waist_fm,
            polarization_angle=pol_rad,
            wavelength_cells=wavelength_cells,
        )

    solver = FDTDMaxwellSolver(grid=grid, constitutive=const, boundary=boundary)

    energy_0 = interior_energy(grid, const)
    energy_history: list[float] = [energy_0]
    r_eff_0 = effective_core_radius(grid, const)
    r_eff_history: list[float] = [r_eff_0]

    helicity_0 = (
        magnetic_helicity_from_potential(grid, *wave_info["A_edges"])
        if "A_edges" in wave_info
        else 0.0
    )

    ix, iy = grid.nx // 2, grid.ny // 2
    cos_a = float(np.cos(pol_rad))
    sin_a = float(np.sin(pol_rad))
    proj_history: list[np.ndarray] = [
        cos_a * grid.Ex[ix, iy, :].copy() + sin_a * grid.Ey[ix, iy, :].copy()
    ]

    is_packet = scenario in ("Plane wave packet (1D-envelope)", "3D Gaussian wave packet")
    z_cm_0, edge_frac_0 = packet_energy_center_z(grid, const, background_B_T=bg_B_vec)
    z_cm_history: list[float] = [z_cm_0]
    tracking_cm = True

    progress_bar = st.progress(0, text="Выполняется 3D FDTD расчёт...")

    def _on_progress(step: int, total: int) -> None:
        global tracking_cm
        proj_history.append(
            cos_a * grid.Ex[ix, iy, :].copy() + sin_a * grid.Ey[ix, iy, :].copy()
        )
        en_now = interior_energy(grid, const)
        energy_history.append(en_now)
        r_eff_history.append(effective_core_radius(grid, const))

        # Отслеживаем центр масс строго до касания фронтом границы interior_slice
        if tracking_cm and is_packet:
            z_cm_now, edge_frac = packet_energy_center_z(grid, const, background_B_T=bg_B_vec)
            if edge_frac < 0.01:
                z_cm_history.append(z_cm_now)
            else:
                tracking_cm = False

        if step % max(1, total // 20) == 0 or step == total:
            progress_bar.progress(step / total, text=f"Шаг {step} / {total}")

    solver.run(n_steps=n_steps, progress_callback=_on_progress)
    progress_bar.empty()

    energy_end = energy_history[-1]
    divB_end, divD_end = max_divergences(grid)
    extrema_end = field_extrema_in_interior(grid, const)

    if scenario == "Linear plane wave":
        v_meas = measure_phase_velocity(
            proj_history, dz=grid.dz, dt=grid.dt, wavelength_cells=wavelength_cells
        )
        speed_label = "Фазовая скорость v / c"
    elif scenario == "Nonlinear standing wave":
        try:
            omega_meas = measure_standing_wave_frequency(
                proj_history, dt=grid.dt, wavelength_cells=wavelength_cells
            )
            v_meas = C_LIGHT * (omega_meas / wave_info["omega"])
        except ValueError:
            v_meas = float("nan")
        speed_label = "Относит. частота ω / ω_lin"
    elif scenario == "3D Toroidal-poloidal vortex":
        v_meas = float("nan")
        speed_label = "Радиус ядра R_eff (фм)"
    else:
        if len(z_cm_history) >= 2:
            v_meas = measure_packet_group_velocity(z_cm_history, dt=grid.dt)
        else:
            v_meas = float("nan")
        speed_label = "Групповая скорость v_g / c"



    st.session_state["stage0_result"] = {
        "scenario": scenario,
        "boundary": boundary,
        "sponge_layers": sponge_layers,
        "grid_n": grid_n,
        "box_size_fm": box_size_fm,
        "dx_fm": grid.dx_fm,
        "dt": grid.dt,
        "n_steps": n_steps,
        "eta": eta,
        "pol_deg": pol_deg,
        "E0": wave_info["E0"],
        "speed_label": speed_label,
        "v_ratio": v_meas / C_LIGHT if np.isfinite(v_meas) else float("nan"),
        "energy_0": energy_0,
        "energy_end": energy_end,
        "energy_ratio": energy_end / max(energy_0, 1e-300),
        "energy_drift": abs(energy_end - energy_0) / max(energy_0, 1e-300),
        "energy_history": energy_history,
        "r_eff_0": r_eff_0,
        "r_eff_end": r_eff_history[-1],
        "r_eff_history": r_eff_history,
        "helicity_0": helicity_0,
        "extrema_end": extrema_end,
        "divB_end": divB_end,
        "divD_end": divD_end,
        "Ex": grid.Ex.copy(),
        "Ey": grid.Ey.copy(),
        "Bx": (grid.Bx - bg_B_vec[0]).copy() if bg_B_vec is not None else grid.Bx.copy(),
        "By": (grid.By - bg_B_vec[1]).copy() if bg_B_vec is not None else grid.By.copy(),
        "Ez": grid.Ez.copy(),
        "Bz": (grid.Bz - bg_B_vec[2]).copy() if bg_B_vec is not None else grid.Bz.copy(),
        "warnings": check_grid_resolution_warnings(grid),
    }


# --- Отображение результатов из session_state ---
if "stage0_result" not in st.session_state:
    st.info("Настройте параметры в боковой панели и нажмите **▶ Run simulation** для запуска.")
else:
    res = st.session_state["stage0_result"]

    for w in res["warnings"]:
        st.warning(w)

    m1, m2, m3, m4 = st.columns(4)
    if res["scenario"] == "3D Toroidal-poloidal vortex":
        r0_v = res.get("r_eff_0", 0.0)
        r1_v = res.get("r_eff_end", 0.0)
        m1.metric(
            "Радиус ядра R_eff (фм)",
            f"{r1_v:.2f}",
            delta=f"{r1_v - r0_v:+.2f} фм (старт {r0_v:.2f})",
        )
    elif np.isfinite(res["v_ratio"]):
        m1.metric(
            res["speed_label"],
            f"{res['v_ratio']:.5f}",
            delta=f"{(res['v_ratio'] - 1.0)*100:+.2f}%",
        )
    else:
        m1.metric(res["speed_label"], "н/д (мало шагов до стенки)")

    if res["boundary"] == "periodic":
        en_label = (
            "Осцилляция энергии |ΔE|/E₀"
            if res["scenario"] == "Nonlinear standing wave"
            else "Дрейф энергии |ΔE|/E₀"
        )
        m2.metric(en_label, f"{res['energy_drift']:.2e}")
    else:
        m2.metric("Остаток энергии E_int / E₀", f"{res['energy_ratio']*100:.3f}%")


    m3.metric("max |∇ · B| в interior (Тл/м)", f"{res['divB_end']:.2e}")
    m4.metric("max |∇ · D| в interior (Кл/м³)", f"{res['divD_end']:.2e}")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1D Профиль по оси z",
            "2D Срез (плоскость XZ)",
            "3D Изоповерхности поля",
            "Энергия во времени",
        ]
    )

    N = res["grid_n"]
    z_coords_fm = np.arange(N) * res["dx_fm"]
    mid = N // 2
    pad = res["sponge_layers"]

    with tab1:
        e_scale_1d = res["E0"] if res["E0"] > 0.0 else E_INF
        fig_1d = go.Figure()
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=res["Ex"][mid, mid, :] / e_scale_1d,
                mode="lines+markers",
                name="Ex / E₀",
            )
        )
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=res["Ey"][mid, mid, :] / e_scale_1d,
                mode="lines+markers",
                name="Ey / E₀",
            )
        )
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=(res["By"][mid, mid, :] * C_LIGHT) / e_scale_1d,
                mode="lines",
                line=dict(dash="dash"),
                name="c·By / E₀",
            )
        )
        fig_1d.add_trace(
            go.Scatter(
                x=z_coords_fm,
                y=(res["Bx"][mid, mid, :] * C_LIGHT) / e_scale_1d,
                mode="lines",
                line=dict(dash="dot"),
                name="c·Bx / E₀",
            )
        )
        if pad > 0:
            fig_1d.add_vline(x=pad * res["dx_fm"], line_dash="dash", line_color="gray")
            fig_1d.add_vline(x=(N - pad) * res["dx_fm"], line_dash="dash", line_color="gray")

        fig_1d.update_layout(
            title=f"{res['scenario']}: профиль вдоль оси z после {res['n_steps']} шагов",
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
            normalize_2d = st.checkbox("Нормировать на амплитуду (E₀ или B₀)", value=False)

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
        if pad > 0:
            p0 = pad * res["dx_fm"]
            p1 = (N - pad - 1) * res["dx_fm"]
            fig_2d.add_shape(
                type="rect",
                x0=p0,
                y0=p0,
                x1=p1,
                y1=p1,
                line=dict(color="black", width=1.5, dash="dash"),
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
        Ez_arr = res["Ez"] if "Ez" in res else np.zeros_like(res["Ex"])
        e_scale_3d = res["E0"] if res["E0"] > 0.0 else E_INF
        E_mag = np.sqrt(res["Ex"] ** 2 + res["Ey"] ** 2 + Ez_arr ** 2) / e_scale_3d
        E_sub = E_mag[::stride, ::stride, ::stride]
        v_max = float(np.max(E_sub))

        col_3d_1, col_3d_2 = st.columns([2, 1])
        with col_3d_1:
            st.caption(
                f"3D-визуализация |E| / E₀ (stride = {stride}). "
                f"Текущий максимум на сетке рендера: **{v_max:.3e}**."
            )
        with col_3d_2:
            iso_rel_min = st.slider(
                "Нижний порог изоповерхности (доля от текущего max)",
                min_value=0.10,
                max_value=0.80,
                value=0.30,
                step=0.05,
            )

        coords_sub = z_coords_fm[::stride]
        X_g, Y_g, Z_g = np.meshgrid(coords_sub, coords_sub, coords_sub, indexing="ij")

        fig_3d = go.Figure()
        if v_max > 0.0:
            fig_3d.add_trace(
                go.Isosurface(
                    x=X_g.flatten(),
                    y=Y_g.flatten(),
                    z=Z_g.flatten(),
                    value=E_sub.flatten(),
                    isomin=iso_rel_min * v_max,
                    isomax=0.90 * v_max,
                    surface_count=3,
                    opacity=0.6,
                    colorscale="Viridis",
                    colorbar=dict(title="|E| / E₀"),
                )
            )
        else:
            st.warning("Поле в боксе тождественно равно нулю — изоповерхности не построены.")

        if pad > 0:
            p0 = pad * res["dx_fm"]
            p1 = (N - pad - 1) * res["dx_fm"]
            edges = [
                ([p0, p1], [p0, p0], [p0, p0]), ([p0, p1], [p1, p1], [p0, p0]),
                ([p0, p1], [p0, p0], [p1, p1]), ([p0, p1], [p1, p1], [p1, p1]),
                ([p0, p0], [p0, p1], [p0, p0]), ([p1, p1], [p0, p1], [p0, p0]),
                ([p0, p0], [p0, p1], [p1, p1]), ([p1, p1], [p0, p1], [p1, p1]),
                ([p0, p0], [p0, p0], [p0, p1]), ([p1, p1], [p0, p0], [p0, p1]),
                ([p0, p0], [p1, p1], [p0, p1]), ([p1, p1], [p1, p1], [p0, p1]),
            ]
            bx, by, bz = [], [], []
            for ex, ey, ez in edges:
                bx.extend([ex[0], ex[1], None])
                by.extend([ey[0], ey[1], None])
                bz.extend([ez[0], ez[1], None])
            fig_3d.add_trace(
                go.Scatter3d(
                    x=bx,
                    y=by,
                    z=bz,
                    mode="lines",
                    line=dict(color="gray", width=2, dash="dash"),
                    name="Граница interior",
                    showlegend=True,
                )
            )

        L_fm = float(res["box_size_fm"])
        fig_3d.update_layout(
            title="Изоповерхности |E| / E₀ в 3D-боксе",
            scene=dict(
                xaxis=dict(title="x (фм)", range=[0.0, L_fm]),
                yaxis=dict(title="y (фм)", range=[0.0, L_fm]),
                zaxis=dict(title="z (фм)", range=[0.0, L_fm]),
                aspectmode="cube",
            ),
            height=540,
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with tab4:
        if "extrema_end" in res:
            ext = res["extrema_end"]
            st.caption(
                f"Экстремумы в interior на финальном шаге: "
                f"**max |E|/E_∞ = {ext['max_E_ratio']:.4f}**, "
                f"**max (c|B|)/E_∞ = {ext['max_cB_ratio']:.4f}**, "
                f"**min S = {ext['min_S']:.4f}**, **max S = {ext['max_S']:.4f}**, "
                f"начальная спиральность **H_m(0) = {res.get('helicity_0', 0.0):.3e} Тл²·м⁴**."
            )

        steps_axis = np.arange(len(res["energy_history"]))
        en_norm = np.array(res["energy_history"]) / max(res["energy_0"], 1e-300)
        fig_en = go.Figure(
            data=go.Scatter(
                x=steps_axis,
                y=en_norm,
                mode="lines",
                name="E_int(t) / E_int(0)",
            )
        )
        fig_en.update_layout(
            title="Динамика энергии во внутренней рабочей области (interior)",
            xaxis_title="Шаг времени",
            yaxis_title="Относительная энергия E_int(t) / E_int(0)",
            height=360,
        )
        st.plotly_chart(fig_en, use_container_width=True)

        if "r_eff_history" in res:
            fig_r = go.Figure(
                data=go.Scatter(
                    x=steps_axis,
                    y=res["r_eff_history"],
                    mode="lines",
                    line=dict(color="darkorange"),
                    name="R_eff(t) (фм)",
                )
            )
            fig_r.update_layout(
                title="Эволюция эффективного радиуса ядра R_eff(t) в interior",
                xaxis_title="Шаг времени",
                yaxis_title="Радиус R_eff (фм)",
                height=340,
            )
            st.plotly_chart(fig_r, use_container_width=True)

