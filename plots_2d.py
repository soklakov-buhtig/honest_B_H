"""
Модуль 1D- и 2D-графиков Plotly для веб-интерфейса honest_B_H:
- 1D-профиль компонент поля вдоль оси z (build_1d_profile_figure);
- 2D-срез поля в плоскости XZ (build_2d_slice_figure);
- динамика энергии во времени (build_energy_history_figure);
- эволюция эффективного радиуса ядра R_eff(t) (build_radius_history_figure);
- эволюция связанного поляризационного потока q_eff(R_k, t)/Q₀ (build_charge_history_figure);
- качественный индикатор инварианта зацепления Q_H(t) (build_hopf_history_figure).
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from constants import C_LIGHT, E_INF


def build_1d_profile_figure(res: dict[str, object]) -> go.Figure:
    """Строит 1D-профиль компонент Ex, Ey, c·By, c·Bx вдоль оси z."""
    N = int(res["grid_n"])
    dx_fm = float(res["dx_fm"])
    z_coords_fm = np.arange(N) * dx_fm
    mid = N // 2
    pad = int(res["sponge_layers"])
    e0 = float(res["E0"])
    e_scale_1d = e0 if e0 > 0.0 else E_INF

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
        fig_1d.add_vline(x=pad * dx_fm, line_dash="dash", line_color="gray")
        fig_1d.add_vline(x=(N - pad) * dx_fm, line_dash="dash", line_color="gray")

    fig_1d.update_layout(
        title=f"{res['scenario']}: профиль вдоль оси z после {res['n_steps']} шагов",
        xaxis_title="z (фм)",
        yaxis_title="Нормированная амплитуда",
        height=420,
    )
    return fig_1d


def build_2d_slice_figure(
    res: dict[str, object],
    field_choice: str,
    normalize_2d: bool = False,
) -> go.Figure:
    """Строит тепловую карту 2D-среза выбранной компоненты поля в плоскости XZ."""
    N = int(res["grid_n"])
    dx_fm = float(res["dx_fm"])
    z_coords_fm = np.arange(N) * dx_fm
    mid = N // 2
    pad = int(res["sponge_layers"])
    e0 = float(res["E0"])

    raw_slice = res[field_choice][:, mid, :].T
    if normalize_2d:
        scale = e0 if field_choice.startswith("E") else (e0 / C_LIGHT)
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
        p0 = pad * dx_fm
        p1 = (N - pad - 1) * dx_fm
        fig_2d.add_shape(
            type="rect",
            x0=p0,
            y0=p0,
            x1=p1,
            y1=p1,
            line=dict(color="black", width=1.5, dash="dash"),
        )
    fig_2d.update_layout(
        title=f"Срез {field_choice} в плоскости XZ (y = {mid * dx_fm:.1f} фм)",
        xaxis_title="x (фм)",
        yaxis_title="z (фм)",
        height=460,
    )
    return fig_2d


def build_energy_history_figure(res: dict[str, object]) -> go.Figure:
    """Строит кривую относительной энергии E_int(t) / E_int(0)."""
    steps_axis = np.arange(len(res["energy_history"]))
    trace_mode = "lines+markers" if len(steps_axis) <= 15 else "lines"
    en_norm = np.array(res["energy_history"]) / max(float(res["energy_0"]), 1e-300)

    fig_en = go.Figure(
        data=go.Scatter(
            x=steps_axis,
            y=en_norm,
            mode=trace_mode,
            name="E_int(t) / E_int(0)",
        )
    )
    fig_en.update_layout(
        title="Динамика энергии во внутренней рабочей области (interior)",
        xaxis_title="Шаг времени",
        yaxis_title="Относительная энергия E_int(t) / E_int(0)",
        height=360,
    )
    return fig_en


def build_radius_history_figure(res: dict[str, object]) -> go.Figure:
    """Строит кривую эффективного радиуса ядра R_eff(t) в interior."""
    steps_axis = np.arange(len(res["r_eff_history"]))
    trace_mode = "lines+markers" if len(steps_axis) <= 15 else "lines"

    fig_r = go.Figure(
        data=go.Scatter(
            x=steps_axis,
            y=res["r_eff_history"],
            mode=trace_mode,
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
    return fig_r


def build_charge_history_figure(res: dict[str, object]) -> go.Figure:
    """Строит 5 кривых связанного поляризационного потока q_eff(R_k, t) / Q₀."""
    steps_axis = np.arange(len(res["charge_history"]))
    trace_mode = "lines+markers" if len(steps_axis) <= 15 else "lines"
    ch_arr = np.array(res["charge_history"], dtype=np.float64)

    fig_q = go.Figure()
    for r_idx, r_val in enumerate(res["charge_radii_fm"]):
        fig_q.add_trace(
            go.Scatter(
                x=steps_axis,
                y=ch_arr[:, r_idx],
                mode=trace_mode,
                name=f"R = {r_val:.2f} фм",
            )
        )
    fig_q.update_layout(
        title="Эволюция связанного поляризационного заряда q_eff(R_k, t) / Q₀ (при ∇·D = 0)",
        xaxis_title="Шаг времени",
        yaxis_title="Нормированный поток q_eff / Q₀",
        height=360,
    )
    return fig_q


def build_hopf_history_figure(res: dict[str, object]) -> go.Figure:
    """Строит кривую качественного индикатора инварианта зацепления Q_H(t)."""
    steps_axis = np.arange(len(res["hopf_history"]))
    trace_mode = "lines+markers" if len(steps_axis) <= 15 else "lines"

    fig_h = go.Figure(
        data=go.Scatter(
            x=steps_axis,
            y=res["hopf_history"],
            mode=trace_mode,
            line=dict(color="teal"),
            name="Q_H(t) (индикатор Хопфа)",
        )
    )
    fig_h.update_layout(
        title="Качественный индикатор инварианта зацепления Q_H(t) = H_m(t) / Φ_B(t)²",
        xaxis_title="Шаг времени",
        yaxis_title="Индикатор Q_H(t)",
        height=320,
    )
    return fig_h
