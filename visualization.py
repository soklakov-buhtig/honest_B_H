"""
Модуль 3D-визуализации полей электромагнитных конфигураций (Stage 4).
Реализует три интерактивных режима на базе Plotly:
1. 3D-ленты напряжённости («ядро + корона»): ширина ~ |B|, толщина ~ |H|,
   ориентация сечения по реальному поперечному полю, цвет — плотность энергии u,
   ползунок концентрации стартов gamma in [0, 2] и тройные 3D-кресты центров масс.
2. Гладкие изоповерхности плотности энергии (go.Isosurface).
3. Облако точек плотности энергии (go.Scatter3d markers).
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from constants import MU0


def _smooth_3d_binomial(arr: np.ndarray) -> np.ndarray:
    """Лёгкое 3D-сглаживание ядром [1, 2, 1] / 4 по осям на чистом NumPy (без SciPy)."""
    out = arr.astype(np.float64, copy=True)
    for axis in range(3):
        if out.shape[axis] < 3:
            continue
        pad_width = [(0, 0), (0, 0), (0, 0)]
        pad_width[axis] = (1, 1)
        padded = np.pad(out, pad_width, mode="edge")
        sl_prev = [slice(None)] * 3
        sl_curr = [slice(None)] * 3
        sl_next = [slice(None)] * 3
        sl_prev[axis] = slice(0, -2)
        sl_curr[axis] = slice(1, -1)
        sl_next[axis] = slice(2, None)
        out = 0.25 * padded[tuple(sl_prev)] + 0.5 * padded[tuple(sl_curr)] + 0.25 * padded[tuple(sl_next)]
    return out


def find_energy_centers_fm(
    u_3d: np.ndarray,
    dx_fm: float,
    rel_threshold: float = 0.25,
    max_centers: int = 4,
) -> list[tuple[float, float, float, float]]:
    """
    Находит главный центр масс энергии и до max_centers локальных сгустков (в фм)
    для областей с плотностью u >= rel_threshold * u_max.
    Возвращает список кортежей (x_fm, y_fm, z_fm, energy_share).
    """
    nx, ny, nz = u_3d.shape
    u_max = float(np.max(u_3d))
    total_u = float(np.sum(u_3d))
    if u_max <= 0.0 or total_u <= 0.0:
        return [(0.5 * nx * dx_fm, 0.5 * ny * dx_fm, 0.5 * nz * dx_fm, 1.0)]

    x_c = (np.arange(nx, dtype=np.float64) + 0.5) * dx_fm
    y_c = (np.arange(ny, dtype=np.float64) + 0.5) * dx_fm
    z_c = (np.arange(nz, dtype=np.float64) + 0.5) * dx_fm

    # Основной центр масс всего распределения
    cx_all = float(np.sum(u_3d * x_c[:, None, None]) / total_u)
    cy_all = float(np.sum(u_3d * y_c[None, :, None]) / total_u)
    cz_all = float(np.sum(u_3d * z_c[None, None, :]) / total_u)
    centers: list[tuple[float, float, float, float]] = [(cx_all, cy_all, cz_all, 1.0)]

    # Поиск дополнительных локальных максимумов (если сгусток распался на фрагменты)
    work = np.where(u_3d >= rel_threshold * u_max, u_3d, 0.0)
    excl_radius = max(3, int(round(0.12 * nx)))
    Xg, Yg, Zg = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")

    for _ in range(max_centers):
        pk_val = float(np.max(work))
        if pk_val < rel_threshold * u_max:
            break
        ix, iy, iz = np.unravel_index(int(np.argmax(work)), work.shape)
        dist2 = (Xg - ix) ** 2 + (Yg - iy) ** 2 + (Zg - iz) ** 2
        patch = np.where(dist2 <= excl_radius ** 2, work, 0.0)
        p_sum = float(np.sum(patch))
        if p_sum > 0.05 * total_u:
            px = float(np.sum(patch * x_c[:, None, None]) / p_sum)
            py = float(np.sum(patch * y_c[None, :, None]) / p_sum)
            pz = float(np.sum(patch * z_c[None, None, :]) / p_sum)
            # Добавляем фрагмент, если он удалён от общего центра масс > 2 ячеек
            if np.hypot(np.hypot(px - cx_all, py - cy_all), pz - cz_all) > 2.0 * dx_fm:
                centers.append((px, py, pz, p_sum / total_u))
        work = np.where(dist2 <= excl_radius ** 2, 0.0, work)

    return centers[:max_centers]


def _add_triple_cross_traces(
    fig: go.Figure,
    center_fm: tuple[float, float, float],
    arm_fm: float,
    color: str,
    dash: str | None,
    name: str,
) -> None:
    """Добавляет в сцену Plotly тройной ортогональный 3D-крест в точке center_fm."""
    cx, cy, cz = center_fm
    line_style: dict[str, object] = {"color": color, "width": 4 if dash is None else 3}
    if dash is not None:
        line_style["dash"] = dash

    axes = [
        ([cx - arm_fm, cx + arm_fm], [cy, cy], [cz, cz]),
        ([cx, cx], [cy - arm_fm, cy + arm_fm], [cz, cz]),
        ([cx, cx], [cy, cy], [cz - arm_fm, cz + arm_fm]),
    ]
    for idx, (xs, ys, zs) in enumerate(axes):
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line=line_style,
                name=name,
                legendgroup=name,
                showlegend=(idx == 0),
                hoverinfo="name+x+y+z",
            )
        )


def _trilinear_sample(field: np.ndarray, pts_idx: np.ndarray) -> np.ndarray:
    """
    Быстрая трилинейная интерполяция 3D-массива field (nx, ny, nz)
    в точках pts_idx формы (M, 3) в единицах индексов ячеек [0, N-1].
    """
    nx, ny, nz = field.shape
    x = np.clip(pts_idx[:, 0], 0.0, nx - 1.000001)
    y = np.clip(pts_idx[:, 1], 0.0, ny - 1.000001)
    z = np.clip(pts_idx[:, 2], 0.0, nz - 1.000001)

    i0 = np.floor(x).astype(np.int32)
    j0 = np.floor(y).astype(np.int32)
    k0 = np.floor(z).astype(np.int32)

    tx = x - i0
    ty = y - j0
    tz = z - k0

    i1 = i0 + 1
    j1 = j0 + 1
    k1 = k0 + 1

    c000 = field[i0, j0, k0]
    c100 = field[i1, j0, k0]
    c010 = field[i0, j1, k0]
    c110 = field[i1, j1, k0]
    c001 = field[i0, j0, k1]
    c101 = field[i1, j0, k1]
    c011 = field[i0, j1, k1]
    c111 = field[i1, j1, k1]

    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx

    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty

    return c0 * (1.0 - tz) + c1 * tz


def build_ribbons_figure(
    u_3d: np.ndarray,
    Bx_3d: np.ndarray,
    By_3d: np.ndarray,
    Bz_3d: np.ndarray,
    Ex_3d: np.ndarray,
    Ey_3d: np.ndarray,
    Ez_3d: np.ndarray,
    dx_fm: float,
    Hx_3d: np.ndarray | None = None,
    Hy_3d: np.ndarray | None = None,
    Hz_3d: np.ndarray | None = None,
    Dx_3d: np.ndarray | None = None,
    Dy_3d: np.ndarray | None = None,
    Dz_3d: np.ndarray | None = None,
    trace_field: str = "B",
    n_ribbons: int = 60,
    n_steps_rk2: int = 100,
    seed_threshold_rel: float = 0.01,
    vmax_rel: float = 0.55,
    concentration_gamma: float = 1.0,
    width_scale: float = 1.0,
    show_crosses: bool = True,
    initial_center_fm: tuple[float, float, float] | None = None,
) -> go.Figure:
    """
    Единый 3D-рендер «ядро + корона» на базе 3D-лент (go.Mesh3d) с поддержкой
    трассировки вдоль B, E, H, D, а также одновременных пар 'B + E' и 'H + D'.
    """
    from constants import EPS0

    nx, ny, nz = u_3d.shape
    u_max = float(np.max(u_3d))
    fig = go.Figure()

    if u_max <= 0.0:
        fig.update_layout(title="Нулевая плотность энергии в объёме", height=620)
        return fig

    if Hx_3d is None or Hy_3d is None or Hz_3d is None:
        Hx_3d = Bx_3d / MU0
        Hy_3d = By_3d / MU0
        Hz_3d = Bz_3d / MU0

    if Dx_3d is None or Dy_3d is None or Dz_3d is None:
        Dx_3d = Ex_3d * EPS0
        Dy_3d = Ey_3d * EPS0
        Dz_3d = Ez_3d * EPS0

    u_norm = np.clip(u_3d / u_max, 0.0, 1.0)

    def _norm_mag(fx: np.ndarray, fy: np.ndarray, fz: np.ndarray) -> np.ndarray:
        mag = np.sqrt(fx * fx + fy * fy + fz * fz)
        m_max = max(float(np.max(mag)), 1e-300)
        return mag / m_max

    field_catalog: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        "B": ((Bx_3d, By_3d, Bz_3d), _norm_mag(Bx_3d, By_3d, Bz_3d), _norm_mag(Hx_3d, Hy_3d, Hz_3d), (Ex_3d, Ey_3d, Ez_3d)),
        "H": ((Hx_3d, Hy_3d, Hz_3d), _norm_mag(Hx_3d, Hy_3d, Hz_3d), _norm_mag(Bx_3d, By_3d, Bz_3d), (Dx_3d, Dy_3d, Dz_3d)),
        "E": ((Ex_3d, Ey_3d, Ez_3d), _norm_mag(Ex_3d, Ey_3d, Ez_3d), _norm_mag(Dx_3d, Dy_3d, Dz_3d), (Bx_3d, By_3d, Bz_3d)),
        "D": ((Dx_3d, Dy_3d, Dz_3d), _norm_mag(Dx_3d, Dy_3d, Dz_3d), _norm_mag(Ex_3d, Ey_3d, Ez_3d), (Hx_3d, Hy_3d, Hz_3d)),
    }

    pad_margin = 2
    valid_mask = np.zeros_like(u_norm, dtype=bool)
    valid_mask[
        pad_margin : max(pad_margin + 1, nx - pad_margin),
        pad_margin : max(pad_margin + 1, ny - pad_margin),
        pad_margin : max(pad_margin + 1, nz - pad_margin),
    ] = True
    valid_mask &= u_norm >= float(seed_threshold_rel)

    cand_indices = np.argwhere(valid_mask)
    if len(cand_indices) == 0:
        cand_indices = np.argwhere(u_norm >= 0.0)

    u_cand = u_norm[cand_indices[:, 0], cand_indices[:, 1], cand_indices[:, 2]]
    weights = np.power(u_cand + 1e-4, float(concentration_gamma))
    w_sum = float(np.sum(weights))
    probs = weights / w_sum if w_sum > 0.0 else None

    is_pair = "+" in trace_field
    effective_ribbons = max(15, int(n_ribbons) // 2) if is_pair else int(n_ribbons)

    rng = np.random.default_rng(42)
    n_pick = min(effective_ribbons, len(cand_indices))
    chosen_rows = rng.choice(len(cand_indices), size=n_pick, replace=False, p=probs)
    seeds = cand_indices[chosen_rows].astype(np.float64) + rng.uniform(-0.25, 0.25, size=(n_pick, 3))

    ds_cells = 0.45
    half_steps = max(4, int(n_steps_rk2) // 2)
    base_half_w = 0.65 * dx_fm * float(width_scale) * (0.85 if is_pair else 1.0)
    base_half_t = 0.24 * dx_fm * float(width_scale) * (0.85 if is_pair else 1.0)
    def _add_ribbon_bundle(
        field_key: str,
        colorscale_name: str,
        show_colorbar: bool,
        cbar_x: float,
    ) -> None:
        (fx, fy, fz), w_norm_3d, t_norm_3d, (ox, oy, oz) = field_catalog[field_key]
        fx_s = _smooth_3d_binomial(fx)
        fy_s = _smooth_3d_binomial(fy)
        fz_s = _smooth_3d_binomial(fz)

        def _trace_dir(start_pts: np.ndarray, sign: float) -> list[np.ndarray]:
            pts = start_pts.copy()
            traj = [pts.copy()]
            for _ in range(half_steps):
                vx1 = _trilinear_sample(fx_s, pts)
                vy1 = _trilinear_sample(fy_s, pts)
                vz1 = _trilinear_sample(fz_s, pts)
                vn1 = np.sqrt(vx1 * vx1 + vy1 * vy1 + vz1 * vz1) + 1e-300
                k1 = sign * np.stack([vx1 / vn1, vy1 / vn1, vz1 / vn1], axis=1)

                mid = pts + 0.5 * ds_cells * k1
                vx2 = _trilinear_sample(fx_s, mid)
                vy2 = _trilinear_sample(fy_s, mid)
                vz2 = _trilinear_sample(fz_s, mid)
                vn2 = np.sqrt(vx2 * vx2 + vy2 * vy2 + vz2 * vz2) + 1e-300
                k2 = sign * np.stack([vx2 / vn2, vy2 / vn2, vz2 / vn2], axis=1)

                pts = pts + ds_cells * k2
                traj.append(pts.copy())
            return traj

        traj_fwd = _trace_dir(seeds, +1.0)
        traj_bwd = _trace_dir(seeds, -1.0)
        full_traj = np.array(traj_bwd[::-1][:-1] + traj_fwd, dtype=np.float64)

        all_x: list[float] = []
        all_y: list[float] = []
        all_z: list[float] = []
        all_intensity: list[float] = []
        tri_i: list[int] = []
        tri_j: list[int] = []
        tri_k: list[int] = []

        for r_idx in range(n_pick):
            line_idx = full_traj[:, r_idx, :]
            in_box = (
                (line_idx[:, 0] >= 0.5) & (line_idx[:, 0] <= nx - 1.5)
                & (line_idx[:, 1] >= 0.5) & (line_idx[:, 1] <= ny - 1.5)
                & (line_idx[:, 2] >= 0.5) & (line_idx[:, 2] <= nz - 1.5)
            )
            valid_pts = line_idx[in_box]
            if len(valid_pts) < 4:
                continue

            u_line = _trilinear_sample(u_norm, valid_pts)
            w_line = _trilinear_sample(w_norm_3d, valid_pts)
            t_line = _trilinear_sample(t_norm_3d, valid_pts)
            ox_line = _trilinear_sample(ox, valid_pts)
            oy_line = _trilinear_sample(oy, valid_pts)
            oz_line = _trilinear_sample(oz, valid_pts)

            pts_fm = (valid_pts + 0.5) * dx_fm
            tangents = np.gradient(pts_fm, axis=0)
            t_norm = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-300
            t_hat = tangents / t_norm

            O_vec = np.stack([ox_line, oy_line, oz_line], axis=1)
            O_dot_t = np.sum(O_vec * t_hat, axis=1, keepdims=True)
            O_perp = O_vec - O_dot_t * t_hat
            op_norm = np.linalg.norm(O_perp, axis=1, keepdims=True)

            ref_up = np.zeros_like(t_hat)
            ref_up[:, 2] = 1.0
            alt_up = np.zeros_like(t_hat)
            alt_up[:, 0] = 1.0
            use_alt = np.abs(t_hat[:, 2:3]) > 0.9
            ref_vec = np.where(use_alt, alt_up, ref_up)
            geom_n = np.cross(t_hat, ref_vec)
            geom_n /= np.linalg.norm(geom_n, axis=1, keepdims=True) + 1e-300

            n_hat = np.where(op_norm > 1e-12 * max(float(np.max(op_norm)), 1.0), O_perp / (op_norm + 1e-300), geom_n)
            b_hat = np.cross(t_hat, n_hat)
            b_hat /= np.linalg.norm(b_hat, axis=1, keepdims=True) + 1e-300

            w_half = base_half_w * (0.08 + 0.92 * np.power(np.clip(w_line, 0.0, 1.0), 0.6))
            t_half = base_half_t * (0.08 + 0.92 * np.power(np.clip(t_line, 0.0, 1.0), 0.6))

            p_tl = pts_fm - w_half[:, None] * n_hat + t_half[:, None] * b_hat
            p_tr = pts_fm + w_half[:, None] * n_hat + t_half[:, None] * b_hat
            p_br = pts_fm + w_half[:, None] * n_hat - t_half[:, None] * b_hat
            p_bl = pts_fm - w_half[:, None] * n_hat - t_half[:, None] * b_hat

            v_offset = len(all_x)
            n_seg = len(pts_fm)
            for s_idx in range(n_seg):
                c_val = float(np.clip(u_line[s_idx] / max(float(vmax_rel), 1e-4), 0.0, 1.0))
                for corner in (p_tl[s_idx], p_tr[s_idx], p_br[s_idx], p_bl[s_idx]):
                    all_x.append(float(corner[0]))
                    all_y.append(float(corner[1]))
                    all_z.append(float(corner[2]))
                    all_intensity.append(c_val)

            for s_idx in range(n_seg - 1):
                b0 = v_offset + 4 * s_idx
                b1 = v_offset + 4 * (s_idx + 1)
                for side in range(4):
                    s_next = (side + 1) % 4
                    v00 = b0 + side
                    v01 = b0 + s_next
                    v10 = b1 + side
                    v11 = b1 + s_next
                    tri_i.extend([v00, v00])
                    tri_j.extend([v01, v11])
                    tri_k.extend([v11, v10])

        if len(tri_i) > 0:
            mesh_kwargs: dict[str, object] = dict(
                x=all_x,
                y=all_y,
                z=all_z,
                i=tri_i,
                j=tri_j,
                k=tri_k,
                intensity=all_intensity,
                colorscale=colorscale_name,
                cmin=0.0,
                cmax=1.0,
                opacity=0.88 if is_pair else 0.92,
                flatshading=False,
                name=f"3D-ленты {field_key}",
                showscale=show_colorbar,
            )
            if show_colorbar:
                mesh_kwargs["colorbar"] = dict(title=f"u ({field_key})", len=0.65, x=cbar_x)
            fig.add_trace(go.Mesh3d(**mesh_kwargs))

    if trace_field == "B + E":
        _add_ribbon_bundle("B", "YlOrRd", True, 1.02)
        _add_ribbon_bundle("E", "PuBuGn", True, 1.12)
    elif trace_field == "H + D":
        _add_ribbon_bundle("H", "YlOrRd", True, 1.02)
        _add_ribbon_bundle("D", "PuBuGn", True, 1.12)
    else:
        key = trace_field if trace_field in field_catalog else "B"
        _add_ribbon_bundle(key, "Turbo", True, 1.02)

    if show_crosses:
        arm = 4.0 * dx_fm
        if initial_center_fm is not None:
            _add_triple_cross_traces(
                fig,
                center_fm=initial_center_fm,
                arm_fm=arm,
                color="#888888",
                dash="dash",
                name="Старт центр масс",
            )
        cur_centers = find_energy_centers_fm(u_3d, dx_fm=dx_fm, rel_threshold=0.25)
        cross_colors = ["#ff2a2a", "#00cc66", "#ffaa00", "#aa44ff"]
        for c_idx, (cx, cy, cz, share) in enumerate(cur_centers):
            _add_triple_cross_traces(
                fig,
                center_fm=(cx, cy, cz),
                arm_fm=arm * (1.0 if c_idx == 0 else 0.75),
                color=cross_colors[c_idx % len(cross_colors)],
                dash=None,
                name=f"Центр #{c_idx + 1} ({share * 100:.0f}%)",
            )

    box_fm = nx * dx_fm
    fig.update_layout(
        title=f"3D-ленты напряжённости [{trace_field}] (цвет — плотность энергии u)",
        scene=dict(
            xaxis=dict(title="x (фм)", range=[0.0, box_fm]),
            yaxis=dict(title="y (фм)", range=[0.0, box_fm]),
            zaxis=dict(title="z (фм)", range=[0.0, box_fm]),
            aspectmode="cube",
        ),
        height=640,
        margin=dict(l=0, r=0, b=0, t=45),
    )
    return fig



def build_isosurface_figure(
    u_3d: np.ndarray,
    dx_fm: float,
    isomin_rel: float = 0.25,
    surface_count: int = 3,
    stride: int = 2,
) -> go.Figure:
    """Режим 2: гладкие 3D-изоповерхности нормированной плотности энергии u / u_max."""
    nx, ny, nz = u_3d.shape
    u_max = float(np.max(u_3d))
    fig = go.Figure()
    if u_max <= 0.0:
        fig.update_layout(title="Нулевая плотность энергии", height=600)
        return fig

    u_sub = (u_3d / u_max)[::stride, ::stride, ::stride]
    xs = (np.arange(0, nx, stride, dtype=np.float64) + 0.5) * dx_fm
    ys = (np.arange(0, ny, stride, dtype=np.float64) + 0.5) * dx_fm
    zs = (np.arange(0, nz, stride, dtype=np.float64) + 0.5) * dx_fm
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing="ij")

    fig.add_trace(
        go.Isosurface(
            x=Xg.flatten(),
            y=Yg.flatten(),
            z=Zg.flatten(),
            value=u_sub.flatten(),
            isomin=float(isomin_rel),
            isomax=0.95,
            surface_count=int(surface_count),
            opacity=0.45,
            colorscale="Turbo",
            caps=dict(x_show=False, y_show=False, z_show=False),
            colorbar=dict(title="u / u_max", len=0.7),
        )
    )
    box_fm = nx * dx_fm
    fig.update_layout(
        title="Гладкие 3D-изоповерхности плотности энергии u / u_max",
        scene=dict(
            xaxis=dict(title="x (фм)", range=[0.0, box_fm]),
            yaxis=dict(title="y (фм)", range=[0.0, box_fm]),
            zaxis=dict(title="z (фм)", range=[0.0, box_fm]),
            aspectmode="cube",
        ),
        height=620,
        margin=dict(l=0, r=0, b=0, t=45),
    )
    return fig


def build_point_cloud_figure(
    u_3d: np.ndarray,
    dx_fm: float,
    min_rel: float = 0.05,
    stride: int = 2,
    max_points: int = 12000,
) -> go.Figure:
    """Режим 3: объёмное облако точек плотности энергии u / u_max."""
    nx, ny, nz = u_3d.shape
    u_max = float(np.max(u_3d))
    fig = go.Figure()
    if u_max <= 0.0:
        fig.update_layout(title="Нулевая плотность энергии", height=600)
        return fig

    u_sub = (u_3d / u_max)[::stride, ::stride, ::stride]
    xs = (np.arange(0, nx, stride, dtype=np.float64) + 0.5) * dx_fm
    ys = (np.arange(0, ny, stride, dtype=np.float64) + 0.5) * dx_fm
    zs = (np.arange(0, nz, stride, dtype=np.float64) + 0.5) * dx_fm
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing="ij")

    mask = u_sub >= float(min_rel)
    px = Xg[mask]
    py = Yg[mask]
    pz = Zg[mask]
    pval = u_sub[mask]

    if len(pval) > max_points:
        top_idx = np.argsort(pval)[-max_points:]
        px, py, pz, pval = px[top_idx], py[top_idx], pz[top_idx], pval[top_idx]

    fig.add_trace(
        go.Scatter3d(
            x=px,
            y=py,
            z=pz,
            mode="markers",
            marker=dict(
                size=2.5 + 4.5 * pval,
                color=pval,
                colorscale="Turbo",
                cmin=float(min_rel),
                cmax=1.0,
                opacity=0.65,
                colorbar=dict(title="u / u_max", len=0.7),
            ),
            name="Облако плотности u",
        )
    )
    box_fm = nx * dx_fm
    fig.update_layout(
        title="Облако точек плотности энергии u / u_max",
        scene=dict(
            xaxis=dict(title="x (фм)", range=[0.0, box_fm]),
            yaxis=dict(title="y (фм)", range=[0.0, box_fm]),
            zaxis=dict(title="z (фм)", range=[0.0, box_fm]),
            aspectmode="cube",
        ),
        height=620,
        margin=dict(l=0, r=0, b=0, t=45),
    )
    return fig
