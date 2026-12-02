import os
import json
import http.server
import socketserver
import subprocess
import threading
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
INPUT_CSV = (
    "/Users/mahathir/Research/Local Group/3D Map/Map_CF4_Dwarf_Combined_20Mpc.csv"
)
OUTPUT_HTML = "index.html"
PORT = 8050
N_MC = 200

# Subtle Arrow & Cluster Halo Settings
VEL_ARROW_SCALE = 0.0005  # Subtle: 500 km/s -> 0.25 Mpc arrow
MAX_ARROW_LEN = 0.65  # Cap arrow length (Mpc) so high-v galaxies don't clutter
CONE_SIZE = 0.045  # Small, clean arrowheads
ARROW_MAX_DIST = 12.0  # Draw arrows within 12 Mpc

# Math Constants
D_AND = 0.783
L_AND, B_AND = 121.2, -21.6
VH_AND = -300.0
V_LSR = np.array([11.1, 12.2, 7.2])
FIDUCIAL_F_M = 0.67
FIDUCIAL_V0 = 255.2

REFERENCE_STRUCTURES = [
    {
        "name": "Milky Way",
        "l": 0.0,
        "b": 0.0,
        "D": 1e-5,
        "Vlos": 0.0,
        "color": "cyan",
        "size": 15,
        "halo_r": 0.0,
    },
    {
        "name": "M31 (Andromeda)",
        "l": L_AND,
        "b": B_AND,
        "D": D_AND,
        "Vlos": VH_AND,
        "color": "cyan",
        "size": 15,
        "halo_r": 1.2,
    },
    {
        "name": "M81",
        "l": 142.09,
        "b": 40.90,
        "D": 3.6,
        "Vlos": -34.0,
        "color": "orange",
        "size": 12,
        "halo_r": 1.5,
    },
    {
        "name": "IC342",
        "l": 138.17,
        "b": 10.58,
        "D": 3.3,
        "Vlos": 31.0,
        "color": "magenta",
        "size": 12,
        "halo_r": 1.5,
    },
    {
        "name": "Centaurus A",
        "l": 309.52,
        "b": 19.42,
        "D": 3.8,
        "Vlos": 547.0,
        "color": "yellow",
        "size": 12,
        "halo_r": 1.6,
    },
    {
        "name": "Virgo Cluster",
        "l": 284.0,
        "b": 74.0,
        "D": 16.5,
        "Vlos": 1000.0,
        "color": "red",
        "size": 25,
        "halo_r": 6.5,
    },
]


# ==========================================
# MATHEMATICAL KINEMATICS
# ==========================================
def galactic_unit_vector(l_deg: float, b_deg: float) -> np.ndarray:
    """Converts galactic coordinates to a 3D Cartesian unit vector."""
    l_rad, b_rad = np.radians(l_deg), np.radians(b_deg)
    return np.array(
        [
            np.cos(b_rad) * np.cos(l_rad),
            np.cos(b_rad) * np.sin(l_rad),
            np.sin(b_rad),
        ]
    )


def compute_solar_apex(f_m: float, V0: float) -> np.ndarray:
    """Computes the solar velocity vector with respect to the LG barycenter."""
    rA_hat = galactic_unit_vector(L_AND, B_AND)
    V0_vec = np.array([0, V0, 0])
    vA = VH_AND + np.dot(V0_vec + V_LSR, rA_hat)
    return V0_vec + V_LSR - (vA / (1 + f_m)) * rA_hat


def distance_modulus_to_mpc(mu: np.ndarray) -> np.ndarray:
    """Converts distance modulus to Megaparsecs."""
    return (10.0 ** ((mu + 5.0) / 5.0)) / 1e6


def transform_coordinates_single(l, b, D, Vh, f_m, V0):
    """Calculates both Heliocentric and LG Centric Cartesian coordinates."""
    l_rad, b_rad = np.radians(l), np.radians(b)

    # 1. Heliocentric Cartesian
    x_helio = D * np.cos(b_rad) * np.cos(l_rad)
    y_helio = D * np.cos(b_rad) * np.sin(l_rad)
    z_helio = D * np.sin(b_rad)
    gal_pos = np.vstack([x_helio, y_helio, z_helio])

    # 2. Local Group Barycenter Correction
    rA = galactic_unit_vector(L_AND, B_AND) * D_AND
    r_CM = (1.0 / (1 + f_m)) * rA

    r_LG_vec = (gal_pos - r_CM[:, None]) if gal_pos.ndim > 1 else (gal_pos - r_CM)
    x_lg, y_lg, z_lg = r_LG_vec[0], r_LG_vec[1], r_LG_vec[2]
    r_LG = np.linalg.norm(r_LG_vec, axis=0)

    # 3. Velocity Correction
    v_sun = compute_solar_apex(f_m, V0)
    gal_unit = np.vstack(
        [
            np.cos(b_rad) * np.cos(l_rad),
            np.cos(b_rad) * np.sin(l_rad),
            np.sin(b_rad),
        ]
    )

    delta_v = (
        np.dot(v_sun, gal_unit)
        if gal_unit.ndim > 1
        else np.dot(v_sun, gal_unit.flatten())
    )
    v_LG = Vh + delta_v

    return x_helio, y_helio, z_helio, x_lg, y_lg, z_lg, r_LG, v_LG


# ==========================================
# DATA PROCESSING
# ==========================================
def assign_cluster_label(df: pd.DataFrame, refs_df: pd.DataFrame) -> pd.DataFrame:
    """Assigns cluster/infall membership for hover info & group filtering."""
    gal_coords = df[["X_lg", "Y_lg", "Z_lg"]].values
    labels = ["Field"] * len(df)
    best_dist = np.full(len(df), np.inf)

    for _, ref in refs_df.iterrows():
        if ref["halo_r"] <= 0:
            continue
        ref_pos = np.array([ref["X_lg"], ref["Y_lg"], ref["Z_lg"]])
        dists = np.linalg.norm(gal_coords - ref_pos, axis=1)
        for i in range(len(df)):
            if dists[i] <= ref["halo_r"] and dists[i] < best_dist[i]:
                labels[i] = f"{ref['name']} Zone"
                best_dist[i] = dists[i]

    df["Cluster"] = labels
    return df


def process_data(filepath: str) -> tuple:
    """Loads CSV, fills missing uncertainties, applies Monte Carlo sampling, and transforms coordinates."""
    print(f"Running Monte Carlo sampling (N={N_MC}) on {filepath}...")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File {filepath} not found!")
        exit(1)

    df["Vlos_err"] = df["Vlos_err"].fillna(10.0)
    df["D_mod_err"] = df["D_mod_err"].fillna(0.1)

    num_objects = len(df)
    mc_arrays = {
        k: np.zeros((num_objects, N_MC))
        for k in ["X_h", "Y_h", "Z_h", "X_lg", "Y_lg", "Z_lg", "r_lg", "v_lg", "D_h"]
    }

    for i in range(N_MC):
        d_sampled = distance_modulus_to_mpc(
            np.random.normal(df["D_mod"], df["D_mod_err"])
        )
        v_sampled = np.random.normal(df["Vlos"], df["Vlos_err"])

        xh, yh, zh, xlg, ylg, zlg, rlg, vlg = transform_coordinates_single(
            df["l"].values,
            df["b"].values,
            d_sampled,
            v_sampled,
            FIDUCIAL_F_M,
            FIDUCIAL_V0,
        )

        mc_arrays["X_h"][:, i], mc_arrays["Y_h"][:, i], mc_arrays["Z_h"][:, i] = (
            xh,
            yh,
            zh,
        )
        mc_arrays["X_lg"][:, i], mc_arrays["Y_lg"][:, i], mc_arrays["Z_lg"][:, i] = (
            xlg,
            ylg,
            zlg,
        )
        mc_arrays["r_lg"][:, i], mc_arrays["v_lg"][:, i] = rlg, vlg
        mc_arrays["D_h"][:, i] = d_sampled

    for key in ["X_h", "Y_h", "Z_h", "X_lg", "Y_lg", "Z_lg"]:
        df[key] = np.mean(mc_arrays[key], axis=1)

    df["r_LG"], df["r_LG_err"] = (
        np.mean(mc_arrays["r_lg"], axis=1),
        np.std(mc_arrays["r_lg"], axis=1),
    )
    df["v_LG"], df["v_LG_err"] = (
        np.mean(mc_arrays["v_lg"], axis=1),
        np.std(mc_arrays["v_lg"], axis=1),
    )
    df["D"], df["D_err"] = (
        np.mean(mc_arrays["D_h"], axis=1),
        np.std(mc_arrays["D_h"], axis=1),
    )
    df["Vlos_mean"] = df["Vlos"]

    refs_df = pd.DataFrame(REFERENCE_STRUCTURES)
    rx_h, ry_h, rz_h, rx_lg, ry_lg, rz_lg, rr_lg, rv_lg = transform_coordinates_single(
        refs_df["l"].values,
        refs_df["b"].values,
        refs_df["D"].values,
        refs_df["Vlos"].values,
        FIDUCIAL_F_M,
        FIDUCIAL_V0,
    )
    refs_df["X_h"], refs_df["Y_h"], refs_df["Z_h"] = rx_h, ry_h, rz_h
    refs_df["X_lg"], refs_df["Y_lg"], refs_df["Z_lg"] = rx_lg, ry_lg, rz_lg
    refs_df["r_LG"], refs_df["v_LG"] = rr_lg, rv_lg

    df = assign_cluster_label(df, refs_df)
    return df, refs_df


# ==========================================
# VISUALIZATION GENERATION
# ==========================================
def make_sphere_mesh(cx, cy, cz, radius, color, name, visible):
    """Creates a subtle translucent 3D sphere showing a cluster/infall zone."""
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 16)
    x = cx + radius * np.outer(np.cos(u), np.sin(v))
    y = cy + radius * np.outer(np.sin(u), np.sin(v))
    z = cz + radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return go.Surface(
        x=x,
        y=y,
        z=z,
        name=name,
        showscale=False,
        opacity=0.10,
        colorscale=[[0, color], [1, color]],
        visible=visible,
        showlegend=True,
        hoverinfo="skip",
    )


def build_3d_map(df: pd.DataFrame, refs_df: pd.DataFrame) -> go.Figure:
    """Builds the interactive 3D Plotly Figure."""
    print("Building interactive 3D UI...")
    fig = go.Figure()

    def add_frame_traces(frame_suffix, is_visible):
        vel_col = "v_LG" if frame_suffix == "lg" else "Vlos_mean"
        dist_col = "r_LG" if frame_suffix == "lg" else "D"
        dist_err_col = "r_LG_err" if frame_suffix == "lg" else "D_err"
        vel_err_col = "v_LG_err" if frame_suffix == "lg" else "Vlos_err"

        # 1. Dwarf Galaxies
        fig.add_trace(
            go.Scatter3d(
                x=df[f"Z_{frame_suffix}"],
                y=df[f"Y_{frame_suffix}"],
                z=df[f"X_{frame_suffix}"],
                mode="markers",
                name=f"Galaxies ({len(df)})",
                visible=is_visible,
                marker=dict(
                    size=4,
                    color=df[vel_col],
                    colorscale="RdBu_r",
                    colorbar=dict(
                        title=f"Vel ({frame_suffix}) km/s",
                        x=0.01,
                        y=0.45,
                        thickness=12,
                        len=0.7,
                    ),
                    opacity=0.85,
                ),
                text=df["name"],
                customdata=np.stack(
                    (
                        df[dist_col],
                        df[dist_err_col],
                        df[vel_col],
                        df[vel_err_col],
                        df["l"],
                        df["b"],
                        df["Cluster"],
                    ),
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Region: %{customdata[6]}<br><br>"
                    + f"Distance ({'Helio' if frame_suffix == 'h' else 'LG'}): %{{customdata[0]:.2f}} ± %{{customdata[1]:.2f}} Mpc<br>"
                    + f"Velocity ({'Helio' if frame_suffix == 'h' else 'LG'}): %{{customdata[2]:.2f}} ± %{{customdata[3]:.2f}} km/s<br>"
                    + "Coords (l, b): %{customdata[4]:.2f}°, %{customdata[5]:.2f}°<br>"
                    + "<i>Click point to center zoom here</i><extra></extra>"
                ),
            )
        )

        # 2. Subtle Radial Velocity Arrows
        sub_arrow = df[df[dist_col] <= ARROW_MAX_DIST].copy()
        px_arr = sub_arrow[f"Z_{frame_suffix}"].values
        py_arr = sub_arrow[f"Y_{frame_suffix}"].values
        pz_arr = sub_arrow[f"X_{frame_suffix}"].values
        r_norm = np.sqrt(px_arr**2 + py_arr**2 + pz_arr**2)
        r_norm = np.where(r_norm == 0, 1e-6, r_norm)

        v_vals = sub_arrow[vel_col].values
        arrow_len = np.clip(v_vals * VEL_ARROW_SCALE, -MAX_ARROW_LEN, MAX_ARROW_LEN)

        ux = (px_arr / r_norm) * arrow_len
        uy = (py_arr / r_norm) * arrow_len
        uz = (pz_arr / r_norm) * arrow_len

        infall_mask = v_vals < 0
        for label, mask, col in [
            ("Velocity Arrows (+ Outflow)", ~infall_mask, "rgba(255, 110, 110, 0.55)"),
            ("Velocity Arrows (- Infall)", infall_mask, "rgba(100, 180, 255, 0.80)"),
        ]:
            lx, ly, lz = [], [], []
            for x0, y0, z0, dx, dy, dz in zip(
                px_arr[mask], py_arr[mask], pz_arr[mask], ux[mask], uy[mask], uz[mask]
            ):
                lx.extend([x0, x0 + dx, None])
                ly.extend([y0, y0 + dy, None])
                lz.extend([z0, z0 + dz, None])

            fig.add_trace(
                go.Scatter3d(
                    x=lx,
                    y=ly,
                    z=lz,
                    mode="lines",
                    name=label,
                    legendgroup=label,
                    visible=is_visible,
                    line=dict(color=col, width=1.6),
                    hoverinfo="skip",
                )
            )

            if np.any(mask):
                fig.add_trace(
                    go.Cone(
                        x=px_arr[mask] + ux[mask],
                        y=py_arr[mask] + uy[mask],
                        z=pz_arr[mask] + uz[mask],
                        u=ux[mask],
                        v=uy[mask],
                        w=uz[mask],
                        sizemode="absolute",
                        sizeref=CONE_SIZE,
                        anchor="tip",
                        showscale=False,
                        colorscale=[[0, col], [1, col]],
                        name=label,
                        legendgroup=label,
                        showlegend=False,
                        visible=is_visible,
                        hoverinfo="skip",
                    )
                )
            else:
                fig.add_trace(
                    go.Scatter3d(
                        x=[],
                        y=[],
                        z=[],
                        mode="markers",
                        name=label,
                        legendgroup=label,
                        showlegend=False,
                        visible=False,
                    )
                )

        # 3. Reference Structures
        for _, row in refs_df.iterrows():
            vel_col_ref = "v_LG" if frame_suffix == "lg" else "Vlos"
            fig.add_trace(
                go.Scatter3d(
                    x=[row[f"Z_{frame_suffix}"]],
                    y=[row[f"Y_{frame_suffix}"]],
                    z=[row[f"X_{frame_suffix}"]],
                    mode="markers+text",
                    name=row["name"],
                    text=[row["name"]],
                    textposition="top center",
                    visible=is_visible,
                    marker=dict(
                        size=row["size"],
                        color=row["color"],
                        symbol="circle",
                        line=dict(color="white", width=1),
                    ),
                    hovertemplate=(
                        f"<b>{row['name']}</b><br><br>"
                        f"Dist: {row[dist_col]:.2f} Mpc<br>"
                        f"Vel: {row[vel_col_ref]:.2f} km/s<br>"
                        "<i>Click point to center zoom here</i><extra></extra>"
                    ),
                )
            )

        # 4. Translucent Cluster / Virgo Infall Zone Halos
        halo_refs = refs_df[refs_df["halo_r"] > 0]
        for _, row in halo_refs.iterrows():
            fig.add_trace(
                make_sphere_mesh(
                    cx=row[f"Z_{frame_suffix}"],
                    cy=row[f"Y_{frame_suffix}"],
                    cz=row[f"X_{frame_suffix}"],
                    radius=row["halo_r"],
                    color=row["color"],
                    name=f"{row['name']} Zone ({row['halo_r']} Mpc)",
                    visible=is_visible,
                )
            )

        # 5. M31 Radial Track
        mw_row = refs_df[refs_df["name"] == "Milky Way"].iloc[0]
        m31_row = refs_df[refs_df["name"] == "M31 (Andromeda)"].iloc[0]
        fig.add_trace(
            go.Scatter3d(
                x=[mw_row[f"Z_{frame_suffix}"], m31_row[f"Z_{frame_suffix}"]],
                y=[mw_row[f"Y_{frame_suffix}"], m31_row[f"Y_{frame_suffix}"]],
                z=[mw_row[f"X_{frame_suffix}"], m31_row[f"X_{frame_suffix}"]],
                mode="lines",
                name="M31 Radial Track",
                visible=is_visible,
                line=dict(color="#00ffff", width=3, dash="dot"),
                hoverinfo="skip",
            )
        )

    add_frame_traces("h", True)
    add_frame_traces("lg", False)

    # Pre-allocated highlight marker trace (updated via Plotly.restyle without rebuilding WebGL)
    fig.add_trace(
        go.Scatter3d(
            x=[],
            y=[],
            z=[],
            mode="markers+text",
            text=[],
            textposition="top center",
            textfont=dict(color="#00ffff", size=14),
            marker=dict(
                size=14,
                color="rgba(0,0,0,0)",
                line=dict(color="#00ffff", width=3),
            ),
            name="Selected Target",
            showlegend=False,
            hoverinfo="skip",
            visible=True,
        )
    )

    num_halos = int((refs_df["halo_r"] > 0).sum())
    num_traces = 1 + 4 + len(REFERENCE_STRUCTURES) + num_halos + 1

    steps = [
        dict(
            method="relayout",
            label=f"{d} Mpc",
            args=[
                {
                    "scene.xaxis.range": [-d, d],
                    "scene.yaxis.range": [-d, d],
                    "scene.zaxis.range": [-d, d],
                }
            ],
        )
        for d in [3, 5, 10, 15, 20]
    ]

    sliders = [
        dict(
            active=3,
            currentvalue={"prefix": "Radius: ", "font": {"color": "white"}},
            pad={"t": 0, "b": 10},
            x=0.99,
            y=0.05,
            xanchor="right",
            yanchor="bottom",
            len=0.175,
            font=dict(color="white"),
            bgcolor="rgba(255, 255, 255, 0.1)",
            activebgcolor="#00ffff",
            bordercolor="rgba(0, 0, 0, 0)",
            steps=steps,
        )
    ]

    h_on, h_off = (
        "<b><span style='color: #00ff00;'> Heliocentric </span></b>",
        " Heliocentric ",
    )
    lg_on, lg_off = (
        "<b><span style='color: #00ff00;'> Local Group Centric </span></b>",
        " Local Group Centric ",
    )

    fig.update_layout(
        sliders=sliders,
        legend=dict(
            yanchor="top",
            y=0.88,
            xanchor="right",
            x=0.99,
            bgcolor="rgba(20, 20, 20, 0.7)",
            bordercolor="#444",
            borderwidth=1,
            font=dict(size=11),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.0,
                y=1.0,
                xanchor="left",
                yanchor="top",
                showactive=False,
                bgcolor="#222222",
                bordercolor="#444",
                borderwidth=1,
                font=dict(color="white", size=12),
                buttons=[
                    dict(
                        label=h_on,
                        method="update",
                        args=[
                            {
                                "visible": [True] * num_traces
                                + [False] * num_traces
                                + [True]
                            },
                            {
                                "title": dict(
                                    text="Near-Field Cosmology (Heliocentric)",
                                    x=0.5,
                                    y=0.95,
                                    xanchor="center",
                                    yanchor="top",
                                ),
                                "updatemenus[0].buttons[0].label": h_on,
                                "updatemenus[0].buttons[1].label": lg_off,
                            },
                        ],
                    ),
                    dict(
                        label=lg_off,
                        method="update",
                        args=[
                            {
                                "visible": [False] * num_traces
                                + [True] * num_traces
                                + [True]
                            },
                            {
                                "title": dict(
                                    text="Near-Field Cosmology (LG Barycenter)",
                                    x=0.5,
                                    y=0.95,
                                    xanchor="center",
                                    yanchor="top",
                                ),
                                "updatemenus[0].buttons[0].label": h_off,
                                "updatemenus[0].buttons[1].label": lg_on,
                            },
                        ],
                    ),
                ],
            )
        ],
        title=dict(
            text="Near-Field Cosmology (Heliocentric)",
            x=0.5,
            y=0.95,
            xanchor="center",
            yanchor="top",
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        font=dict(color="white"),
        scene=dict(
            dragmode="turntable",
            xaxis_title="Z (Mpc)",
            yaxis_title="Y (Mpc)",
            zaxis_title="X (Mpc)",
            xaxis=dict(range=[-15, 15], gridcolor="#333", backgroundcolor="black"),
            yaxis=dict(range=[-15, 15], gridcolor="#333", backgroundcolor="black"),
            zaxis=dict(range=[-15, 15], gridcolor="#333", backgroundcolor="black"),
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=0),
    )
    return fig


# ==========================================
# MAIN EXECUTION WITH LOCAL HTTP SERVER
# ==========================================
if __name__ == "__main__":
    df_main, refs_main = process_data(INPUT_CSV)
    figure = build_3d_map(df_main, refs_main)

    # Put reference structures first, then all 1,081 galaxies cleanly serialized
    search_dict = {}
    for _, row in refs_main.iterrows():
        search_dict[str(row["name"]).strip()] = {
            "h": {
                "x": float(row["Z_h"]),
                "y": float(row["Y_h"]),
                "z": float(row["X_h"]),
            },
            "lg": {
                "x": float(row["Z_lg"]),
                "y": float(row["Y_lg"]),
                "z": float(row["X_lg"]),
            },
        }
    for _, row in df_main.iterrows():
        search_dict[str(row["name"]).strip()] = {
            "h": {
                "x": float(row["Z_h"]),
                "y": float(row["Y_h"]),
                "z": float(row["X_h"]),
            },
            "lg": {
                "x": float(row["Z_lg"]),
                "y": float(row["Y_lg"]),
                "z": float(row["X_lg"]),
            },
        }
    search_json = json.dumps(search_dict, allow_nan=False)

    plotly_html = figure.to_html(
        full_html=False, include_plotlyjs="cdn", div_id="plotly-graph"
    )

    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Near-Field Cosmology</title>
        <style>
            body { margin: 0; padding: 0; background-color: black; color: white; font-family: Arial, sans-serif; overflow: hidden; width: 100vw; height: 100vh; }
            #plotly-graph { width: 100vw !important; height: 100vh !important; }
            #search-container {
                position: absolute;
                top: 50px;
                left: 10px;
                z-index: 1000;
                background: rgba(25, 25, 25, 0.92);
                padding: 10px;
                border-radius: 8px;
                border: 1px solid #444;
                box-shadow: 0 4px 12px rgba(0,0,0,0.7);
                display: flex;
                align-items: center;
                gap: 6px;
            }
            #search-wrapper { position: relative; }
            #searchBox {
                padding: 6px 8px;
                width: 210px;
                background: #1a1a1a;
                color: white;
                border: 1px solid #666;
                border-radius: 4px;
                font-size: 13px;
                outline: none;
            }
            #searchBox:focus { border-color: #00ffff; }
            #dropdown-list {
                position: absolute;
                top: 100%;
                left: 0;
                width: 100%;
                max-height: 280px;
                overflow-y: auto;
                background: #181818;
                border: 1px solid #555;
                border-top: none;
                border-radius: 0 0 6px 6px;
                z-index: 2000;
                display: none;
            }
            .dropdown-item {
                padding: 6px 10px;
                font-size: 12px;
                color: #eee;
                cursor: pointer;
                border-bottom: 1px solid #262626;
            }
            .dropdown-item:hover, .dropdown-item.active {
                background: #00ffff;
                color: #000;
                font-weight: bold;
            }
            .dropdown-count {
                padding: 4px 10px;
                font-size: 10px;
                color: #888;
                background: #111;
                position: sticky;
                top: 0;
            }
            #viewBtn, #resetBtn { padding: 6px 10px; border: none; cursor: pointer; font-weight: bold; border-radius: 4px; transition: 0.2s; font-size: 12px; }
            #viewBtn { background: #00ffff; color: black; }
            #viewBtn:hover { background: #00cccc; }
            #resetBtn { background: #444; color: white; }
            #resetBtn:hover { background: #666; }
            #nav-hint {
                position: absolute;
                bottom: 12px;
                left: 50%;
                transform: translateX(-50%);
                z-index: 1000;
                background: rgba(20, 20, 20, 0.75);
                border: 1px solid #333;
                padding: 5px 12px;
                border-radius: 6px;
                font-size: 11px;
                color: #bbb;
                pointer-events: none;
            }
        </style>
    </head>
    <body>
        <div id="search-container">
            <div id="search-wrapper">
                <input type="text" id="searchBox" autocomplete="off" placeholder="Search 1,087 objects...">
                <div id="dropdown-list"></div>
            </div>
            <button id="viewBtn">View</button>
            <button id="resetBtn">Reset View</button>
        </div>

        <div id="nav-hint">
            Left-drag: Rotate &nbsp;|&nbsp; Right-drag / Shift+drag: Pan freely &nbsp;|&nbsp; Click any galaxy: Lock zoom center &nbsp;|&nbsp; Scroll: Zoom into target
        </div>

        @@PLOTLY_GRAPH_HERE@@

        <script>
            const searchData = @@SEARCH_DATA_HERE@@;
            const allNames = Object.keys(searchData);
            const searchBox = document.getElementById('searchBox');
            const dropdown = document.getElementById('dropdown-list');
            let activeIndex = -1;

            // Compute exact data bounding box in Plotly 3D normalized coordinates
            function getSceneScale(graph) {
                const isLG = graph.layout.title.text.includes('LG Barycenter');
                const frameKey = isLG ? 'lg' : 'h';

                let minX = Infinity, maxX = -Infinity;
                let minY = Infinity, maxY = -Infinity;
                let minZ = Infinity, maxZ = -Infinity;

                // Include all galaxy & reference points in active frame
                for (let i = 0; i < allNames.length; i++) {
                    const p = searchData[allNames[i]][frameKey];
                    if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
                    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
                    if (p.z < minZ) minZ = p.z; if (p.z > maxZ) maxZ = p.z;
                }

                // Also include translucent cluster spheres in the active frame
                const numTraces = graph.data.length - 1;
                const half = numTraces / 2;
                const startIdx = isLG ? half : 0;
                const endIdx = isLG ? numTraces : half;

                for (let t = startIdx; t < endIdx; t++) {
                    const tr = graph.data[t];
                    if (tr.type === 'surface' && tr.visible !== false && Array.isArray(tr.x)) {
                        for (let r = 0; r < tr.x.length; r++) {
                            for (let c = 0; c < tr.x[r].length; c++) {
                                const vx = tr.x[r][c], vy = tr.y[r][c], vz = tr.z[r][c];
                                if (vx < minX) minX = vx; if (vx > maxX) maxX = vx;
                                if (vy < minY) minY = vy; if (vy > maxY) maxY = vy;
                                if (vz < minZ) minZ = vz; if (vz > maxZ) maxZ = vz;
                            }
                        }
                    }
                }

                // Plotly normalizes scene coordinates by the largest axis span (aspectmode='data')
                const spanX = maxX - minX;
                const spanY = maxY - minY;
                const spanZ = maxZ - minZ;
                const maxSpan = Math.max(spanX, spanY, spanZ) || 30.0;

                const midX = (minX + maxX) / 2.0;
                const midY = (minY + maxY) / 2.0;
                const midZ = (minZ + maxZ) / 2.0;

                return { maxSpan, midX, midY, midZ };
            }

            function focusOnPoint(x, y, z, labelText = null, zoomIn = false) {
                const graph = document.getElementById('plotly-graph');
                if (!graph || !graph.layout || !graph.layout.scene) return;

                const highlightIdx = graph.data.length - 1;
                const { maxSpan, midX, midY, midZ } = getSceneScale(graph);

                // Exact normalized target center in Plotly 3D scene space
                const cx = (x - midX) / maxSpan;
                const cy = (y - midY) / maxSpan;
                const cz = (z - midZ) / maxSpan;

                const cam = graph.layout.scene.camera || {};
                const oldCenter = cam.center || { x: 0, y: 0, z: 0 };
                const oldEye = cam.eye || { x: 1.25, y: 1.25, z: 1.25 };

                const dx = zoomIn ? 0.08 : (oldEye.x - oldCenter.x);
                const dy = zoomIn ? 0.08 : (oldEye.y - oldCenter.y);
                const dz = zoomIn ? 0.08 : (oldEye.z - oldCenter.z);

                // Update highlight ring first, THEN lock camera center after restyle finishes
                Plotly.restyle(graph, {
                    x: [[x]],
                    y: [[y]],
                    z: [[z]],
                    text: [[labelText ? ('🎯 ' + labelText) : '']]
                }, [highlightIdx]).then(() => {
                    Plotly.relayout(graph, {
                        'scene.camera.center': { x: cx, y: cy, z: cz },
                        'scene.camera.eye': { x: cx + dx, y: cy + dy, z: cz + dz }
                    });
                });
            }

            function selectGalaxy(name) {
                const graph = document.getElementById('plotly-graph');
                if (!searchData[name]) {
                    // Case-insensitive fallback lookup
                    const lower = name.trim().toLowerCase();
                    const found = allNames.find(n => n.toLowerCase() === lower);
                    if (!found) {
                        alert("Galaxy not found! Select a name from the dropdown list.");
                        return;
                    }
                    name = found;
                }
                searchBox.value = name;
                dropdown.style.display = 'none';
                const isLG = graph.layout.title.text.includes('LG Barycenter');
                const frame = isLG ? 'lg' : 'h';
                const coords = searchData[name][frame];
                focusOnPoint(coords.x, coords.y, coords.z, name, true);
            }

            function renderDropdown(query) {
                const q = query.trim().toLowerCase();
                const matches = q === ''
                    ? allNames
                    : allNames.filter(n => n.toLowerCase().includes(q));

                dropdown.innerHTML = '';
                activeIndex = -1;

                if (matches.length === 0) {
                    dropdown.innerHTML = '<div class="dropdown-count">No matching galaxies</div>';
                    dropdown.style.display = 'block';
                    return;
                }

                const header = document.createElement('div');
                header.className = 'dropdown-count';
                header.textContent = `Showing ${matches.length} of ${allNames.length} objects`;
                dropdown.appendChild(header);

                matches.forEach((name, idx) => {
                    const div = document.createElement('div');
                    div.className = 'dropdown-item';
                    div.textContent = name;
                    div.addEventListener('mousedown', (e) => {
                        e.preventDefault();
                        selectGalaxy(name);
                    });
                    dropdown.appendChild(div);
                });
                dropdown.style.display = 'block';
            }

            searchBox.addEventListener('focus', () => renderDropdown(searchBox.value));
            searchBox.addEventListener('input', () => renderDropdown(searchBox.value));
            searchBox.addEventListener('blur', () => {
                setTimeout(() => { dropdown.style.display = 'none'; }, 150);
            });

            searchBox.addEventListener('keydown', (e) => {
                const items = dropdown.querySelectorAll('.dropdown-item');
                if (e.key === 'ArrowDown' && items.length > 0) {
                    e.preventDefault();
                    activeIndex = (activeIndex + 1) % items.length;
                    items.forEach((el, i) => el.classList.toggle('active', i === activeIndex));
                    items[activeIndex].scrollIntoView({ block: 'nearest' });
                } else if (e.key === 'ArrowUp' && items.length > 0) {
                    e.preventDefault();
                    activeIndex = (activeIndex - 1 + items.length) % items.length;
                    items.forEach((el, i) => el.classList.toggle('active', i === activeIndex));
                    items[activeIndex].scrollIntoView({ block: 'nearest' });
                } else if (e.key === 'Enter') {
                    e.preventDefault();
                    if (activeIndex >= 0 && items[activeIndex]) {
                        selectGalaxy(items[activeIndex].textContent);
                    } else {
                        selectGalaxy(searchBox.value);
                    }
                }
            });

            function initBindings() {
                const graph = document.getElementById('plotly-graph');
                if (!graph || typeof graph.on !== 'function') {
                    setTimeout(initBindings, 100);
                    return;
                }

                graph.on('plotly_click', function(data) {
                    if (!data || !data.points || data.points.length === 0) return;
                    const pt = data.points[0];
                    if (!pt || pt.curveNumber === graph.data.length - 1) return;
                    if (typeof pt.x === 'number' && typeof pt.y === 'number' && typeof pt.z === 'number') {
                        const label = (typeof pt.text === 'string') ? pt.text : null;
                        if (label) searchBox.value = label;
                        setTimeout(() => focusOnPoint(pt.x, pt.y, pt.z, label, false), 15);
                    }
                });

                document.getElementById('viewBtn').addEventListener('click', function() {
                    selectGalaxy(searchBox.value);
                });

                document.getElementById('resetBtn').addEventListener('click', function() {
                    searchBox.value = '';
                    dropdown.style.display = 'none';
                    const highlightIdx = graph.data.length - 1;
                    Plotly.restyle(graph, { x: [[]], y: [[]], z: [[]], text: [[]] }, [highlightIdx]).then(() => {
                        Plotly.relayout(graph, {
                            'scene.camera.center': { x: 0, y: 0, z: 0 },
                            'scene.camera.eye': { x: 1.25, y: 1.25, z: 1.25 }
                        });
                    });
                });
            }

            initBindings();
        </script>
    </body>
    </html>
    """

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, OUTPUT_HTML)
    print(f"Exporting application to {out_path}...")

    part1, rest = html_template.split("@@PLOTLY_GRAPH_HERE@@")
    part2, part3 = rest.split("@@SEARCH_DATA_HERE@@")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(part1)
        f.write(plotly_html)
        f.write(part2)
        f.write(search_json)
        f.write(part3)

    os.chdir(out_dir)

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", PORT), QuietHandler) as httpd:
        url = f"http://127.0.0.1:{PORT}/{OUTPUT_HTML}"
        print(f"Serving 3D Map at {url}  (Press Ctrl+C to stop)")
        threading.Timer(0.5, lambda: subprocess.run(["open", url])).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
