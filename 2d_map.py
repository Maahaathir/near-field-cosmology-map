import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Circle

# ==========================================
# CONFIGURATION & CONSTANTS (Matched to 3D Map)
# ==========================================
INPUT_CSV = (
    "/Users/mahathir/Research/Local Group/3D Map/Map_CF4_Dwarf_Combined_20Mpc.csv"
)
OUTPUT_DIR = "/Users/mahathir/Research/Local Group/3D Map/2D_Projections"

N_MC = 200
SEED = 42

DEFAULT_VLOS_ERR = 10.0  # km/s
DEFAULT_DMOD_ERR = 0.1  # mag

# Arrow settings (projected radial velocity vectors)
SHOW_ARROWS = True
VEL_ARROW_SCALE = 0.0005  # 500 km/s -> 0.25 Mpc arrow length
MAX_ARROW_LEN = 0.65  # Cap arrow length (Mpc)

# Math & Fiducial Constants
D_AND = 0.783
L_AND, B_AND = 121.2, -21.6
VH_AND = -300.0
V_LSR = np.array([10.7, 15.6, 8.9])
FIDUCIAL_F_M = 0.61
FIDUCIAL_V0 = 240
H0 = 67.4  # km/s/Mpc

REFERENCE_STRUCTURES = [
    {
        "name": "Milky Way",
        "l": 0.0,
        "b": 0.0,
        "D": 1e-5,
        "Vlos": 0.0,
        "color": "#00FFFF",
        "size": 90,
        "halo_r": 0.0,
    },
    {
        "name": "M31",
        "l": L_AND,
        "b": B_AND,
        "D": D_AND,
        "Vlos": VH_AND,
        "color": "#00FFFF",
        "size": 90,
        "halo_r": 1.2,
    },
    {
        "name": "M81",
        "l": 142.09,
        "b": 40.90,
        "D": 3.6,
        "Vlos": -34.0,
        "color": "#FFA500",
        "size": 75,
        "halo_r": 1.5,
    },
    {
        "name": "IC 342",
        "l": 138.17,
        "b": 10.58,
        "D": 3.3,
        "Vlos": 31.0,
        "color": "#FF00FF",
        "size": 75,
        "halo_r": 1.5,
    },
    {
        "name": "Cen A",
        "l": 309.52,
        "b": 19.42,
        "D": 3.8,
        "Vlos": 547.0,
        "color": "#FFD700",
        "size": 75,
        "halo_r": 1.6,
    },
    {
        "name": "Virgo",
        "l": 284.0,
        "b": 74.0,
        "D": 16.5,
        "Vlos": 1000.0,
        "color": "#FF3333",
        "size": 140,
        "halo_r": 6.5,
    },
]


# ==========================================
# MATHEMATICAL KINEMATICS
# ==========================================
def galactic_unit_vector(l_deg: float, b_deg: float) -> np.ndarray:
    l_rad, b_rad = np.radians(l_deg), np.radians(b_deg)
    return np.array(
        [
            np.cos(b_rad) * np.cos(l_rad),
            np.cos(b_rad) * np.sin(l_rad),
            np.sin(b_rad),
        ]
    )


def compute_solar_apex(f_m: float, V0: float) -> np.ndarray:
    rA_hat = galactic_unit_vector(L_AND, B_AND)
    V0_vec = np.array([0.0, V0, 0.0])
    vA = VH_AND + np.dot(V0_vec + V_LSR, rA_hat)
    return V0_vec + V_LSR - (vA / (1.0 + f_m)) * rA_hat


def distance_modulus_to_mpc(mu: np.ndarray) -> np.ndarray:
    return (10.0 ** ((mu + 5.0) / 5.0)) / 1e6


def transform_coordinates_single(l, b, D, Vh, f_m, V0):
    l_rad, b_rad = np.radians(l), np.radians(b)

    x_helio = D * np.cos(b_rad) * np.cos(l_rad)
    y_helio = D * np.cos(b_rad) * np.sin(l_rad)
    z_helio = D * np.sin(b_rad)
    gal_pos = np.vstack([x_helio, y_helio, z_helio])

    rA = galactic_unit_vector(L_AND, B_AND) * D_AND
    r_CM = (1.0 / (1.0 + f_m)) * rA

    r_LG_vec = (gal_pos - r_CM[:, None]) if gal_pos.ndim > 1 else (gal_pos - r_CM)
    x_lg, y_lg, z_lg = r_LG_vec[0], r_LG_vec[1], r_LG_vec[2]
    r_LG = np.linalg.norm(r_LG_vec, axis=0)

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
def process_data(filepath: str) -> tuple:
    print(f"Running Monte Carlo sampling (N={N_MC}) on {filepath}...")
    df = pd.read_csv(filepath)

    df["Vlos_err"] = df["Vlos_err"].fillna(DEFAULT_VLOS_ERR)
    df["D_mod_err"] = df["D_mod_err"].fillna(DEFAULT_DMOD_ERR)

    num_objects = len(df)
    mc_arrays = {
        k: np.zeros((num_objects, N_MC))
        for k in ["X_h", "Y_h", "Z_h", "X_lg", "Y_lg", "Z_lg", "r_lg", "v_lg", "D_h"]
    }

    rng = np.random.default_rng(SEED)
    for i in range(N_MC):
        d_sampled = distance_modulus_to_mpc(rng.normal(df["D_mod"], df["D_mod_err"]))
        v_sampled = rng.normal(df["Vlos"], df["Vlos_err"])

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

    df["r_LG"] = np.mean(mc_arrays["r_lg"], axis=1)
    df["v_LG"] = np.mean(mc_arrays["v_lg"], axis=1)
    df["D"] = np.mean(mc_arrays["D_h"], axis=1)
    df["Vlos_mean"] = df["Vlos"]
    df["v_res"] = np.mean(mc_arrays["v_lg"] - H0 * mc_arrays["r_lg"], axis=1)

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
    refs_df["v_res"] = rv_lg - H0 * rr_lg

    return df, refs_df


# ==========================================
# 2D ORTHOGONAL PROJECTION PLOTTING
# ==========================================
def plot_2d_projections(
    df: pd.DataFrame,
    refs_df: pd.DataFrame,
    frame_suffix: str = "lg",
    max_radius: float = 10.0,
    show_arrows: bool = True,
    label_outliers: bool = True,
    save_path: str = None,
):
    """
    Generates a 3-panel figure: Y vs X, Z vs X, and Z vs Y
    with a zero-centered RdBu_r colorbar for radial velocity.
    """
    pos = "lg" if frame_suffix == "res" else frame_suffix
    vel_col = {"h": "Vlos_mean", "lg": "v_LG", "res": "v_res"}[frame_suffix]
    dist_col = "D" if frame_suffix == "h" else "r_LG"

    frame_titles = {
        "h": f"Heliocentric Galactic Projections ($D \\leq {max_radius:g}$ Mpc)",
        "lg": f"Local Group Barycentric Projections ($r_{{\\rm LG}} \\leq {max_radius:g}$ Mpc)",
        "res": f"LG Barycentric Hubble Residual Projections ($r_{{\\rm LG}} \\leq {max_radius:g}$ Mpc)",
    }
    cbar_labels = {
        "h": r"$V_{\rm helio}$ (km/s)",
        "lg": r"$v_{\rm LG}$ (km/s)",
        "res": rf"$v_{{\rm LG}} - {H0:g}\,r_{{\rm LG}}$ (km/s)",
    }

    # Filter galaxies within the requested radius
    sub = df[df[dist_col] <= max_radius].copy()
    v_vals = sub[vel_col].values

    # Zero-centered color normalization matching the 3D map
    if frame_suffix == "res":
        lo, hi = np.percentile(v_vals, [1, 99])
    else:
        lo, hi = v_vals.min(), v_vals.max()
    vmin = float(np.floor(lo / 50.0) * 50.0)
    vmax = float(np.ceil(hi / 50.0) * 50.0)
    if vmin >= 0:
        vmin = -50.0
    if vmax <= 0:
        vmax = 50.0

    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")

    # Dark theme matching your 3D visualization
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.4), dpi=300)
    fig.patch.set_facecolor("#0b0b0b")

    # The 3 requested orthogonal planes: (horizontal_axis, vertical_axis)
    projections = [
        ("X", "Y", "Y vs X (Galactic Plane)"),
        ("X", "Z", "Z vs X (Edge-On Slice 1)"),
        ("Y", "Z", "Z vs Y (Edge-On Slice 2)"),
    ]

    # Precompute 3D radial unit vectors & arrow displacements for velocity vectors
    px3d = sub[f"X_{pos}"].values
    py3d = sub[f"Y_{pos}"].values
    pz3d = sub[f"Z_{pos}"].values
    r3d = np.sqrt(px3d**2 + py3d**2 + pz3d**2)
    r3d = np.where(r3d == 0, 1e-6, r3d)

    arrow_len = np.clip(v_vals * VEL_ARROW_SCALE, -MAX_ARROW_LEN, MAX_ARROW_LEN)
    vel_vecs = {
        "X": (px3d / r3d) * arrow_len,
        "Y": (py3d / r3d) * arrow_len,
        "Z": (pz3d / r3d) * arrow_len,
    }

    # Identify top kinematic outliers in this volume for clean labeling
    outlier_idx = set()
    if label_outliers and len(sub) > 0:
        n_label = min(6, len(sub))
        top_out = sub.reindex(
            sub[vel_col].abs().sort_values(ascending=False).index
        ).head(n_label)
        outlier_idx = set(top_out.index)

    scatter_mappable = None

    for ax, (ax_h, ax_v, panel_title) in zip(axes, projections):
        ax.set_facecolor("#111111")
        xh = sub[f"{ax_h}_{pos}"].values
        yv = sub[f"{ax_v}_{pos}"].values

        # 1. Projected Radial Velocity Arrows (behind scatter points)
        if show_arrows and len(sub) > 0:
            uh = vel_vecs[ax_h]
            vv = vel_vecs[ax_v]
            infall = v_vals < 0
            if np.any(~infall):
                ax.quiver(
                    xh[~infall],
                    yv[~infall],
                    uh[~infall],
                    vv[~infall],
                    angles="xy",
                    scale_units="xy",
                    scale=1.0,
                    color="#ff6e6e",
                    alpha=0.45,
                    width=0.003,
                    headwidth=3.5,
                    headlength=4.5,
                    zorder=2,
                )
            if np.any(infall):
                ax.quiver(
                    xh[infall],
                    yv[infall],
                    uh[infall],
                    vv[infall],
                    angles="xy",
                    scale_units="xy",
                    scale=1.0,
                    color="#64b4ff",
                    alpha=0.70,
                    width=0.003,
                    headwidth=3.5,
                    headlength=4.5,
                    zorder=2,
                )

        # 2. Dwarf Galaxies colored by radial velocity
        scatter_mappable = ax.scatter(
            xh,
            yv,
            c=v_vals,
            cmap=cmap,
            norm=norm,
            s=28,
            edgecolors="#222222",
            linewidths=0.4,
            alpha=0.92,
            zorder=3,
        )

        # 3. Label high-velocity outliers
        if label_outliers:
            for idx in outlier_idx:
                row = sub.loc[idx]
                ax.annotate(
                    f"{row['name']} ({row[vel_col]:+.0f})",
                    (row[f"{ax_h}_{pos}"], row[f"{ax_v}_{pos}"]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7.5,
                    color="#eeeeee",
                    alpha=0.88,
                    zorder=5,
                )

        # 4. Reference Structures & Cluster/Infall Zone Circles
        # 4. Reference Structures & Cluster/Infall Zone Circles
        for _, ref in refs_df.iterrows():
            if ref[dist_col] > max_radius:
                continue
            rx = ref[f"{ax_h}_{pos}"]
            ry = ref[f"{ax_v}_{pos}"]
            if abs(rx) > max_radius * 1.15 or abs(ry) > max_radius * 1.15:
                continue

            ax.scatter(
                [rx],
                [ry],
                s=ref["size"],
                color=ref["color"],
                edgecolors="white",
                linewidths=1.0,
                marker="*",
                zorder=6,
            )
            ax.annotate(
                ref["name"],
                (rx, ry),
                xytext=(5, -9),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=ref["color"],
                zorder=6,
            )

            if ref["halo_r"] > 0:
                zone_circle = Circle(
                    (rx, ry),
                    ref["halo_r"],
                    fill=False,
                    edgecolor=ref["color"],
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.55,
                    zorder=4,
                )
                ax.add_patch(zone_circle)

        # 5. M31 Radial Track
        mw = refs_df[refs_df["name"] == "Milky Way"].iloc[0]
        m31 = refs_df[refs_df["name"] == "M31"].iloc[0]
        ax.plot(
            [mw[f"{ax_h}_{pos}"], m31[f"{ax_h}_{pos}"]],
            [mw[f"{ax_v}_{pos}"], m31[f"{ax_v}_{pos}"]],
            color="#00FFFF",
            linestyle=":",
            linewidth=1.5,
            zorder=5,
        )

        # Formatting & equal aspect ratio
        ax.axhline(0, color="#333333", linewidth=0.8, zorder=1)
        ax.axvline(0, color="#333333", linewidth=0.8, zorder=1)
        ax.grid(True, color="#242424", linestyle="-", linewidth=0.6, zorder=0)
        ax.set_xlim(-max_radius, max_radius)
        ax.set_ylim(-max_radius, max_radius)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"{ax_h} (Mpc)", fontsize=11)
        ax.set_ylabel(f"{ax_v} (Mpc)", fontsize=11)
        ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=10)

    # Shared Colorbar on the right
    fig.subplots_adjust(left=0.05, right=0.89, top=0.86, bottom=0.12, wspace=0.24)
    cbar_ax = fig.add_axes([0.91, 0.14, 0.016, 0.70])
    cbar = fig.colorbar(scatter_mappable, cax=cbar_ax)
    cbar.set_label(cbar_labels[frame_suffix], fontsize=11, labelpad=8)
    cbar.ax.axhline(0.0, color="black", linewidth=1.2)

    fig.suptitle(
        f"{frame_titles[frame_suffix]}   |   N = {len(sub)} galaxies",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, facecolor=fig.get_facecolor())
        print(f"Saved: {save_path}")

    plt.show()
    plt.close(fig)


# ==========================================
# MAIN EXECUTION (Notebook & Terminal Safe)
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate 2D orthogonal projections with radial velocity colorbar."
    )
    parser.add_argument("--csv", default=INPUT_CSV, help="Input catalogue CSV")
    parser.add_argument(
        "--frame",
        choices=["h", "lg", "res"],
        default="lg",
        help="Coordinate frame: h (Heliocentric), lg (LG Barycentric), res (Hubble Residual)",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=None,
        help="Single max radius cut in Mpc (if omitted, generates 5, 10, 15, and 20 Mpc plots)",
    )
    parser.add_argument(
        "--no-arrows",
        action="store_true",
        help="Hide projected radial velocity arrows (color-only mode)",
    )
    # parse_known_args() ignores Jupyter's --f=... kernel flag
    args, _ = parser.parse_known_args()

    df_main, refs_main = process_data(args.csv)

    radii_to_plot = (
        [args.radius] if args.radius is not None else [5.0, 10.0, 15.0, 20.0]
    )
    for r_cut in radii_to_plot:
        out_file = os.path.join(
            OUTPUT_DIR, f"2D_Projections_{args.frame}_{int(r_cut)}Mpc.png"
        )
        plot_2d_projections(
            df_main,
            refs_main,
            frame_suffix=args.frame,
            max_radius=r_cut,
            show_arrows=not args.no_arrows,
            label_outliers=True,
            save_path=out_file,
        )
