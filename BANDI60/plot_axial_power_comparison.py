"""
Compare normalized axial power distributions from OpenMC and OpenMOC.

Expected directory structure
----------------------------
BANDI60/
├── plot_axial_power_comparison.py
├── OpenMC_model/
│   └── log/
│       └── axial_power_openmc_*.csv
├── OpenMOC_model/
│   └── log/
|       └── fission/
│           └── axial_power_openmoc_*.csv
└── plots/
    └── axial_power_comparison.pdf

OpenMC expected columns
-----------------------
z_lower_cm,z_upper_cm,z_mid_cm,core_height_cm,
fission_rate,std_dev,normalized_axial_power

OpenMOC expected columns
------------------------
fsr_id,x_cm,y_cm,z_cm,volume_cm3,fission_rate

The plot orientation follows Kim et al. (2024), Fig. 20:
    x-axis: normalized axial power
    y-axis: core height [cm]
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# SETTINGS
# =============================================================================

ACTIVE_Z_MIN = -100.0  # cm
ACTIVE_Z_MAX = 100.0   # cm

OPENMC_PATTERN = "axial_power_openmc_*.csv"
OPENMOC_PATTERN = "axial_power_openmoc_a4_p2_s2p5_l*_dz5.csv"


# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

OPENMC_LOG_DIR = BASE_DIR / "OpenMC_model" / "log"
OPENMOC_LOG_DIR = BASE_DIR / "OpenMOC_model" / "log" / "fission"

PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# HELPERS
# =============================================================================

def find_single_file(folder, pattern, label):
    """Return the only matching file in folder; fail clearly otherwise."""
    if not folder.exists():
        raise FileNotFoundError(f"{label} log folder does not exist:\n{folder}")

    matches = sorted(folder.glob(pattern))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No {label} file matching '{pattern}' was found in:\n{folder}"
        )

    if len(matches) > 1:
        files = "\n".join(f"  - {path.name}" for path in matches)
        raise RuntimeError(
            f"Expected exactly one {label} file, but found {len(matches)}:\n{files}"
        )

    return matches[0]

def load_named_csv(path):
    """Load a CSV with a header row and preserve column names."""
    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        dtype=float,
        encoding="utf-8",
    )
    return np.atleast_1d(data)

def require_columns(data, required, path):
    """Check that all required named columns are present."""
    available = set(data.dtype.names or ())
    missing = [name for name in required if name not in available]

    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {missing}\n"
            f"Available columns: {sorted(available)}"
        )

def normalize_integrated_axial_rates(rates, widths):
    """
    Convert integrated fission rate per axial interval into relative axial power.

    First divide by interval width to obtain a quantity proportional to
    power per unit core height. Then normalize by the height-weighted mean.
    """
    rates = np.asarray(rates, dtype=float)
    widths = np.asarray(widths, dtype=float)

    if rates.shape != widths.shape:
        raise ValueError("rates and widths must have identical shapes.")

    if np.any(widths <= 0.0):
        raise ValueError("All axial widths must be positive.")

    axial_rate_density = rates / widths
    weighted_mean = np.sum(axial_rate_density * widths) / np.sum(widths)

    if not np.isfinite(weighted_mean) or weighted_mean <= 0.0:
        raise ValueError("Cannot normalize: non-positive mean fission rate.")

    return axial_rate_density / weighted_mean

# =============================================================================
# AXIAL POWER PROFILE READER
# =============================================================================

def read_axial_profile(path):
    """
    Read an axially integrated fission-rate distribution
    from either OpenMC or OpenMOC.

    The physical axial interval boundaries are explicitly
    defined in the CSV file.
    """

    data = load_named_csv(path)

    require_columns(
        data,
        [
            "z_lower_cm",
            "z_upper_cm",
            "z_mid_cm",
            "core_height_cm",
            "fission_rate",
            "normalized_axial_power",
        ],
        path,
    )

    # Sort intervals from bottom to top
    order = np.argsort(data["z_lower_cm"])

    z_lower = np.asarray(
        data["z_lower_cm"][order], dtype=float
    )
    z_upper = np.asarray(
        data["z_upper_cm"][order], dtype=float
    )
    z_mid = np.asarray(
        data["z_mid_cm"][order], dtype=float
    )
    core_height = np.asarray(
        data["core_height_cm"][order], dtype=float
    )
    fission_rate = np.asarray(
        data["fission_rate"][order], dtype=float
    )
    stored_power = np.asarray(
        data["normalized_axial_power"][order],
        dtype=float
    )

    # Validate the axial mesh and fission rates

    for values in (z_lower, z_upper, z_mid, core_height, fission_rate, stored_power):
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Non-finite values detected in {path.name}"
            )

    widths = z_upper - z_lower

    if np.any(widths <= 0.0):
        raise ValueError(
            f"Invalid axial interval widths in {path.name}"
        )

    if not np.allclose(z_lower[1:], z_upper[:-1]):
        raise ValueError(
            f"Non-contiguous axial intervals in {path.name}"
        )

    if (
        not np.isclose(z_lower[0], ACTIVE_Z_MIN)
        or not np.isclose(z_upper[-1], ACTIVE_Z_MAX)
    ):
        raise ValueError(
            f"Axial mesh does not cover the active core "
            f"in {path.name}"
        )

    if not np.allclose(
        z_mid, 0.5 * (z_lower + z_upper)
    ):
        raise ValueError(
            f"Inconsistent axial midpoints in {path.name}"
        )

    if not np.allclose(
        core_height, z_mid - ACTIVE_Z_MIN
    ):
        raise ValueError(
            f"Inconsistent core-height coordinates in {path.name}"
        )

    if np.any(fission_rate < 0.0):
        raise ValueError(
            f"Negative fission rates in {path.name}"
        )

    # Recompute and verify the normalization

    normalized_power = normalize_integrated_axial_rates(
        fission_rate,
        widths,
    )
    max_difference = np.max(
        np.abs(stored_power - normalized_power)
    )

    if max_difference > 1.0e-8:
        raise ValueError(
            f"Stored normalization is inconsistent in {path.name}. "
            f"Maximum difference: {max_difference:.3e}"
        )

    # Physical axial boundaries
    z_edges = np.concatenate(
        ([z_lower[0]], z_upper)
    )

    return core_height, normalized_power, z_edges

# =============================================================================
# MAIN
# =============================================================================

def main():
    try:
        openmc_file = find_single_file(
            OPENMC_LOG_DIR,
            OPENMC_PATTERN,
            "OpenMC axial-power",
        )

        openmoc_file = find_single_file(
            OPENMOC_LOG_DIR,
            OPENMOC_PATTERN,
            "OpenMOC FSR-fission",
        )

        print("Files selected")
        print("--------------")
        print(f"OpenMC : {openmc_file}")
        print(f"OpenMOC: {openmoc_file}")
        print()

        mc_height, mc_power, mc_edges = read_axial_profile(openmc_file)
        moc_height, moc_power, moc_edges = read_axial_profile(openmoc_file)

        # Verify that both simulations use the same axial mesh
        if (
            mc_edges.shape != moc_edges.shape
            or not np.allclose(mc_edges, moc_edges)
        ):
            raise ValueError(
                "OpenMC and OpenMOC axial meshes are different."
            )

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    moc_label = openmoc_file.stem
    prefix = "axial_power_openmoc_"
    if moc_label.startswith(prefix):
        moc_label = moc_label[len(prefix):]

    # Generate output filename from the OpenMOC discretization parameters
    OUTPUT_FILENAME = f"axial_power_{moc_label}.pdf"
    OUTPUT_PDF = PLOTS_DIR / OUTPUT_FILENAME

    LOG_FILENAME = f"plot_info_{moc_label}.log"
    OUTPUT_LOG = PLOTS_DIR / LOG_FILENAME

    # Quantitative comparison

    difference = moc_power - mc_power
    mae = np.mean(np.abs(difference))
    rmse = np.sqrt(np.mean(difference**2))
    max_abs_error = np.max(np.abs(difference))
    max_error_index = np.argmax(np.abs(difference))

    # Export axial profile summary to log file

    log_content = (
        "Axial profile summary\n"
        "---------------------\n"
        f"OpenMC axial intervals : {len(mc_height)}\n"
        f"OpenMOC axial intervals: {len(moc_height)}\n"
        f"Axial interval width   : {np.diff(mc_edges).min():.2f} cm\n"
        f"OpenMC maximum power   : {mc_power.max():.6f}\n"
        f"OpenMOC maximum power  : {moc_power.max():.6f}\n"
        "\n"
        "OpenMOC vs OpenMC\n"
        "------------------\n"
        f"MAE                    : {mae:.6e}\n"
        f"RMSE                   : {rmse:.6e}\n"
        f"Maximum absolute error : {max_abs_error:.6e}\n"
        f"Height of maximum error: {mc_height[max_error_index]:.2f} cm\n"
    )

    OUTPUT_LOG.write_text(log_content, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 7.2))

    # Match Kim et al. Fig. 20 orientation:
    # x = normalized axial power, y = core height
    ax.plot(
        mc_power,
        mc_height,
        marker="o",
        markersize=4,
        linewidth=1.7,
        label="OpenMC",
    )

    ax.plot(
        moc_power,
        moc_height,
        marker="s",
        markersize=4,
        linewidth=1.7,
        label=f"OpenMOC ({moc_label})",
    )

    ax.set_xlabel("Normalized axial power", fontsize=13)
    ax.set_ylabel("Core Height [cm]", fontsize=13)
    ax.set_ylim(0.0, ACTIVE_Z_MAX - ACTIVE_Z_MIN)
    ax.grid(True, alpha=0.3)
    ax.set_title("BANDI-60 axial power distribution", fontsize=14)
    ax.legend(fontsize=10)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_PDF,
        format="pdf",
        bbox_inches="tight",
    )

    print(f"PDF written to: {OUTPUT_PDF}")

    plt.show()


if __name__ == "__main__":
    main()
