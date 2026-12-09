"""Compare axial fission-rate profiles from OpenMC and one or more OpenMOC runs.

Both CSV formats contain physical axial boundaries, midpoints, core height,
integrated fission rate and normalized axial power. OpenMC additionally
contains std_dev; OpenMOC may contain fsr_count.

Modes: normalized (shape), raw (solver-specific units), absolute_power
(estimated MW per axial interval at a user-specified total fission power).
"""

from pathlib import Path
import sys
import re

import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# SETTINGS
# =============================================================================

ACTIVE_Z_MIN = -100.0  # cm
ACTIVE_Z_MAX = 100.0   # cm

OPENMC_PATTERN = "axial_power_openmc_*.csv"
OPENMOC_PATTERN = "axial_power_openmoc_a4_p2_s2p5_l*_dz5.csv"

PROFILE_MODE = "absolute_power"  # "normalized", "raw", or "absolute_power"
TOTAL_FISSION_POWER_MW = 1e-2  # Set a positive value for absolute_power mode
RAW_LOG_SCALE = True  # False for a linear horizontal axis in raw mode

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

def moc_sort_key(path):
    match = re.fullmatch(
        r"axial_power_openmoc_a([0-9]+)_p([0-9]+)_s([0-9]+(?:p[0-9]+)?)_"
        r"l([0-9]+(?:p[0-9]+)?)_dz([0-9]+(?:p[0-9]+)?)", path.stem
    )
    if match is None:
        raise ValueError(f"Unexpected OpenMOC filename: {path.name}")
    return tuple(float(value.replace("p", ".")) for value in match.groups())


def find_openmoc_files(folder, pattern):
    matches = sorted(folder.glob(pattern), key=moc_sort_key)
    if not matches:
        raise FileNotFoundError(f"No OpenMOC files matching {pattern!r} in {folder}")
    return matches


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

    if data.size == 0:
        raise ValueError(f"Empty axial profile: {path.name}")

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

    return core_height, fission_rate, z_edges

# =============================================================================
# MAIN
# =============================================================================

def profile_values(rates, edges):
    if PROFILE_MODE == "normalized":
        return normalize_integrated_axial_rates(rates, np.diff(edges))
    if PROFILE_MODE == "raw":
        return rates.copy()
    if PROFILE_MODE == "absolute_power":
        if (TOTAL_FISSION_POWER_MW is None
                or not np.isfinite(TOTAL_FISSION_POWER_MW)
                or TOTAL_FISSION_POWER_MW <= 0):
            raise ValueError("Set TOTAL_FISSION_POWER_MW to a positive value.")
        return TOTAL_FISSION_POWER_MW * rates / rates.sum()
    raise ValueError(f"Unknown PROFILE_MODE: {PROFILE_MODE}")


def main():
    try:
        openmc_file = find_single_file(
            OPENMC_LOG_DIR, OPENMC_PATTERN, "OpenMC axial-power"
        )
        openmoc_files = find_openmoc_files(OPENMOC_LOG_DIR, OPENMOC_PATTERN)

        print("Files selected")
        print("--------------")
        print(f"OpenMC : {openmc_file}")
        for path in openmoc_files:
            print(f"OpenMOC: {path}")
        print()

        mc_height, mc_rates, mc_edges = read_axial_profile(openmc_file)
        mc_power = profile_values(mc_rates, mc_edges)
        profiles = []
        prefix = "axial_power_openmoc_"
        for path in openmoc_files:
            height, rates, edges = read_axial_profile(path)
            if (mc_edges.shape != edges.shape
                    or not np.allclose(mc_edges, edges)):
                raise ValueError(f"Axial mesh mismatch: {path.name}")
            label = path.stem[len(prefix):]
            profiles.append((label, height, rates, profile_values(rates, edges)))

        if PROFILE_MODE == "raw" and RAW_LOG_SCALE:
            if np.any(mc_power <= 0) or any(np.any(p[3] <= 0) for p in profiles):
                raise ValueError("Logarithmic raw axis requires positive rates; set RAW_LOG_SCALE=False.")

        # Encode the selection and plotting mode in both output filenames.
        study_tag = Path(OPENMOC_PATTERN).stem[len(prefix):].replace("*", "ALL")
        output_tag = f"{study_tag}_{PROFILE_MODE}"
        OUTPUT_PDF = PLOTS_DIR / f"axial_power_{output_tag}.pdf"
        OUTPUT_LOG = PLOTS_DIR / f"plot_info_{output_tag}.log"

        xlabel = {
            "normalized": "Normalized axial power",
            "raw": "Raw integrated fission tally (solver-specific units)",
            "absolute_power": "Estimated fission power per axial interval [MW]",
        }[PROFILE_MODE]
        lines = [
            "Axial profile summary", "---------------------",
            f"Profile mode           : {PROFILE_MODE}",
            f"OpenMC file            : {openmc_file.name}",
            f"OpenMC axial intervals : {len(mc_height)}",
            f"Axial width min / max  : {np.diff(mc_edges).min():g} / {np.diff(mc_edges).max():g} cm",
            f"OpenMC raw tally sum   : {mc_rates.sum():.12e}",
            f"OpenMC maximum plotted : {mc_power.max():.12e}",
            f"OpenMOC configurations : {len(profiles)}",
        ]
        if PROFILE_MODE == "raw":
            lines.append("Raw values have different solver source normalizations; cross-code errors are not meaningful.")
        elif PROFILE_MODE == "absolute_power":
            lines.append(f"Assumed total fission power [MW]: {TOTAL_FISSION_POWER_MW:g}")
            lines.append("Constant energy per fission assumed; equal total power imposed for each run.")

        fig, ax = plt.subplots(figsize=(7.2, 7.2))
        ax.plot(mc_power, mc_height, color="black", marker="o", markersize=4,
                linewidth=1.7, label="OpenMC")
        markers = ["s", "^", "D", "v", "P", "X"]
        for i, (label, height, rates, power) in enumerate(profiles):
            ax.plot(power, height, marker=markers[i % len(markers)], markersize=3.5,
                    linewidth=1.5, label=f"OpenMOC ({label})")
            lines.extend([
                "", f"OpenMOC ({label})", "---------------------",
                f"OpenMOC axial intervals: {len(height)}",
                f"OpenMOC raw tally sum  : {rates.sum():.12e}",
                f"OpenMOC maximum plotted: {power.max():.12e}",
            ])
            if PROFILE_MODE != "raw":
                difference = power - mc_power
                max_index = np.argmax(np.abs(difference))
                lines.extend([
                    "OpenMOC vs OpenMC",
                    f"MAE                    : {np.mean(np.abs(difference)):.6e}",
                    f"RMSE                   : {np.sqrt(np.mean(difference**2)):.6e}",
                    f"Maximum absolute error : {np.abs(difference[max_index]):.6e}",
                    f"Height of maximum error: {mc_height[max_index]:.2f} cm",
                ])

        if PROFILE_MODE == "raw" and RAW_LOG_SCALE:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("Core Height [cm]", fontsize=13)
        ax.set_ylim(0.0, ACTIVE_Z_MAX - ACTIVE_Z_MIN)
        ax.grid(True, alpha=0.3)
        ax.set_title("BANDI-60 axial power distribution" if PROFILE_MODE != "raw"
                     else "BANDI-60 raw axial fission tallies", fontsize=14)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUTPUT_PDF, format="pdf", bbox_inches="tight")
        OUTPUT_LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"PDF written to: {OUTPUT_PDF}")
        plt.show()
        plt.close(fig)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
