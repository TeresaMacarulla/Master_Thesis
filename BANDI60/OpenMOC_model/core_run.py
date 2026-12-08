###############################################################################
#                          Start with
###############################################################################
# conda activate openmoc-env
# last run: python core_run.py -a 4 -p 2 -s 5 -l 5 -t 4 -i 1000 -c 1e-5

# Example runs:
#
# 1) Run with OpenMOC defaults
#    python core_run.py
# 2) Small/cheap 3D test
#    python core_run.py -a 4 -p 2 -s 0.2 -l 1.0 -t 2 -i 50
# 3) Moderate run
#    python core_run.py -a 8 -p 4 -s 0.1 -l 0.5 -t 4 -i 100 -c 1e-5
# 4) Finer angular resolution
#    python core_run.py -a 16 -p 6 -s 0.1 -l 0.5 -t 4 -i 200 -c 1e-5
# 5) Finer spatial/axial sampling
#    python core_run.py -a 16 -p 6 -s 0.05 -l 0.25 -t 8 -i 300 -c 1e-5

import openmoc
import openmoc.log as log
from openmoc import plotter as plotter
from openmoc.options import Options
from geometry import geometry, ACTIVE_HEIGHT, AXIAL_FSR_HEIGHT
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

###############################################################################
#                          Main Simulation Parameters (default)
###############################################################################
# The most important runtime parameters:
#-t / --num-omp-threads → number of CPU threads used = 1
#-a / --num-azim → number of azimuthal angles = 4
#-s / --azim-spacing → track spacing in cm = 0.1
#-i / --max-iters → maximum number of transport/source iterations = 1000
#-c / --tolerance → convergence tolerance = 1E-5
#-p / --num-polar → number of polar angles, mainly for 3D problems = 6
#-l / --z-spacing → axial ray spacing, also for 3D problems. = 1.5
#-b / --num-threadblocks → Related with GPU : 64 blocks
#-g / --num-threads-per-block → Related with GPU : 64 CUDA threads per block

options = Options()
openmoc.set_line_length(120)

num_threads = options.num_omp_threads
azim_spacing = options.azim_spacing
num_azim = options.num_azim
polar_spacing = options.polar_spacing
num_polar = options.num_polar
tolerance = options.tolerance
max_iters = options.max_iters

###############################################################################
#                          Results file
###############################################################################

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "log"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

###############################################################################
#                          Creating the TrackGenerator
###############################################################################

log.py_printf('NORMAL', 'Initializing the track generator...')

quad = openmoc.GLPolarQuad() # Use Gauss–Legendre quadrature to choose the polar angles and weights.
quad.setNumPolarAngles(num_polar)
quad.setNumAzimAngles(num_azim)

track_generator = openmoc.TrackGenerator3D(geometry, num_azim, num_polar,
                                          azim_spacing, polar_spacing)
track_generator.setQuadrature(quad) # Tell the track generator to use the quadrature we have defined
track_generator.setNumThreads(num_threads)
track_generator.setSegmentFormation(openmoc.OTF_STACKS) # Construct 3D segments on the fly to control memory usage
track_generator.setSegmentationZones([-120.0, 120.0]) 
track_generator.generateTracks()

###############################################################################
#                            Running a Simulation
###############################################################################

solver = openmoc.CPUSolver(track_generator)
solver.setNumThreads(num_threads)
solver.setConvergenceThreshold(tolerance)
solver.computeEigenvalue(max_iters)
solver.printTimerReport()

###############################################################################
#                  Calculate and export axial power distribution
###############################################################################

log.py_printf('NORMAL', 'Calculating axial power distribution...')

# Obtain volume-integrated fission rates for all FSRs

num_fsrs = geometry.getNumFSRs()

fission_rates = np.asarray(
    solver.computeFSRFissionRates(num_fsrs),
    dtype=float
)

if not np.all(np.isfinite(fission_rates)):
    raise ValueError("Non-finite FSR fission rates detected.")
if np.any(fission_rates < 0.0):
    raise ValueError("Negative FSR fission rates detected.")

# Obtain the physical axial boundaries of the active core

active_z_min = -ACTIVE_HEIGHT / 2.0
active_z_max = +ACTIVE_HEIGHT / 2.0

all_z_edges = np.asarray(
    geometry.getUniqueZHeights(True),
    dtype=float
)
all_z_edges = np.unique(all_z_edges)
z_edges = all_z_edges[
    (all_z_edges >= active_z_min) &
    (all_z_edges <= active_z_max)
]

if (
    z_edges.size < 2
    or not np.isclose(z_edges[0], active_z_min)
    or not np.isclose(z_edges[-1], active_z_max)
):
    raise ValueError(
        "The axial FSR mesh does not cover the active core correctly."
    )

widths = np.diff(z_edges)

if np.any(widths <= 0.0):
    raise ValueError("Invalid axial interval widths.")
if not np.allclose(widths, AXIAL_FSR_HEIGHT):
    raise ValueError(
        "The effective axial FSR widths differ from the requested height."
    )

num_axial = len(z_edges) - 1
z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
core_height = z_mid - active_z_min

# Extract axial centroids of fission-producing FSRs

fission_ids = np.flatnonzero(fission_rates > 0.0)

if fission_ids.size == 0:
    raise RuntimeError("No fission-producing FSRs found.")

z_fission = np.empty(fission_ids.size, dtype=float)

for j, fsr_id in enumerate(fission_ids):
    centroid = geometry.getFSRCentroid(int(fsr_id))
    z_fission[j] = centroid.getZ()

active_fission_rates = fission_rates[fission_ids]

if not np.all(np.isfinite(z_fission)):
    raise ValueError("Non-finite FSR centroid coordinates detected.")

if np.any(
    (z_fission < active_z_min) |
    (z_fission > active_z_max)
):
    raise ValueError(
        "Fission-producing FSRs found outside the active core."
    )

# Integrate FSR fission rates over the physical axial intervals

axial_fission_rate, _ = np.histogram(
    z_fission,
    bins=z_edges,
    weights=active_fission_rates
)

fsr_counts, _ = np.histogram(
    z_fission,
    bins=z_edges
)

# Verify conservation of the integrated fission rate
total_fission = np.sum(active_fission_rates)

if not np.isclose(
    np.sum(axial_fission_rate),
    total_fission,
    rtol=1e-10,
    atol=0.0
):
    raise RuntimeError(
        "Fission-rate conservation failed during axial integration."
    )

if np.any(fsr_counts == 0):
    raise RuntimeError(
        "At least one active axial layer contains no fission-producing FSRs."
    )

# Normalize axial power to the mean power per unit core height

axial_rate_density = axial_fission_rate / widths
mean_rate_density = total_fission / ACTIVE_HEIGHT
normalized_power = axial_rate_density / mean_rate_density
weighted_mean = (
    np.sum(normalized_power * widths) / ACTIVE_HEIGHT
)

if not np.isclose(weighted_mean, 1.0):
    raise RuntimeError("Axial power normalization failed.")

# Export the axial power distribution

tag = (
    f"a{num_azim}_p{num_polar}_"
    f"s{azim_spacing:g}_l{polar_spacing:g}_"
    f"dz{AXIAL_FSR_HEIGHT:g}"
).replace(".", "p")

FISSION_DIR = LOG_DIR / "fission"
FISSION_DIR.mkdir(parents=True, exist_ok=True)

output_file = (
    FISSION_DIR / f"axial_power_openmoc_{tag}.csv"
)

data = np.column_stack((
    z_edges[:-1],
    z_edges[1:],
    z_mid,
    core_height,
    axial_fission_rate,
    normalized_power,
    fsr_counts
))

np.savetxt(
    output_file,
    data,
    delimiter=",",
    header=(
        "z_lower_cm,z_upper_cm,z_mid_cm,"
        "core_height_cm,fission_rate,"
        "normalized_axial_power,fsr_count"
    ),
    comments="",
    fmt=[
        "%.8f", "%.8f", "%.8f", "%.8f",
        "%.12e", "%.12e", "%d"
    ]
)

log.py_printf(
    'NORMAL',
    'Axial power distribution written to %s',
    str(output_file)
)

###############################################################################
#                             Generating Plots
###############################################################################

#openmoc.log.py_printf('NORMAL', 'Plotting data...')
#plotter.plot_quadrature(solver)

#fig = plotter.plot_tracks(track_generator, get_figure=True, plot_3D=True)
#fig.savefig(PLOTS_DIR / "tracks_3D.pdf", bbox_inches="tight")
#plt.close(fig)

#fig = plotter.plot_tracks(track_generator, get_figure=True)
#fig.savefig(PLOTS_DIR / "tracks_2D.pdf", bbox_inches="tight")
#plt.close(fig)

#fig = plotter.plot_segments(track_generator, get_figure=True, plot_3D=True)
#fig.savefig(PLOTS_DIR / "segments_3D.pdf", bbox_inches="tight")
#plt.close(fig)

#fig = plotter.plot_segments(track_generator, get_figure=True)
#fig.savefig(PLOTS_DIR / "segments_2D.pdf", bbox_inches="tight")
#plt.close(fig)

#plotter.plot_materials(geometry, gridsize=500, plane='xy', offset=0.)
#plotter.plot_cells(geometry, gridsize=500, plane='xy', offset=0.)

#fig = plotter.plot_flat_source_regions(geometry, gridsize=1000, plane='xy', centroids=True, get_figure=True)
#fig.savefig(PLOTS_DIR / "FSR_xy.pdf", bbox_inches="tight")
#plt.close(fig)

#fig = plotter.plot_flat_source_regions(geometry, gridsize=1000, plane='xz', centroids=True, get_figure=True)
#fig.savefig(PLOTS_DIR / "FSR_xz.pdf", bbox_inches="tight")
#plt.close(fig)

#fig = plotter.plot_fission_rates(solver, norm=True, gridsize=1000, plane='xy', get_figure=True)
#fig.savefig(PLOTS_DIR / "fission_rates_xy.pdf", bbox_inches="tight")
#plt.close(fig)

#plotter.plot_spatial_fluxes(solver, energy_groups=[1,2,3,4,5,6,7], plane='xy', offset=0.)
#plotter.plot_energy_fluxes(solver, fsrs=range(geometry.getNumFSRs()))

openmoc.log.py_printf('TITLE', 'Finished')
