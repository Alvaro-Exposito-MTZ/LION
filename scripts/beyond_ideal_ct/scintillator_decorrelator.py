# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Alvaro Exposito Martinez
# =============================================================================
# 1D PRF estimation and deconvolution of 2DeteCT sinograms.
# Based on 2detect.ipynb from Graas & Lucka (2025),
# https://github.com/adriaangraas/scintillatordecorrelator

# %% Imports
import astra
import numpy as np
import matplotlib.pyplot as plt
import tifffile

from LION.utils import paths
from scintillator_utils import estimate_autocorrelation
from scintillator_utils import solve_kernel
from scintillator_utils import Deconvolve1D

# %% Settings
DIR = paths.data_path("raw/2detect")
save_folder = paths.results_path("scintillator_decorrelator")
save_folder.mkdir(parents=True, exist_ok=True)

slices = range(4200, 4500)
mode = 3
# Use the kernel estimated in another mode (e.g. 3). None = estimate it with this mode
kernel_from_mode = None

# Region without object (the sinogram has 1912 columns)
estimation_region = (slice(1000, 3000), slice(1850, 1912))

# CGLS reconstruction of one slice (on the CPU, so small and with a quarter of the angles)
recon_slice = 4200
recon_size = 512
angle_step = 4
cgls_iterations = 15


# %% Functions
def load_sinogram(slice_num, mode):
    """Load the raw sinogram.tif of one slice and one mode."""
    path = DIR.joinpath(f"slice{slice_num:05d}/mode{mode}/sinogram.tif")
    return tifffile.imread(path).astype(np.float64)


def cgls_reconstruction(sinogram, flat, dark):
    """CGLS reconstruction of a raw 2DeteCT sinogram with ASTRA on the CPU."""
    # flat and dark field correction and log, as LION's pre-processing.
    # The last angle is the same as the first one, so we remove it.
    # Signals below 1 count are set to 1, as LION's min_counts in sinogram_add_noise
    sinogram = np.clip(sinogram[:-1] - dark, 1, None) / (flat - dark)
    sinogram = -np.log(sinogram)
    sinogram = sinogram[::angle_step]

    # 2DeteCT fan-beam geometry (deteCT.get_default_geometry), in voxels
    SOD = 431.019989
    SDD = 529.000488
    pixel_size = 0.0748
    n_pixels = sinogram.shape[1]
    FOV_width = pixel_size * n_pixels * SOD / SDD
    scale = recon_size / FOV_width
    angles = np.linspace(0, 2 * np.pi, 3600, endpoint=False)[::angle_step]

    vol_geom = astra.create_vol_geom(recon_size, recon_size)
    proj_geom = astra.create_proj_geom(
        "fanflat",
        pixel_size * scale,
        n_pixels,
        angles,
        SOD * scale,
        (SDD - SOD) * scale,
    )
    projector = astra.create_projector("line_fanflat", proj_geom, vol_geom)
    sinogram_id = astra.data2d.create("-sino", proj_geom, sinogram)
    recon_id = astra.data2d.create("-vol", vol_geom, 0)

    cfg = astra.astra_dict("CGLS")
    cfg["ProjectorId"] = projector
    cfg["ProjectionDataId"] = sinogram_id
    cfg["ReconstructionDataId"] = recon_id
    algorithm = astra.algorithm.create(cfg)
    astra.algorithm.run(algorithm, cgls_iterations)
    return astra.data2d.get(recon_id)


# %% 1. Load the region without object
# one slice at a time: all slices together do not fit in memory
prf_estimation_data = []
for s in slices:
    sinogram = load_sinogram(s, mode)
    prf_estimation_data.append(sinogram[estimation_region])
prf_estimation_data = np.stack(prf_estimation_data)
print(f"(Slices, Rows, Columns) = {prf_estimation_data.shape}")

# %% 2. Estimate the PRF
C_est = estimate_autocorrelation(prf_estimation_data, 21)[np.newaxis, :]
if kernel_from_mode is None:
    h_est = solve_kernel(C_est)
    h_est /= np.sum(h_est)
    kernel_title = "Estimated kernel"
else:
    kernel_file = save_folder.joinpath(f"mode{kernel_from_mode}/kernel.npy")
    h_est = np.load(kernel_file)[np.newaxis, :]
    kernel_title = f"Kernel of mode {kernel_from_mode}"
print(f"{kernel_title}:", np.round(h_est[0], 3))

# %% 3. Deconvolve all slices and keep the same region to check it
deconvolve = Deconvolve1D(h_est[0])
deconvolved_region = []
for s in slices:
    sinogram = load_sinogram(s, mode)
    deconvolved = np.empty_like(sinogram)
    for r in range(sinogram.shape[0]):
        deconvolved[r] = deconvolve(sinogram[r])
    deconvolved_region.append(deconvolved[estimation_region])
    if s == slices[0]:
        first_sinogram = sinogram
        first_deconvolved = deconvolved
deconvolved_region = np.stack(deconvolved_region)

# %% 4. Check: the new correlation should only have the centre
C2 = estimate_autocorrelation(deconvolved_region, 21)[np.newaxis, :]
h_deconv = solve_kernel(C2)
h_deconv /= np.sum(h_deconv)
print("Correlation before:", np.round(C_est[0] / C_est[0, 10], 3))
print("Correlation after: ", np.round(C2[0] / C2[0, 10], 3))

# %% 5. Figures, as in 2detect.ipynb (one folder per mode)
mode_folder = save_folder.joinpath(f"mode{mode}")
if kernel_from_mode is not None:
    mode_folder = save_folder.joinpath(f"mode{mode}_kernel_mode{kernel_from_mode}")
mode_folder.mkdir(exist_ok=True)

plt.figure(figsize=(8, 8))
plt.title(f"Sinogram of slice {slices[0]} and the estimation region")
plt.imshow(first_sinogram, aspect="auto")
rows, cols = estimation_region
plt.gca().add_patch(
    plt.Rectangle(
        (cols.start, rows.start),
        cols.stop - cols.start,
        rows.stop - rows.start,
        fill=False,
        edgecolor="red",
    )
)
plt.colorbar()
plt.savefig(mode_folder.joinpath("1_sinogram_region.png"))
plt.show()

plt.figure(figsize=(20, 3))
plt.title("Estimated autocorrelation")
plt.imshow(C_est, vmin=0.0)
plt.colorbar(orientation="horizontal")
plt.savefig(mode_folder.joinpath("2_autocorrelation.png"))
plt.show()

plt.figure()
plt.title(kernel_title)
plt.imshow(h_est, vmin=0.0)
plt.colorbar(orientation="horizontal")
plt.savefig(mode_folder.joinpath("3_kernel.png"))
plt.show()

plt.figure(figsize=(20, 20))
plt.title("Deconvolved - original")
plt.imshow((first_deconvolved - first_sinogram)[:200, :600])
plt.colorbar()
plt.savefig(mode_folder.joinpath("4_deconvolved_minus_original.png"))
plt.show()

plt.figure(figsize=(20, 3))
plt.title("New correlation")
plt.imshow(C2)
plt.colorbar(orientation="horizontal")
plt.savefig(mode_folder.joinpath("5_new_autocorrelation.png"))
plt.show()

plt.figure()
plt.title("New kernel")
plt.imshow(h_deconv)
plt.colorbar(orientation="horizontal")
plt.savefig(mode_folder.joinpath("6_new_kernel.png"))
plt.show()

np.save(mode_folder.joinpath("kernel.npy"), h_est[0])

# %% 6. Reconstruct one slice, without and with deconvolution
folder = DIR.joinpath(f"slice{recon_slice:05d}/mode{mode}")
flat1 = tifffile.imread(folder.joinpath("flat1.tif")).astype(np.float64)
flat2 = tifffile.imread(folder.joinpath("flat2.tif")).astype(np.float64)
flat = ((flat1 + flat2) / 2)[0]
dark = tifffile.imread(folder.joinpath("dark.tif")).astype(np.float64)[0]

sinogram = load_sinogram(recon_slice, mode)
deconvolved = np.empty_like(sinogram)
for r in range(sinogram.shape[0]):
    deconvolved[r] = deconvolve(sinogram[r])

recon = cgls_reconstruction(sinogram, flat, dark)
recon_deconvolved = cgls_reconstruction(deconvolved, flat, dark)

vmax = np.percentile(recon, 99.9)
difference = recon_deconvolved - recon
dmax = np.percentile(np.abs(difference), 99.9)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(recon, cmap="gray", vmin=0, vmax=vmax)
axes[0].set_title("Without deconvolution")
axes[1].imshow(recon_deconvolved, cmap="gray", vmin=0, vmax=vmax)
axes[1].set_title("With deconvolution")
axes[2].imshow(difference, cmap="gray", vmin=-dmax, vmax=dmax)
axes[2].set_title("With - without (grey = 0)")
for ax in axes:
    ax.axis("off")
fig.suptitle(f"Slice {recon_slice}, mode {mode}, CGLS {cgls_iterations} iterations")
plt.savefig(mode_folder.joinpath("7_reconstructions.png"))
plt.show()

# Line profile through the middle of the image
plt.figure()
plt.plot(recon[recon_size // 2], label="without")
plt.plot(recon_deconvolved[recon_size // 2], label="with")
plt.xlabel("Pixel")
plt.title(f"Line profile, mode {mode}")
plt.legend()
plt.savefig(mode_folder.joinpath("8_line_profile.png"))
plt.show()
