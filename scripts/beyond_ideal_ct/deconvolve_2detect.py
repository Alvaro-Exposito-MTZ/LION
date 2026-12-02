# Deconvolved 2DeteCT: LION's pre-processed dataset, made from the raw
# sinograms deconvolved with the PRF of each mode.
# Based on 2detect.ipynb from Graas & Lucka (2025),
# https://github.com/adriaangraas/scintillatordecorrelator
#
# Each raw sinogram (1912 pixels) is deconvolved row by row, and then goes
# through the same steps as LION's pre_process_2deteCT.py (pre_process_slice):
# detector shift, sum of pixel pairs (1912 -> 956), last angle removed.
# Flat, dark and reconstruction are saved as LION does, not deconvolved.
# The result has the same structure as LION's, so the deteCT data loader reads
# it with path_to_dataset = processed/2detect_deconvolved.
#
# Usage:
#   python deconvolve_2detect.py [first] [last] [modes]
#   python deconvolve_2detect.py                  (detector 2: slices 2831-5000, modes 1, 2, 3)
#   python deconvolve_2detect.py 4200 4210 2      (slices 4200-4210, mode 2)
#   python deconvolve_2detect.py 4200 4210 1 2    (slices 4200-4210, modes 1 and 2)
#
# Needs the raw 2DeteCT data in LION_DATA_PATH/raw/2detect and the kernels of
# scintillator_decorrelator.py in LION_RESULTS_PATH/scintillator_decorrelator.

# %% Imports
import importlib
import sys
import json
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from LION.utils import paths
from scintillator_utils import Deconvolve1D

# LION's 2DeteCT pre-processing (its folder name starts with a digit, so it is
# imported by name)
pre_process = importlib.import_module("LION.data_loaders.2deteCT.pre_process_2deteCT")

# %% Settings
# Detector 2 by default: slices 2831-5000
first_slice = int(sys.argv[1]) if len(sys.argv) > 1 else 2831
last_slice = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
modes = [int(m) for m in sys.argv[3:]] if len(sys.argv) > 3 else [1, 2, 3]

raw_folder_path = paths.data_path("raw/2detect")
processed_folder_path = paths.data_path("processed/2detect_deconvolved")
kernel_folder = paths.results_path("scintillator_decorrelator")


# %% Functions
def deconvolve_sinogram(sinogram, deconvolve):
    """Deconvolve each row (angle) of the sinogram along the detector."""
    deconvolved = np.empty_like(sinogram)
    for r in range(sinogram.shape[0]):
        deconvolved[r] = deconvolve(sinogram[r])
    return deconvolved


def deconvolve_slice(settings, slice_index, mode_index, deconvolve):
    """LION's pre_process_slice, with the sinogram deconvolved first."""
    formatted_slice_index = pre_process.format_slice_index(slice_index)
    formatted_mode = pre_process.format_mode_index(mode_index)
    folder_savepath = processed_folder_path.joinpath(
        f"{formatted_slice_index}/{formatted_mode}"
    )
    if folder_savepath.is_dir():
        print(f"{folder_savepath} already exists, passing...")
        return

    path_to_mode = raw_folder_path.joinpath(f"{formatted_slice_index}/{formatted_mode}")

    reconstruction = imageio.imread(path_to_mode.joinpath("reconstruction.tif"))
    sinogram = imageio.imread(path_to_mode.joinpath("sinogram.tif")).astype("float64")
    flat1 = imageio.imread(path_to_mode.joinpath("flat1.tif")).astype("float32")
    flat2 = imageio.imread(path_to_mode.joinpath("flat2.tif")).astype("float32")
    dark = imageio.imread(path_to_mode.joinpath("dark.tif")).astype("float32")
    flat = np.mean(np.array([flat1, flat2]), axis=0)

    # The only change to LION's pre-processing: the deconvolution
    sinogram = deconvolve_sinogram(sinogram, deconvolve).astype("float32")

    # From here, as in pre_process_slice
    sinogram = pre_process.correct_detector_shift(sinogram, slice_index, settings)
    flat = pre_process.correct_detector_shift(flat, slice_index, settings)
    dark = pre_process.correct_detector_shift(dark, slice_index, settings)

    detector_subsampling = settings["detector"]["subsampling"]
    sinogram = (
        (sinogram[:, 0::detector_subsampling] + sinogram[:, 1::detector_subsampling])
    )[:-1, :]
    dark = dark[0, 0::detector_subsampling] + dark[0, 1::detector_subsampling]
    flat = flat[0, 0::detector_subsampling] + flat[0, 1::detector_subsampling]

    folder_savepath.mkdir(exist_ok=True, parents=True)

    assert np.shape(sinogram) == (3600, 956)
    np.save(folder_savepath.joinpath("sinogram.npy"), sinogram)
    np.save(folder_savepath.joinpath("dark.npy"), dark)
    np.save(folder_savepath.joinpath("flat.npy"), flat)
    np.save(folder_savepath.joinpath("reconstruction.npy"), reconstruction)
    if mode_index == 2:
        segmentation = np.array(
            imageio.imread(path_to_mode.joinpath("segmentation.tif"))
        )
        np.save(folder_savepath.joinpath("segmentation.npy"), segmentation)


# %% Settings file and data record, as LION writes them
processed_folder_path.mkdir(exist_ok=True, parents=True)
pre_process.write_settings(processed_folder_path.joinpath("scan_settings.json"))
settings = dict(json.load(open(processed_folder_path.joinpath("scan_settings.json"))))
shutil.copy(
    Path(pre_process.__file__).parent.joinpath("default_data_records.csv"),
    processed_folder_path.joinpath("default_data_records.csv"),
)

# %% Deconvolve every slice, with the kernel of its mode
for mode_index in modes:
    kernel = np.load(kernel_folder.joinpath(f"mode{mode_index}/kernel.npy"))
    print(f"Mode {mode_index}, kernel:", np.round(kernel, 3))
    deconvolve = Deconvolve1D(kernel)
    for slice_index in tqdm(range(first_slice, last_slice + 1)):
        deconvolve_slice(settings, slice_index, mode_index, deconvolve)
