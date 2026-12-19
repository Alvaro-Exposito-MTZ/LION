# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Alvaro Exposito Martinez
# =============================================================================
# LION's pre-processing of 2DeteCT (pre_process_2deteCT.py) for a range of slices.
# LION's script goes over slices 1-5000 and stops at the first slice that is not
# downloaded. This one calls the same function (pre_process_slice) on a range.
#
# Usage:
#   python preprocess_2detect.py [first] [last]
#   python preprocess_2detect.py              (detector 2: slices 2831-5000)
#   python preprocess_2detect.py 4200 4210    (slices 4200-4210)
#   python preprocess_2detect.py chosen       (the slices of slices_2detect.py)
#   python preprocess_2detect.py test50       (test_slices_50 of slices_2detect.py)
#   python preprocess_2detect.py validation   (validation and calibration slices)
#
# Needs the raw 2DeteCT data in LION_DATA_PATH/raw/2detect.

# %% Imports
import importlib
import sys
import json
import shutil
from pathlib import Path

from tqdm import tqdm

from LION.utils import paths
from slices_2detect import (
    calibration_slices,
    test_slices,
    test_slices_50,
    train_slices,
    validation_slices,
)

# LION's 2DeteCT pre-processing (its folder name starts with a digit, so it is
# imported by name)
pre_process = importlib.import_module("LION.data_loaders.2deteCT.pre_process_2deteCT")

# %% Settings
# Detector 2 by default: slices 2831-5000
if len(sys.argv) > 1 and sys.argv[1] == "chosen":
    slices = train_slices + test_slices
elif len(sys.argv) > 1 and sys.argv[1] == "test50":
    slices = test_slices_50
elif len(sys.argv) > 1 and sys.argv[1] == "validation":
    slices = validation_slices + calibration_slices
else:
    first_slice = int(sys.argv[1]) if len(sys.argv) > 1 else 2831
    last_slice = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    slices = list(range(first_slice, last_slice + 1))

raw_folder_path = paths.data_path("raw/2detect")
processed_folder_path = paths.data_path("processed/2detect")

# %% Settings file and data record, as LION writes them
processed_folder_path.mkdir(exist_ok=True, parents=True)
pre_process.write_settings(processed_folder_path.joinpath("scan_settings.json"))
settings = dict(json.load(open(processed_folder_path.joinpath("scan_settings.json"))))
shutil.copy(
    Path(pre_process.__file__).parent.joinpath("default_data_records.csv"),
    processed_folder_path.joinpath("default_data_records.csv"),
)

# %% Pre-process every slice, in the three modes
for slice_index in tqdm(slices):
    for mode_index in range(1, 4):
        pre_process.pre_process_slice(
            settings, slice_index, mode_index, raw_folder_path, processed_folder_path
        )
