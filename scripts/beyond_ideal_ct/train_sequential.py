# Sequential method (method 1): self-supervised training of Sparse2Inverse or
# Proj2Proj on 2DeteCT sinograms, raw or deconvolved.
# The deconvolved dataset is made beforehand with the PRF of each mode
# (deconvolve_2detect.py; Graas & Lucka, 2025,
# https://github.com/adriaangraas/scintillatordecorrelator).
#
# Usage:
#   python train_sequential.py <solver> <mode> <data> [slices] [epochs]
#   python train_sequential.py S2I 1 deconvolved
#   python train_sequential.py P2P 2 raw 30 100
# solver: S2I or P2P; mode: 1, 2 or 3; data: raw or deconvolved;
# slices (30) and epochs (100): optional.
# The GPU is chosen outside, e.g. CUDA_VISIBLE_DEVICES=1 python train_sequential.py ...
#
# Detector 2 only (the PRF was estimated on it), all 3600 angles.
# The mode 2 reconstructions are loaded as targets, but not used in training.
# Needs a GPU, LION_DATA_PATH and LION_RESULTS_PATH.

# %% Imports
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from LION.data_loaders.deteCT import deteCT
from LION.models.CNNs.UNets.Unet import UNet
from LION.operators.ct import fdk
from LION.optimizers.Proj2ProjSolver import Proj2ProjSolver
from LION.optimizers.Sparse2InverseSolver import Sparse2InverseSolver
from LION.utils import paths

# %% Settings
if len(sys.argv) < 4:
    print(
        "train_sequential.py <solver: S2I|P2P> <mode: 1|2|3> <data: raw|deconvolved> [slices] [epochs]"
    )
    sys.exit(1)
solver_name = sys.argv[1]
mode = int(sys.argv[2])
data = sys.argv[3]
n_slices = int(sys.argv[4]) if len(sys.argv) > 4 else 30
epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 100
checkpoint_freq = max(epochs // 10, 1)

seed = 42
batch_size = 2
learning_rate = 1e-4

# Raw: LION's pre-processed 2DeteCT. Deconvolved: the same, made from the
# deconvolved raw sinograms.
if data == "raw":
    dataset_path = paths.data_path("processed/2detect")
elif data == "deconvolved":
    dataset_path = paths.data_path("processed/2detect_deconvolved")

save_folder = paths.results_path(
    f"beyond_ideal_ct/sequential/{data}/mode{mode}/{solver_name}"
)
save_folder.mkdir(parents=True, exist_ok=True)
final_result_fname = f"{solver_name}.pt"
checkpoint_fname = f"{solver_name}_checkpoint_*.pt"
if save_folder.joinpath(final_result_fname).exists():
    print(f"{save_folder} already trained, skipped")
    sys.exit(0)

# %% Data: detector 2, all angles, input mode 1, 2 or 3
data_params = deteCT.default_parameters()
data_params.path_to_dataset = dataset_path
data_params.input_mode = f"mode{mode}"
data_params.target_mode = "mode2"
data_params.query = "detector==2"

train_dataset = deteCT("train", parameters=data_params)
# slices spread over the training set, so that they come from different samples
indices = np.linspace(0, len(train_dataset) - 1, n_slices).astype(int)
train_dataset = Subset(train_dataset, indices.tolist())
dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
geometry = deteCT.get_default_geometry()

# %% Model, optimizer and loss
model = UNet()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_fn = torch.nn.MSELoss()

# %% Solver
if solver_name == "S2I":
    print("Solver: Sparse2Inverse")
    s2i_params = Sparse2InverseSolver.default_parameters()
    s2i_params.sino_split_count = 4
    s2i_params.recon_fn = fdk
    solver = Sparse2InverseSolver(
        model,
        optimizer,
        loss_fn,
        operator_params=geometry,
        solver_params=s2i_params,
        verbose=1,
        seed=seed,
    )
elif solver_name == "P2P":
    print("Solver: Proj2Proj")
    p2p_params = Proj2ProjSolver.default_parameters()
    p2p_params.grid_size = 4
    p2p_params.recon_fn = fdk
    solver = Proj2ProjSolver(
        model,
        optimizer,
        loss_fn,
        operator_params=geometry,
        solver_params=p2p_params,
        verbose=1,
        seed=seed,
    )

# %% Train
solver.set_training(dataloader)
solver.set_saving(save_folder, final_result_fname)
solver.set_checkpointing(checkpoint_fname, checkpoint_freq)

solver.train(epochs)
solver.save_final_results()
solver.clean_checkpoints()
