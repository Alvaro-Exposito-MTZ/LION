# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Alvaro Exposito Martinez
# =============================================================================
# Trains S2I, P2P or N2S on 2DeteCT sinograms (detector 2), raw or deconvolved.
# Example:
#   python train_sequential.py --solver S2I --mode 1 --data raw --network nadja

# %% Imports
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Subset, default_collate
from torch.utils.tensorboard import SummaryWriter

from LION.data_loaders.deteCT import deteCT
from LION.models.CNNs.UNets.Unet import UNet
from LION.operators.ct import fdk
from LION.optimizers.Proj2ProjSolver import Proj2ProjSolver
from LION.optimizers.Sparse2InverseSolver import Sparse2InverseSolver
from LION.utils import paths, rng
from noise2self_solver import Noise2SelfSolver
from slices_2detect import calibration_slices, train_slices, validation_slices

# %% Settings
parser = argparse.ArgumentParser()
parser.add_argument("--solver", choices=["S2I", "P2P", "N2S"], required=True)
parser.add_argument("--mode", type=int, choices=[1, 2, 3], required=True)
parser.add_argument("--data", choices=["raw", "deconvolved"], required=True)
parser.add_argument("--network", choices=["unet", "nadja"], default="unet")
parser.add_argument("--epochs", type=int, default=1000)
parser.add_argument("--angles", type=int, default=100)
parser.add_argument("--slices", type=int, default=36)
parser.add_argument("--min_transmission", type=float, default=0)
args = parser.parse_args()

seed = 42
learning_rate = 1e-4
image_size = 512
log_every = 10  # epochs
checkpoint_every = 100  # epochs

# The FDK images go up to 0.009 and the network needs values close to 1.
# N2S works on the sinogram, which is already close to 1.
if args.solver == "N2S":
    scale = 1
else:
    scale = 100

# %% Folders
if args.data == "raw":
    dataset_path = paths.data_path("processed/2detect")
else:
    dataset_path = paths.data_path("processed/2detect_deconvolved")

run_name = f"{args.solver}_{image_size}_{args.slices}im_{args.epochs}ep_x{scale}"
if args.angles != 3600:
    run_name += f"_{args.angles}ang"
if args.network == "nadja":
    run_name += "_nadja"
if args.min_transmission > 0:
    run_name += f"_min{args.min_transmission}"

results_folder = paths.results_path("beyond_ideal_ct")
save_folder = results_folder / "sequential" / args.data / f"mode{args.mode}" / run_name
tensorboard_folder = (
    results_folder / "tensorboard" / f"mode{args.mode}_{args.data}_{run_name}"
)
save_folder.mkdir(parents=True, exist_ok=True)

final_result_fname = f"{args.solver}.pt"
best_result_fname = f"{args.solver}_best_loss.pt"
checkpoint_fname = f"{args.solver}_checkpoint_*.pt"
if (save_folder / final_result_fname).exists():
    print("Already trained")
    sys.exit(0)

# %% Geometry
geometry = deteCT.get_default_geometry()
geometry.image_shape = [1, image_size, image_size]
geometry.image_size = [1024 / image_size, 1024, 1024]
geometry.angles = geometry.angles[:: 3600 // args.angles]


# %% Data
def get_dataset(split, slices):
    """The given slices of the "train" or "validation" set of 2DeteCT."""
    data_params = deteCT.default_parameters()
    data_params.operator_params = geometry
    data_params.path_to_dataset = dataset_path
    data_params.input_mode = f"mode{args.mode}"
    data_params.target_mode = "mode2"
    data_params.query = "detector==2"
    dataset = deteCT(split, parameters=data_params)

    all_slices = list(dataset.slice_dataframe["slice_identifier"])
    indices = []
    for s in slices:
        indices.append(all_slices.index(f"slice{s:05d}"))
    return Subset(dataset, indices)


def prepare_batch(samples):
    """Clamp and scale the sinograms, and scale the targets."""
    sino, target = default_collate(samples)
    if args.min_transmission > 0:
        # sino = -log(transmission)
        sino = torch.clamp(sino, max=-np.log(args.min_transmission))
    return sino * scale, target * scale


def load_slices(slices):
    """Load validation slices in memory, as a list of (sinogram, target)."""
    data = []
    for sample in get_dataset("validation", slices):
        data.append(prepare_batch([sample]))
    return data


train_dataset = get_dataset("train", train_slices[: args.slices])
train_loader = DataLoader(
    train_dataset, batch_size=1, shuffle=True, collate_fn=prepare_batch
)
validation_data = load_slices(validation_slices)
calibration_data = load_slices(calibration_slices)

# %% Model, optimizer and loss
rng.seed_all(seed)
if args.network == "unet":
    model = UNet()
else:
    from unet_nadja import NadjaUNet

    model = NadjaUNet()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_fn = torch.nn.MSELoss()

# %% Solver
if args.solver == "S2I":
    solver_class = Sparse2InverseSolver
    solver_params = Sparse2InverseSolver.default_parameters()
    solver_params.sino_split_count = 4
elif args.solver == "P2P":
    solver_class = Proj2ProjSolver
    solver_params = Proj2ProjSolver.default_parameters()
    solver_params.grid_size = 4
else:
    solver_class = Noise2SelfSolver
    solver_params = Noise2SelfSolver.default_parameters()
solver_params.recon_fn = fdk

solver = solver_class(
    model,
    optimizer,
    loss_fn,
    operator_params=geometry,
    solver_params=solver_params,
    verbose=0,
    seed=seed,
)
solver.set_training(train_loader)
solver.set_saving(save_folder, final_result_fname)
# False: train() is called every 10 epochs and it would load the last checkpoint
solver.set_checkpointing(
    checkpoint_fname, checkpoint_every, load_checkpoint_if_exists=False
)


# %% Validation functions
def get_validation_loss():
    """The same loss as in training, on the validation slices."""
    if args.solver != "S2I":
        training_step = solver.global_step
        solver.global_step = 0  # always the same masks

    losses = []
    for sino, target in validation_data:
        loss = solver.mini_batch_step(sino.to(solver.device), None)
        losses.append(loss.item())

    if args.solver != "S2I":
        solver.global_step = training_step
    return np.mean(losses)


def reconstruct(data):
    """Reconstruct all the sinograms of a list of (sinogram, target)."""
    recons = []
    targets = []
    for sino, target in data:
        recon = solver.reconstruct(sino.to(solver.device))
        recons.append(recon.cpu().numpy().squeeze())
        targets.append(target.cpu().numpy().squeeze())
    return recons, targets


def get_scale_factor():
    """Least squares factor between the reconstructions and the targets."""
    recons, targets = reconstruct(calibration_data)
    numerator = 0
    denominator = 0
    for recon, target in zip(recons, targets):
        numerator += (recon * target).sum()
        denominator += (recon * recon).sum()
    return numerator / denominator


def plot_images(target, fdk_recon, recon):
    """Figure for TensorBoard."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    axes[0].imshow(target, cmap="gray", vmin=0, vmax=target.max())
    axes[0].set_title("Target (mode 2)")
    axes[1].imshow(fdk_recon, cmap="gray", vmin=0, vmax=target.max())
    axes[1].set_title(f"FDK {args.data}")
    axes[2].imshow(recon, cmap="gray", vmin=0, vmax=target.max())
    axes[2].set_title(args.solver)
    for ax in axes:
        ax.axis("off")
    return fig


# FDK of the first validation slice, for the figure
first_sino, first_target = validation_data[0]
first_fdk = fdk(first_sino.to(solver.device), solver.op).cpu().numpy().squeeze()

# %% Train
writer = SummaryWriter(tensorboard_folder)
history = []
best_loss = np.inf

for epoch in range(log_every, args.epochs + 1, log_every):
    solver.train(epoch)  # trains until this epoch

    model.eval()
    with torch.no_grad():
        validation_loss = get_validation_loss()
        scale_factor = get_scale_factor()
        recons, targets = reconstruct(validation_data)

    psnr_values = []
    ssim_values = []
    for recon, target in zip(recons, targets):
        recon = recon * scale_factor
        data_range = target.max() - target.min()
        psnr = peak_signal_noise_ratio(target, recon, data_range=data_range)
        ssim = structural_similarity(target, recon, data_range=data_range)
        psnr_values.append(psnr)
        ssim_values.append(ssim)
    psnr = np.mean(psnr_values)
    ssim = np.mean(ssim_values)
    train_loss = solver.train_loss[epoch - 1]
    print(f"Epoch {epoch}: validation loss {validation_loss:.4g}, PSNR {psnr:.2f}")

    # TensorBoard
    writer.add_scalar("Loss/Training", train_loss, epoch)
    writer.add_scalar("Loss/Validation", validation_loss, epoch)
    writer.add_scalar("Validation/PSNR", psnr, epoch)
    writer.add_scalar("Validation/SSIM", ssim, epoch)
    writer.add_scalar("Validation/ScaleFactor", scale_factor, epoch)
    fig = plot_images(targets[0], first_fdk, recons[0] * scale_factor)
    writer.add_figure("Reconstruction", fig, epoch)

    # Save the model with the lowest validation loss
    if validation_loss < best_loss:
        best_loss = validation_loss
        solver.save_final_results(best_result_fname)

    history.append([epoch, train_loss, validation_loss, psnr, ssim, scale_factor])
    np.savetxt(
        save_folder / "history.txt",
        history,
        fmt="%.6g",
        header="epoch train_loss val_loss psnr ssim scale_factor",
    )

writer.close()
solver.save_final_results(final_result_fname)
