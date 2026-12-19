# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Alvaro Exposito Martinez
# =============================================================================
# Tests the models of train_sequential.py on the 50 test slices: PSNR, SSIM and
# figures of the FDK, S2I, P2P and N2S. Models that are not trained are skipped.
# Example:
#   python evaluate_sequential.py --mode 1 --network nadja

# %% Imports
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from LION.data_loaders.deteCT import deteCT
from LION.models.CNNs.UNets.Unet import UNet
from LION.operators.ct import fdk
from LION.optimizers.Proj2ProjSolver import Proj2ProjSolver
from LION.optimizers.Sparse2InverseSolver import Sparse2InverseSolver
from LION.utils import paths
from noise2self_solver import Noise2SelfSolver
from slices_2detect import calibration_slices, test_slices, test_slices_50

# %% Settings
parser = argparse.ArgumentParser()
parser.add_argument("--mode", type=int, choices=[1, 2, 3], required=True)
parser.add_argument("--network", choices=["unet", "nadja"], default="unet")
parser.add_argument("--epochs", type=int, default=1000)
parser.add_argument("--angles", type=int, default=100)
parser.add_argument("--slices", type=int, default=36)
# best_loss or the epoch of a checkpoint (100, 200...)
parser.add_argument("--weights", default="best_loss")
args = parser.parse_args()

image_size = 512
min_transmission = 0.01  # for "deconvolved_clamp"
device = torch.device("cuda")

data_names = ["raw", "deconvolved", "deconvolved_clamp"]
methods = ["FDK", "S2I", "P2P", "N2S"]

# %% Folders
models_folder = paths.results_path("beyond_ideal_ct/sequential")
eval_name = (
    f"mode{args.mode}_{args.network}_{args.slices}im_{args.epochs}ep_"
    f"{args.angles}ang_{args.weights}"
)
eval_folder = models_folder / "evaluation" / eval_name
eval_folder.mkdir(parents=True, exist_ok=True)

# %% Geometry
geometry = deteCT.get_default_geometry()
geometry.image_shape = [1, image_size, image_size]
geometry.image_size = [1024 / image_size, 1024, 1024]
geometry.angles = geometry.angles[:: 3600 // args.angles]
operator = geometry.make_operator()


# %% Functions
def load_data(split, slices, data_name):
    """Load the sinograms and targets of the given slices."""
    if data_name == "raw":
        dataset_path = paths.data_path("processed/2detect")
    else:
        dataset_path = paths.data_path("processed/2detect_deconvolved")

    data_params = deteCT.default_parameters()
    data_params.operator_params = geometry
    data_params.path_to_dataset = dataset_path
    data_params.input_mode = f"mode{args.mode}"
    data_params.target_mode = "mode2"
    data_params.query = "detector==2"
    dataset = deteCT(split, parameters=data_params)

    all_slices = list(dataset.slice_dataframe["slice_identifier"])
    sinos = []
    targets = []
    for s in slices:
        sino, target = dataset[all_slices.index(f"slice{s:05d}")]
        if data_name == "deconvolved_clamp":
            # sino = -log(transmission)
            sino = torch.clamp(sino, max=-np.log(min_transmission))
        sinos.append(sino.unsqueeze(0))
        targets.append(target.cpu().numpy().squeeze())
    return sinos, targets


def get_model_folder(method, data_name):
    """Folder where train_sequential.py saved the model."""
    if method == "N2S":
        scale = 1
    else:
        scale = 100
    run_name = f"{method}_{image_size}_{args.slices}im_{args.epochs}ep_x{scale}"
    if args.angles != 3600:
        run_name += f"_{args.angles}ang"
    if args.network == "nadja":
        run_name += "_nadja"
    if data_name == "deconvolved_clamp":
        run_name += f"_min{min_transmission}"

    if data_name == "raw":
        return models_folder / "raw" / f"mode{args.mode}" / run_name
    else:
        return models_folder / "deconvolved" / f"mode{args.mode}" / run_name


def load_model(method, model_folder):
    """Load the trained model and its epoch."""
    if args.network == "unet":
        model_class = UNet
    else:
        from unet_nadja import NadjaUNet

        model_class = NadjaUNet

    # allow: NadjaUNet is not in LION
    if args.weights == "best_loss":
        model, _, model_data = model_class.load(
            model_folder / f"{method}_best_loss.pt", allow=["unet_nadja."]
        )
    else:
        model, _, model_data = model_class.load_checkpoint(
            model_folder / f"{method}_checkpoint_{int(args.weights):04d}.pt",
            allow=["unet_nadja."],
        )
    model.eval()
    return model, model_data["epoch"]


def get_solver(method, model):
    """The solver with the parameters of the training, to reconstruct."""
    if method == "S2I":
        solver_class = Sparse2InverseSolver
        solver_params = Sparse2InverseSolver.default_parameters()
        solver_params.sino_split_count = 4
    elif method == "P2P":
        solver_class = Proj2ProjSolver
        solver_params = Proj2ProjSolver.default_parameters()
        solver_params.grid_size = 4
    else:
        solver_class = Noise2SelfSolver
        solver_params = Noise2SelfSolver.default_parameters()
    solver_params.recon_fn = fdk

    optimizer = torch.optim.Adam(model.parameters())  # not used
    loss_fn = torch.nn.MSELoss()
    solver = solver_class(
        model,
        optimizer,
        loss_fn,
        operator_params=geometry,
        solver_params=solver_params,
        verbose=0,
    )
    return solver


def reconstruct(method, solver, sinos):
    """Reconstruct all the sinograms with one method."""
    recons = []
    for sino in sinos:
        sino = sino.to(device)
        with torch.no_grad():
            if method == "FDK":
                recon = fdk(sino, operator)
            elif method == "N2S":
                recon = solver.reconstruct(sino)
            else:
                # S2I and P2P were trained with everything x100
                recon = solver.reconstruct(sino * 100) / 100
        recons.append(recon.cpu().numpy().squeeze())
    return recons


def get_scale_factor(recons, targets):
    """Least squares factor between the reconstructions and the targets."""
    numerator = 0
    denominator = 0
    for recon, target in zip(recons, targets):
        numerator += (recon * target).sum()
        denominator += (recon * recon).sum()
    return numerator / denominator


# %% Test
metrics_file = open(eval_folder / "metrics.txt", "w")
slices_file = open(eval_folder / "metrics_per_slice.txt", "w")
slices_file.write("slice;data;method;psnr;ssim\n")
images = {}  # for the figures
titles = {}
methods_found = []  # methods with a trained model

for data_name in data_names:
    calibration_sinos, calibration_targets = load_data(
        "validation", calibration_slices, data_name
    )
    sinos, targets = load_data("test", test_slices_50, data_name)

    for method in methods:
        if method == "FDK":
            solver = None
            epoch = 0
        else:
            model_folder = get_model_folder(method, data_name)
            if not model_folder.exists():
                print(f"{method} {data_name} is not trained")
                continue
            model, epoch = load_model(method, model_folder)
            solver = get_solver(method, model)

        if method not in methods_found:
            methods_found.append(method)

        calibration_recons = reconstruct(method, solver, calibration_sinos)
        factor = get_scale_factor(calibration_recons, calibration_targets)
        recons = reconstruct(method, solver, sinos)

        psnr_values = []
        ssim_values = []
        for s, recon, target in zip(test_slices_50, recons, targets):
            scaled = recon * factor
            data_range = target.max() - target.min()
            psnr = peak_signal_noise_ratio(target, scaled, data_range=data_range)
            ssim = structural_similarity(target, scaled, data_range=data_range)
            psnr_values.append(psnr)
            ssim_values.append(ssim)
            slices_file.write(f"{s};{data_name};{method};{psnr:.4f};{ssim:.4f}\n")

            if s in test_slices:
                images["target", s] = target
                titles[data_name, method, s] = f"{method} {data_name}\nPSNR {psnr:.2f}"
                # The FDK is shown without the factor, with it the image is black
                if method == "FDK":
                    images[data_name, method, s] = recon
                else:
                    images[data_name, method, s] = scaled

        line = (
            f"{data_name:17} | {method} | epoch {epoch:4} | factor {factor:.3f} | "
            f"PSNR {np.mean(psnr_values):.2f} ± {np.std(psnr_values):.2f} | "
            f"SSIM {np.mean(ssim_values):.3f} ± {np.std(ssim_values):.3f}"
        )
        print(line)
        metrics_file.write(line + "\n")

metrics_file.close()
slices_file.close()

# %% Figures: one row for each data, one column for each method
for s in test_slices:
    target = images["target", s]
    n_cols = len(methods_found) + 1
    fig, axes = plt.subplots(3, n_cols, figsize=(5 * n_cols, 17))
    for ax in axes.flatten():
        ax.axis("off")
    for row, data_name in enumerate(data_names):
        axes[row, 0].imshow(target, cmap="gray", vmin=0, vmax=target.max())
        axes[row, 0].set_title("Target (mode 2)")
        for col, method in enumerate(methods_found):
            if (data_name, method, s) in images:
                image = images[data_name, method, s]
                axes[row, col + 1].imshow(image, cmap="gray", vmin=0, vmax=target.max())
                axes[row, col + 1].set_title(titles[data_name, method, s])
    plt.tight_layout(h_pad=2)
    plt.savefig(eval_folder / f"comparison_slice_{s}.png")
    plt.close()
