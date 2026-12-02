# Evaluation of the sequential method (train_sequential.py) on one mode:
# S2I and P2P trained on raw and on deconvolved sinograms, and the FDK of
# both, against the mode 2 reconstructions of the test set (detector 2).
#
# Usage:
#   python evaluate_sequential.py <mode> [slices] [figures]
#   python evaluate_sequential.py 1
#   python evaluate_sequential.py 2 20 5
# mode: 1, 2 or 3; slices (10) and figures (5): optional.
# The GPU is chosen outside, e.g. CUDA_VISIBLE_DEVICES=1 python evaluate_sequential.py ...
#
# Saves, in LION_RESULTS_PATH/beyond_ideal_ct/sequential/evaluation/mode<m>:
# one figure per test slice (rows: raw, deconvolved; columns: target, FDK,
# S2I, P2P), the training losses and the metrics (PSNR, SSIM, HaarPSI).
# Needs a GPU, LION_DATA_PATH and LION_RESULTS_PATH.

# %% Imports
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from LION.data_loaders.deteCT import deteCT
from LION.metrics.haarpsi import HAARPsi
from LION.metrics.psnr import PSNR
from LION.metrics.ssim import SSIM
from LION.models.CNNs.UNets.Unet import UNet
from LION.operators.ct import fdk
from LION.optimizers.Proj2ProjSolver import Proj2ProjSolver
from LION.optimizers.Sparse2InverseSolver import Sparse2InverseSolver
from LION.utils import paths

# %% Settings
if len(sys.argv) < 2:
    print("evaluate_sequential.py <mode: 1|2|3> [slices] [figures]")
    sys.exit(1)
mode = int(sys.argv[1])
n_slices = int(sys.argv[2]) if len(sys.argv) > 2 else 10
n_figures = int(sys.argv[3]) if len(sys.argv) > 3 else 5

data_names = ["raw", "deconvolved"]
solver_names = ["S2I", "P2P"]
dataset_paths = {
    "raw": paths.data_path("processed/2detect"),
    "deconvolved": paths.data_path("processed/2detect_deconvolved"),
}
models_folder = paths.results_path("beyond_ideal_ct/sequential")
eval_folder = models_folder.joinpath(f"evaluation/mode{mode}")
eval_folder.mkdir(parents=True, exist_ok=True)

# %% Test data: detector 2, all angles, the same slices for raw and deconvolved
datasets = {}
for data in data_names:
    data_params = deteCT.default_parameters()
    data_params.path_to_dataset = dataset_paths[data]
    data_params.input_mode = f"mode{mode}"
    data_params.target_mode = "mode2"
    data_params.query = "detector==2"
    datasets[data] = deteCT("test", parameters=data_params)
geometry = deteCT.get_default_geometry()
operator = geometry.make_operator()
# slices spread over the test set, so that they come from different samples
indices = np.linspace(0, len(datasets["raw"]) - 1, n_slices).astype(int)

# %% Trained models, as solvers (their reconstruct() is the method's inference)
solvers = {}
losses = {}
for data in data_names:
    for solver_name in solver_names:
        model_file = models_folder.joinpath(
            f"{data}/mode{mode}/{solver_name}/{solver_name}.pt"
        )
        if not model_file.exists():
            print(f"{model_file} not found, skipped")
            continue
        model, _, model_data = UNet.load(model_file)
        model.eval()
        optimizer = torch.optim.Adam(model.parameters())
        if solver_name == "S2I":
            s2i_params = Sparse2InverseSolver.default_parameters()
            s2i_params.sino_split_count = 4
            s2i_params.recon_fn = fdk
            solver = Sparse2InverseSolver(
                model,
                optimizer,
                torch.nn.MSELoss(),
                operator_params=geometry,
                solver_params=s2i_params,
                verbose=0,
            )
        else:
            p2p_params = Proj2ProjSolver.default_parameters()
            p2p_params.grid_size = 4
            p2p_params.recon_fn = fdk
            solver = Proj2ProjSolver(
                model,
                optimizer,
                torch.nn.MSELoss(),
                operator_params=geometry,
                solver_params=p2p_params,
                verbose=0,
            )
        solvers[(data, solver_name)] = solver
        losses[(data, solver_name)] = model_data["loss"]


def normalize_01(x, y):
    """x and y scaled with the range of y (the target), x clipped to [0, 1]."""
    x_np = x.detach().cpu().numpy().squeeze()
    y_np = y.detach().cpu().numpy().squeeze()
    y_min = y_np.min()
    y_max = y_np.max()
    x_norm = (x_np - y_min) / (y_max - y_min)
    x_norm = np.clip(x_norm, 0, 1)
    y_norm = (y_np - y_min) / (y_max - y_min)
    return x_norm, y_norm


# %% Reconstruct and compare
psnr = PSNR()
ssim = SSIM()
haarpsi = HAARPsi(C=5.0, a=4.9)
method_names = ["FDK", *solver_names]
results = {
    (data, method): {"psnr": [], "ssim": [], "haarpsi": []}
    for data in data_names
    for method in method_names
}

for n, idx in enumerate(indices):
    recons = {}
    for data in data_names:
        sino, target = datasets[data][idx]
        sino = sino.unsqueeze(0)
        target = target.unsqueeze(0)
        with torch.no_grad():
            recons[(data, "FDK")] = fdk(sino, operator)
            for solver_name in solver_names:
                if (data, solver_name) in solvers:
                    solver = solvers[(data, solver_name)]
                    recons[(data, solver_name)] = solver.reconstruct(sino)

    # Metrics, with the images scaled to [0, 1] by the target's range
    images = {}
    for key, recon in recons.items():
        r_n, t_n = normalize_01(recon, target)
        r_tensor = torch.from_numpy(r_n).unsqueeze(0)
        t_tensor = torch.from_numpy(t_n).unsqueeze(0)
        results[key]["psnr"].append(psnr(r_tensor, t_tensor, data_range=1.0).item())
        results[key]["ssim"].append(ssim(r_tensor, t_tensor, data_range=1.0).item())
        results[key]["haarpsi"].append(
            haarpsi(r_tensor, t_tensor, data_range=1.0).item()
        )
        images[key] = r_n

    # Figure: rows raw and deconvolved; columns target, FDK, S2I, P2P
    if n < n_figures:
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        for row, data in enumerate(data_names):
            axes[row, 0].imshow(t_n, cmap="gray", vmin=0, vmax=1)
            axes[row, 0].set_title("Target (mode 2)")
            for col, method in enumerate(method_names):
                ax = axes[row, col + 1]
                if (data, method) in images:
                    ax.imshow(images[(data, method)], cmap="gray", vmin=0, vmax=1)
                    psnr_value = results[(data, method)]["psnr"][-1]
                    ssim_value = results[(data, method)]["ssim"][-1]
                    haarpsi_value = results[(data, method)]["haarpsi"][-1]
                    ax.set_title(
                        f"{method}, {data}\nPSNR {psnr_value:.2f}, "
                        f"SSIM {ssim_value:.3f}, HaarPSI {haarpsi_value:.3f}"
                    )
                else:
                    ax.set_title(f"{method}, {data}: not trained")
        for ax in axes.flatten():
            ax.axis("off")
        fig.suptitle(f"Mode {mode}, test slice {idx}")
        plt.tight_layout()
        plt.savefig(eval_folder.joinpath(f"comparison_slice_{idx}.png"))
        plt.close()

# %% Training losses
if losses:
    plt.figure(figsize=(10, 6))
    for (data, solver_name), loss in losses.items():
        plt.plot(loss, label=f"{solver_name}, {data}")
    plt.title(f"Training loss, mode {mode}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.savefig(eval_folder.joinpath("training_loss.png"))
    plt.close()

# %% Metrics: mean and standard deviation over the test slices
metrics_file = eval_folder.joinpath("metrics.txt")
with open(metrics_file, "w") as f:
    f.write(f"Mode {mode}, {len(indices)} test slices (detector 2)\n")
    for (data, method), values in results.items():
        if not values["psnr"]:
            continue
        line = (
            f"{method:4} {data:12} | "
            f"PSNR: {np.mean(values['psnr']):.2f} ± {np.std(values['psnr']):.2f} | "
            f"SSIM: {np.mean(values['ssim']):.4f} ± {np.std(values['ssim']):.4f} | "
            f"HaarPSI: {np.mean(values['haarpsi']):.4f} ± {np.std(values['haarpsi']):.4f}"
        )
        f.write(line + "\n")
        print(line)
