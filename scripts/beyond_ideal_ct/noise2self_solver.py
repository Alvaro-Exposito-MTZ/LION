# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Alvaro Exposito Martinez
# =============================================================================
# Noise2Self in the sinogram: the network denoises the sinogram and the image is
# reconstructed only at the end. As Graas & Lucka (2025) do with radiographs:
# a 3 x 3 grid of masked pixels, filled with zeros.

import torch
import torch.nn.functional as F

from LION.optimizers.Proj2ProjSolver import Proj2ProjSolver
from LION.utils.citation import citation


class Noise2SelfSolver(Proj2ProjSolver):
    """Noise2Self on the measurements: one pixel of every ``grid_size`` x
    ``grid_size`` block is set to 0 and the network predicts it from the rest.
    The masks are those of Proj2Proj."""

    @staticmethod
    def default_parameters():
        """``grid_size``: the masks' grid (3: one pixel in 9 masked);
        ``recon_fn``: how the denoised measurements are reconstructed."""
        params = Proj2ProjSolver.default_parameters()
        params.grid_size = 3
        return params

    def apply_model(self, y):
        """The model on the sinogram, padded so that its size is a multiple of
        16 (the UNet halves it 4 times)."""
        height, width = y.shape[-2:]
        padding = (0, -width % 16, 0, -height % 16)
        output = self.model(F.pad(y, padding, mode="replicate"))
        return output[..., :height, :width]

    def mini_batch_step(self, y, targets):
        """Mean squared error on the masked pixels (``targets`` aren't used)."""
        mask = self.get_mask(y.shape, self.global_step)
        self.global_step += y.shape[0]
        output = self.apply_model(y * mask)
        batch_loss = (((output - y) * (1 - mask)) ** 2).sum() / (1 - mask).sum()
        return self._regularized(batch_loss, y, output)

    def denoise(self, y):
        """The denoised sinogram: every pixel is predicted when it is masked."""
        output = torch.zeros_like(y)
        for step in range(self.solver_params.grid_size**2):
            mask = self.get_mask(y[:1].shape, step)
            output += self.apply_model(y * mask) * (1 - mask)
        return output

    def reconstruct(self, y):
        """The reconstruction (``recon_fn``) of the denoised sinogram."""
        return self.reconstruct_measurements(self.denoise(y), self.op)

    @staticmethod
    def cite(cite_format="bib"):
        """Where Noise2Self comes from: its citation, BibTeX ("bib") or "MLA"."""
        return citation(
            cite_format,
            bib="""
            @inproceedings{batson2019noise2self,
            title={Noise2Self: Blind Denoising by Self-Supervision},
            author={Batson, Joshua and Royer, Loic},
            booktitle={International Conference on Machine Learning (ICML)},
            pages={524--533},
            year={2019}
            }
            """,
            mla="""
            Batson, Joshua, and Loic Royer. "Noise2Self: Blind Denoising by Self-Supervision." International Conference on Machine Learning (2019): 524-533.
            """,
        )
