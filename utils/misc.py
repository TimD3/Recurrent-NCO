
import random
import numpy as np
import torch
from torch import Tensor, nn

def get_opt_gap(predicted_tour_lens, gt_tour_lens):
    return 100 * ((predicted_tour_lens - gt_tour_lens) / gt_tour_lens).mean()

def compute_tour_lens(paths: Tensor, adj_matrices: Tensor) -> Tensor:
    batch_idx = torch.arange(len(paths))
    distances = torch.sum(torch.stack([adj_matrices[batch_idx, paths[batch_idx, idx], paths[batch_idx, idx + 1]]
                                       for idx in range(paths.shape[1] - 1)]).transpose(0, 1), axis=1)
    distances += adj_matrices[batch_idx, paths[batch_idx, 0], paths[batch_idx, -1]]
    return distances
