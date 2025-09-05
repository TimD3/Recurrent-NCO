

from dataclasses import dataclass
import numpy as np
import torch
from torch import Tensor
from torch.nn import Module
from utils.misc import compute_tour_lens
import time

@dataclass
class DecodingSubPb:
    """
    In decoding, we successively apply model on progressively smaller sub-problems.
    In each sub-problem, we keep track of the indices of each node in the original full-problem.
    """
    node_coords: Tensor
    original_idxs: Tensor
    dist_matrices: Tensor
    t: Tensor # number of timesteps since last reembedding
    remaining: Tensor | None = None
    removed: Tensor | None = None

def decode(node_coords: Tensor, dist_matrices: Tensor, net: Module, beam_size: int, reembed_steps: int = 1) -> Tensor:
    st = time.time()
    if beam_size == 1:
        tours, costs, latencies = greedy_decoding_loop(node_coords, dist_matrices, net, reembed_steps)
    else:
        tours, costs, latencies = beam_search_decoding_loop(node_coords, dist_matrices, net, beam_size, reembed_steps)
    tours = tours[:, :-1]
    decoding_duration = time.time() - st
    avg_latency = torch.tensor(latencies).mean().item()

    num_nodes = tours.shape[1]
    assert tours.sum(axis=1).sum() == tours.shape[0] * .5 * (num_nodes - 1) * num_nodes
    # compute distances by using (original) distance matrix
    distances = compute_tour_lens(tours, dist_matrices)

    return tours, distances, decoding_duration, avg_latency                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  

def greedy_decoding_loop(node_coords: Tensor, dist_matrices: Tensor, net: Module, reembed_steps: int = 1) -> Tensor:
    num_nodes = node_coords.shape[1]  # (including repetition of begin=end node)
    bs = node_coords.shape[0]
    original_idxs = torch.tensor(list(range(num_nodes)), device=node_coords.device)[None, :].repeat(bs, 1)
    paths = torch.zeros((bs, num_nodes), dtype=torch.long, device=node_coords.device)
    paths[:, -1] = num_nodes - 1
    latencies = []

    t = torch.zeros((node_coords.shape[0]), device=node_coords.device)
    sub_problem = DecodingSubPb(node_coords, original_idxs, dist_matrices, t)
    for dec_pos in range(1, num_nodes - 1):
        idx_selected, sub_problem, fpl = greedy_decoding_step(sub_problem, net, reembed_next_step=dec_pos % reembed_steps == 0)
        paths[:, dec_pos] = idx_selected
        latencies.append(fpl)
    
    bs_idx = torch.arange(bs)
    costs = dist_matrices[bs_idx.reshape(-1,1), paths[bs_idx,:-1], paths[bs_idx,1:]].sum(-1)
    return paths, costs, latencies

def beam_search_decoding_loop(node_coords: Tensor, dist_matrices: Tensor, net: Module, beam_size: int, reembed_steps: int = 1) -> Tensor:
    bs, num_nodes, _ = node_coords.shape  
    original_idxs = torch.tensor(list(range(num_nodes)), device=node_coords.device)[None, :].repeat(bs, 1)
    paths = torch.zeros((bs * beam_size, num_nodes), dtype=torch.long, device=node_coords.device)
    paths[:, -1] = num_nodes - 1
    probabilities = torch.zeros((bs, 1), device=node_coords.device)
    latencies = []

    t = torch.zeros((node_coords.shape[0]), device=node_coords.device)
    sub_problem = DecodingSubPb(node_coords, original_idxs, dist_matrices, t)
    for dec_pos in range(1, num_nodes - 1):

        idx_selected_original, batch_in_prev_input, probabilities, sub_problem, fpl =\
            beam_search_decoding_step(sub_problem, net, probabilities, bs, beam_size, reembed_next_step=dec_pos % reembed_steps == 0)

        paths = paths[batch_in_prev_input]
        paths[:, dec_pos] = idx_selected_original
        latencies.append(fpl)

    paths = paths.reshape(bs, -1, num_nodes)
    bs_idx = torch.arange(bs)
    segment_costs  = dist_matrices[bs_idx.reshape(-1,1,1), paths[bs_idx,:,:-1], paths[bs_idx, :, 1:]].sum(-1)
    min_costs, min_idx = torch.min(segment_costs, dim=1)
    return paths[bs_idx, min_idx], min_costs, latencies

def prepare_input_and_forward_pass(sub_problem: DecodingSubPb, net: Module) -> Tensor:
    # find K nearest neighbors of the current node
    bs, num_nodes, node_dim = sub_problem.node_coords.shape
    # if embeddings need to be recomputed, recompute them, otherwise feed the existing ones
    st = time.time()
    scores, embeddings = net(sub_problem.node_coords, t=sub_problem.t, remaining=sub_problem.remaining, removed=sub_problem.removed)
    forward_pass_latency = time.time() - st
    return scores, embeddings, forward_pass_latency


def beam_search_decoding_step(sub_problem: DecodingSubPb, net: Module, prev_probabilities: Tensor, test_batch_size: int,
                              beam_size: int, reembed_next_step: bool = True) -> (Tensor, DecodingSubPb):
    scores, embeddings, fpl = prepare_input_and_forward_pass(sub_problem, net)
    num_nodes = sub_problem.node_coords.shape[1]
    num_instances = sub_problem.node_coords.shape[0] // test_batch_size
    candidates = torch.softmax(scores, dim=1)

    probabilities = (prev_probabilities.repeat(1, num_nodes) + torch.log(candidates)).reshape(test_batch_size, -1)

    k = min(beam_size, probabilities.shape[1] - 2)
    topk_values, topk_indexes = torch.topk(probabilities, k, dim=1)
    batch_in_prev_input = ((num_instances * torch.arange(test_batch_size, device=probabilities.device)).unsqueeze(dim=1) +\
                           torch.div(topk_indexes, num_nodes, rounding_mode="floor")).flatten()
    topk_values = topk_values.flatten()
    topk_indexes = topk_indexes.flatten()
    sub_problem.node_coords = sub_problem.node_coords[batch_in_prev_input]
    embeddings = embeddings[batch_in_prev_input]
    sub_problem.original_idxs = sub_problem.original_idxs[batch_in_prev_input]
    sub_problem.dist_matrices = sub_problem.dist_matrices[batch_in_prev_input]
    idx_selected = torch.remainder(topk_indexes, num_nodes).unsqueeze(dim=1)
    idx_selected_original = torch.gather(sub_problem.original_idxs, 1, idx_selected).squeeze(-1)

    if reembed_next_step:
        embeddings = None # recomputing embeddings in the next step

    return idx_selected_original, batch_in_prev_input, topk_values.unsqueeze(dim=1), \
           reformat_subproblem_for_next_step(sub_problem, idx_selected, embeddings), fpl

def greedy_decoding_step(sub_problem: DecodingSubPb, net: Module, reembed_next_step = True) -> (Tensor, DecodingSubPb):
    # if embeddings is None, it will be computed
    scores, embeddings, fpl = prepare_input_and_forward_pass(sub_problem, net)
    # print(scores.shape[1], torch.softmax(scores, dim=1).sum())
    # if torch.isnan(torch.softmax(scores, dim=1).sum()).any():
    #     breakpoint()
    # the model will return newly computed or updated embeddings, decide which ones should be stored for the next update: (i) olde ones (ii) lls updated ones (iii) None which leads to recomputation in next step
    # need to know whether next step subproblem.embedding should be
    if reembed_next_step:
        embeddings = None

    idx_selected = torch.argmax(scores, dim=1, keepdim=True)  # (b, 1)
    idx_selected_original = torch.gather(sub_problem.original_idxs, 1, idx_selected)
    return idx_selected_original.squeeze(1), reformat_subproblem_for_next_step(sub_problem, idx_selected, embeddings), fpl

def reformat_subproblem_for_next_step(sub_problem: DecodingSubPb, idx_selected: Tensor, embeddings: Tensor = None) -> DecodingSubPb:
    # Example: current_subproblem: [a b c d e] => (model selects d) => next_subproblem: [d b c e]
    subpb_size = sub_problem.node_coords.shape[1]
    bs = sub_problem.node_coords.shape[0]
    embed_dim = embeddings.shape[-1] if embeddings is not None else None
    is_selected = torch.arange(
        subpb_size, device=sub_problem.node_coords.device).unsqueeze(dim=0).repeat(bs, 1) == idx_selected.repeat(1,
                                                                                                                 subpb_size)
    # next begin node = just-selected node
    next_begin_node_coord = sub_problem.node_coords[is_selected].unsqueeze(dim=1)
    next_begin_original_idx = sub_problem.original_idxs[is_selected].unsqueeze(dim=1)
    next_begin_node_embedding = embeddings[is_selected].unsqueeze(dim=1) if embeddings is not None else None

    # remaining nodes = the rest, minus current first node
    next_remaining_node_coords = sub_problem.node_coords[~is_selected].reshape((bs, -1, 2))[:, 1:, :]
    next_remaining_node_embeddings = embeddings[~is_selected].reshape((bs, -1, embed_dim))[:, 1:, :] if embeddings is not None else None
    next_removed_node_embedding = embeddings[~is_selected].reshape((bs, -1, embed_dim))[:, 0, :].unsqueeze(1) if embeddings is not None else None
    next_remaining_original_idxs = sub_problem.original_idxs[~is_selected].reshape((bs, -1))[:, 1:]

    # concatenate
    next_node_coords = torch.cat([next_begin_node_coord, next_remaining_node_coords], dim=1)
    next_remaining_node_embeddings = torch.cat([next_begin_node_embedding, next_remaining_node_embeddings], dim=1) if embeddings is not None else None
    next_original_idxs = torch.cat([next_begin_original_idx, next_remaining_original_idxs], dim=1)
    next_dist_matrices = sub_problem.dist_matrices

    if embeddings is None:
        t = torch.zeros((next_node_coords.shape[0]), device=next_node_coords.device)
    else:
        t = sub_problem.t + 1

    return DecodingSubPb(next_node_coords, next_original_idxs, next_dist_matrices, t=t, remaining=next_remaining_node_embeddings, removed=next_removed_node_embedding)