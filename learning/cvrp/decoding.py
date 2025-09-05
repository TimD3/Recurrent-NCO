


import copy
from dataclasses import dataclass
import numpy as np
import torch
from torch import Tensor
from torch.nn import Module
import time


@dataclass
class DecodingSubPb:
    """
    In decoding, we successively apply model on progressively smaller sub-problems.
    In each sub-problem, we keep track of the indices of each node in the original full-problem.
    """
    node_coords: Tensor
    distance_matrices: Tensor
    demands: Tensor
    current_capacities: Tensor
    original_idxs: Tensor
    remaining: Tensor | None = None
    removed: Tensor | None = None


def reconstruct_tours(paths: Tensor, via_depots: Tensor):
    bs = paths.shape[0]
    complete_paths = [[0] for _ in range(bs)]
    for pos in range(1, paths.shape[1]):
        nodes_to_add = paths[:, pos].tolist()
        for instance in (via_depots[:, pos] == True).nonzero().squeeze(-1).cpu().numpy():
            complete_paths[instance].append(0)
        for instance in range(bs):
            complete_paths[instance].append(nodes_to_add[instance])

    return complete_paths


def decode(node_coords: Tensor, adj_matrices: Tensor, demands: Tensor, capacities: Tensor, net: Module,
           beam_size: int, make_tours: bool = False,  reembed_steps: int = 1) -> Tensor:
    
    st = time.time()
    if beam_size == 1:
        paths, via_depots, tour_lengths, latencies = greedy_decoding_loop(node_coords, adj_matrices, demands, capacities, net,
                                                                reembed_steps)
    else:
        paths, via_depots, tour_lengths, latencies = beam_search_decoding_loop(node_coords, adj_matrices, demands, capacities, net,
                                                                        beam_size, reembed_steps)
    decoding_duration = time.time() - st
    avg_latency = torch.tensor(latencies).mean().item()
    num_nodes = node_coords.shape[1]
    assert paths.sum(axis=1).sum() == paths.shape[0] * .5 * (num_nodes - 1) * num_nodes

    if make_tours:
        tours = reconstruct_tours(paths, via_depots)
    else:
        tours = None

    return tours, tour_lengths, decoding_duration, avg_latency


def greedy_decoding_loop(node_coords: Tensor, adj_matrices: Tensor, demands: Tensor, capacities: Tensor,
                         net: Module,  reembed_steps: int = 1) -> Tensor:
    bs, num_nodes, _ = node_coords.shape
    original_idxs = torch.tensor(list(range(num_nodes)), device=node_coords.device)[None, :].repeat(bs, 1)
    paths = torch.zeros((bs, num_nodes), dtype=torch.long, device=node_coords.device)
    via_depots = torch.full((bs, num_nodes), False, dtype=torch.bool, device=node_coords.device)
    initial_capacities = copy.deepcopy(capacities).unsqueeze(-1)
    paths[:, -1] = num_nodes - 1
    lenghts = torch.zeros(bs, device=node_coords.device)
    latencies = []
    sub_problem = DecodingSubPb(node_coords, adj_matrices, demands, initial_capacities, original_idxs)
    for dec_pos in range(1, num_nodes - 1):
        idx_selected, via_depot, sub_problem, fpl = greedy_decoding_step(capacities, sub_problem, net, reembed_next_step=dec_pos % reembed_steps == 0)
        paths[:, dec_pos] = idx_selected
        via_depots[:, dec_pos] = via_depot
        latencies.append(fpl)

        # compute lenghts for direct edges
        lenghts[~via_depots[:, dec_pos]] += adj_matrices[~via_depots[:, dec_pos],
                                                         paths[~via_depots[:, dec_pos], dec_pos-1],
                                                         paths[~via_depots[:, dec_pos], dec_pos]]
        # compute lenghts for edges via depot
        lenghts[via_depots[:, dec_pos]] += adj_matrices[via_depots[:, dec_pos],
                                                        paths[via_depots[:, dec_pos], dec_pos-1],
                                                        paths[via_depots[:, dec_pos], 0]] +\
                                           adj_matrices[via_depots[:, dec_pos],
                                                        paths[via_depots[:, dec_pos], 0],
                                                        paths[via_depots[:, dec_pos], dec_pos]]
    assert torch.count_nonzero(sub_problem.current_capacities < 0) == 0
    lenghts += adj_matrices[torch.arange(bs), paths[:, -2], paths[:, -1]]

    return paths, via_depots, lenghts, latencies


def beam_search_decoding_loop(node_coords: Tensor, adj_matrices: Tensor, demands: Tensor, capacities: Tensor,
                              net: Module, beam_size: int,  reembed_steps: int = 1) -> Tensor:
    bs, num_nodes, _ = node_coords.shape  # (including repetition of begin=end node)
    original_idxs = torch.tensor(list(range(num_nodes)), device=node_coords.device)[None, :].repeat(bs, 1)
    paths = torch.zeros((bs * beam_size, num_nodes), dtype=torch.long, device=node_coords.device)
    via_depots = torch.full((bs * beam_size, num_nodes), False, dtype=torch.bool, device=node_coords.device)
    paths[:, -1] = num_nodes - 1
    latencies = []

    initial_capacities = copy.deepcopy(capacities).unsqueeze(-1)
    probabilities = torch.zeros((bs, 1), device=node_coords.device)
    lenghts = torch.zeros(bs * beam_size, device=node_coords.device)

    sub_problem = DecodingSubPb(node_coords, adj_matrices, demands, initial_capacities, original_idxs)

    for dec_pos in range(1, num_nodes - 1):
        idx_selected, via_depot, batch_in_prev_input, capacities, probabilities, sub_problem, fpl =\
            beam_search_decoding_step(capacities, sub_problem, net, probabilities, bs, beam_size, reembed_next_step=dec_pos % reembed_steps == 0)

        latencies.append(fpl)
        paths = paths[batch_in_prev_input]
        via_depots = via_depots[batch_in_prev_input]
        adj_matrices = adj_matrices[batch_in_prev_input]
        paths[:, dec_pos] = idx_selected
        via_depots[:, dec_pos] = via_depot
        lenghts = lenghts[batch_in_prev_input]

        # compute lenghts for direct edges
        lenghts[~via_depots[:, dec_pos]] += adj_matrices[~via_depots[:, dec_pos],
                                                         paths[~via_depots[:, dec_pos], dec_pos - 1],
                                                         paths[~via_depots[:, dec_pos], dec_pos]]
        # compute lenghts for edges via depot
        lenghts[via_depots[:, dec_pos]] += adj_matrices[via_depots[:, dec_pos],
                                                        paths[via_depots[:, dec_pos], dec_pos - 1],
                                                        paths[via_depots[:, dec_pos], 0]] + \
                                           adj_matrices[via_depots[:, dec_pos],
                                                        paths[via_depots[:, dec_pos], 0],
                                                        paths[via_depots[:, dec_pos], dec_pos]]

    lenghts += adj_matrices[torch.arange(bs * beam_size), paths[:, -2], paths[:, -1]]

    lenghts = lenghts.reshape(bs, -1)
    paths = paths.reshape(bs, -1, num_nodes)
    via_depots = via_depots.reshape(bs, -1, num_nodes)
    min_lenghts = torch.argmin(lenghts, dim=1)
    return paths[torch.arange(bs), min_lenghts], via_depots[torch.arange(bs), min_lenghts],\
           lenghts[torch.arange(bs), min_lenghts], latencies


def greedy_decoding_step(capacities: Tensor, sub_problem: DecodingSubPb, net: Module,
                         reembed_next_step = True) -> (Tensor, DecodingSubPb):
    scores, embeddings, fpl = prepare_input_and_forward_pass(capacities, sub_problem, net)
    if reembed_next_step:
        embeddings = None
    selected_nodes = torch.argmax(scores, dim=1, keepdim=True)
    idx_selected = torch.div(selected_nodes, 2, rounding_mode='trunc')
    via_depot = (selected_nodes % 2 == 1)
    idx_selected_original = torch.gather(sub_problem.original_idxs, 1, idx_selected)

    new_subproblem, via_depot = reformat_subproblem_for_next_step(capacities, sub_problem, idx_selected, via_depot, embeddings)
    return idx_selected_original.squeeze(1), via_depot.squeeze(1), new_subproblem, fpl


def prepare_input_and_forward_pass(capacities: Tensor, sub_problem: DecodingSubPb, net: Module) -> Tensor:
    # find K nearest neighbors of the current node
    bs, num_nodes, node_dim = sub_problem.node_coords.shape
   
    current_capacities = sub_problem.current_capacities[:, -1]
    inputs = torch.cat([sub_problem.node_coords,
                        (sub_problem.demands / capacities.unsqueeze(-1)).unsqueeze(-1),
                        (current_capacities / capacities).unsqueeze(-1).repeat(1,
                            num_nodes).unsqueeze(-1)], dim=-1)
    st = time.time()
    scores, embeddings = net(inputs, demands=sub_problem.demands, remaining_capacities=current_capacities, remaining=sub_problem.remaining, removed=sub_problem.removed)
    fpl = time.time() - st
    return scores, embeddings, fpl


def beam_search_decoding_step(capacities: Tensor, sub_problem: DecodingSubPb, net: Module, prev_probabilities: Tensor,
                              test_batch_size: int, beam_size: int, reembed_next_step = True) -> (Tensor, DecodingSubPb):
    scores, embeddings, fpl = prepare_input_and_forward_pass(capacities, sub_problem, net, )
    num_nodes = sub_problem.node_coords.shape[1]
    num_instances = sub_problem.node_coords.shape[0] // test_batch_size
    candidates = torch.softmax(scores, dim=1)

    # repeat 2*num_nodes -> for each node we have two scores - direct edge and via depot
    probabilities = (prev_probabilities.repeat(1, 2 * num_nodes) + torch.log(candidates)).reshape(test_batch_size, -1)

    k = min(beam_size, probabilities.shape[1] - 2)
    topk_values, topk_indexes = torch.topk(probabilities, k, dim=1)
    batch_in_prev_input = ((num_instances * torch.arange(test_batch_size, device=probabilities.device)).unsqueeze(dim=1) +\
                           torch.div(topk_indexes, 2 * num_nodes, rounding_mode="floor")).flatten()
    topk_values = topk_values.flatten()
    topk_indexes = topk_indexes.flatten()
    sub_problem.node_coords = sub_problem.node_coords[batch_in_prev_input]
    embeddings = embeddings[batch_in_prev_input]
    sub_problem.original_idxs = sub_problem.original_idxs[batch_in_prev_input]
    sub_problem.demands = sub_problem.demands[batch_in_prev_input]
    sub_problem.current_capacities = sub_problem.current_capacities[batch_in_prev_input]
    sub_problem.distance_matrices = sub_problem.distance_matrices[batch_in_prev_input]
    
    capacities = capacities[batch_in_prev_input]

    selected_nodes = torch.remainder(topk_indexes, 2 * num_nodes).unsqueeze(dim=1)
    idx_selected = torch.div(selected_nodes, 2, rounding_mode='trunc')
    via_depot = (selected_nodes % 2 == 1)

    idx_selected_original = torch.gather(sub_problem.original_idxs, 1, idx_selected)
    if reembed_next_step:
        embeddings = None 
    new_subproblem, via_depot = reformat_subproblem_for_next_step(capacities, sub_problem, idx_selected, via_depot, embeddings)

    return idx_selected_original.squeeze(1), via_depot.squeeze(1), batch_in_prev_input, capacities,\
        topk_values.unsqueeze(dim=1), new_subproblem, fpl


def reformat_subproblem_for_next_step(capacities: Tensor, sub_problem: DecodingSubPb, idx_selected: Tensor,
                                      via_depot: Tensor, embeddings: Tensor = None) -> DecodingSubPb:
    # Example: current_subproblem: [a b c d e] => (model selects d) => next_subproblem: [d b c e]
    subpb_size = sub_problem.node_coords.shape[1]
    bs = sub_problem.node_coords.shape[0]
    embed_dim = embeddings.shape[-1] if embeddings is not None else None
    is_selected = torch.arange(subpb_size, device=sub_problem.node_coords.device).unsqueeze(dim=0).repeat(bs, 1) ==\
                  idx_selected.repeat(1, subpb_size)

    # next begin node = just-selected node
    next_begin_node_coord = sub_problem.node_coords[is_selected].unsqueeze(dim=1)
    next_begin_demand = sub_problem.demands[is_selected].unsqueeze(dim=1)
    next_begin_original_idx = sub_problem.original_idxs[is_selected].unsqueeze(dim=1)
    next_begin_node_embedding = embeddings[is_selected].unsqueeze(dim=1) if embeddings is not None else None

    # remaining nodes = the rest, minus current first node
    next_remaining_node_coords = sub_problem.node_coords[~is_selected].reshape((bs, -1, 2))[:, 1:, :]
    next_remaining_node_embeddings = embeddings[~is_selected].reshape((bs, -1, embed_dim))[:, 1:, :] if embeddings is not None else None
    next_removed_node_embedding = embeddings[~is_selected].reshape((bs, -1, embed_dim))[:, 0, :].unsqueeze(1) if embeddings is not None else None
    next_remaining_demands = sub_problem.demands[~is_selected].reshape((bs, -1))[:, 1:]
    next_remaining_original_idxs = sub_problem.original_idxs[~is_selected].reshape((bs, -1))[:, 1:]

    # concatenate
    next_node_coords = torch.cat([next_begin_node_coord, next_remaining_node_coords], dim=1)
    next_remaining_node_embeddings = torch.cat([next_begin_node_embedding, next_remaining_node_embeddings], dim=1) if embeddings is not None else None
    next_demands = torch.cat([next_begin_demand, next_remaining_demands], dim=1)
    next_original_idxs = torch.cat([next_begin_original_idx, next_remaining_original_idxs], dim=1)

    # update current capacities
    current_capacities = sub_problem.current_capacities[:, -1].unsqueeze(dim=1) - next_begin_demand

    # recompute capacities
    current_capacities[via_depot.bool()] = capacities.unsqueeze(-1)[via_depot.bool()] -\
                                           next_begin_demand[via_depot.bool()]
    if torch.count_nonzero(current_capacities < 0) > 0:
        print("stp")

    next_current_capacities = torch.cat([sub_problem.current_capacities, current_capacities], dim=-1)
    next_adj_matrices = sub_problem.distance_matrices

    new_subproblem = DecodingSubPb(next_node_coords, next_adj_matrices, next_demands, next_current_capacities,
                                   next_original_idxs, remaining=next_remaining_node_embeddings, removed=next_removed_node_embedding)

    return new_subproblem, via_depot