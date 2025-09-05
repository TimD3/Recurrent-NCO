import torch
from torch import Tensor
from torch.nn import Module
from learning.tsp.decoding import greedy_decoding_loop, beam_search_decoding_loop
import numpy as np
from utils.misc import compute_tour_lens
from time import time

def compute_cost_and_check_feas(tours, d_mat):
        num_nodes = tours.shape[1]
        assert tours.sum(axis=1).sum() == tours.shape[0] * .5 * (num_nodes - 1) * num_nodes
        return compute_tour_lens(tours, d_mat)

def lns(node_coords, dist_matrices, net, max_steps, beam_size_init, beam_size_subproblems, reembed_steps_init, reembed_steps_subproblems, subproblem_size, patience=0, recenter=False, min_max=False):
    start_time = time()
    sol, _ = decode_subproblem(node_coords, dist_matrices, net, beam_size=beam_size_init, reembed_steps=reembed_steps_init)
    sol = sol[:,:-1]
    initial_sol_time = time() - start_time
    # decompose into subgraphs for resolving
    problem_size = node_coords.shape[1] - 1
    times = [initial_sol_time]
    solutions = [sol.clone()]
    timesteps_since_improvement = 0
    for i in range(max_steps):
        start_idx = np.random.randint(0,problem_size)
        num_segments = problem_size // subproblem_size
        batch_size = node_coords.shape[0]

        sol_idxs = torch.arange(start_idx, start_idx+(subproblem_size*num_segments)).reshape((-1, subproblem_size)) % problem_size
        node_idxs = sol[:,sol_idxs]
        segment_costs = dist_matrices[torch.arange(batch_size).reshape((-1, 1, 1)), node_idxs[:,:,:-1], node_idxs[:,:,1:]].sum(-1)
        
        subproblem_coords = node_coords[torch.arange(batch_size).reshape((-1, 1, 1)), node_idxs, :]
        subproblem_d_mat = dist_matrices[torch.arange(batch_size).reshape((-1, 1, 1)), node_idxs][torch.arange(batch_size).reshape((-1, 1, 1,)),torch.arange(num_segments).reshape((1, -1, 1,)),:,node_idxs]
        subproblem_coords = subproblem_coords.reshape(-1, subproblem_size, 2)
        subproblem_d_mat = subproblem_d_mat.reshape(-1, subproblem_size, subproblem_size)

        # subpoblem_coords [batch, points, 2]
        # 1. recenter to (0.5, 0.5)
        if recenter:
            center = subproblem_coords.mean(1, keepdim=True)
            shift = center - 0.5
            subproblem_coords = subproblem_coords - shift
        # 2. normalize to [0,1]
        if min_max:
            all_coords_view = subproblem_coords.view(subproblem_coords.shape[0], -1)
            min_xy = all_coords_view.min(-1, keepdim=True)[0]
            max_xy = all_coords_view.max(-1, keepdim=True)[0]
            subproblem_coords = (subproblem_coords - min_xy.unsqueeze(-1)) / ((max_xy - min_xy).unsqueeze(-1))
        
        subsol, _ = decode_subproblem(
            subproblem_coords, subproblem_d_mat, net, 
            beam_size=beam_size_subproblems, reembed_steps=reembed_steps_subproblems
        )
        subcost = subproblem_d_mat[torch.arange(subproblem_d_mat.shape[0]).reshape((-1, 1)), subsol[:,:-1], subsol[:,1:]].sum(-1)
        
        # compute acceptance criterion and replace segments with new segments
        improvement_mask = subcost < segment_costs.reshape(-1)
        
        replacement_mask = improvement_mask #| sa_mask
        node_idxs = node_idxs.view(batch_size*num_segments, subproblem_size)
        masked_node_idxs = node_idxs[replacement_mask]
        num_to_replace = masked_node_idxs.shape[0]
        node_idxs[replacement_mask] = masked_node_idxs[torch.arange(num_to_replace).reshape(-1,1), subsol[replacement_mask]]

        # new segments are stored in node_idxs, new segments now need to be backtransformed into the original solution
        sol[:,sol_idxs.reshape(-1)] = node_idxs.reshape(batch_size, -1) # replace sol
        # new_costs = compute_cost_and_check_feas(sol, dist_matrices)
        # best_cost[new_costs < best_cost] = new_costs[new_costs < best_cost]
        cur_time = time() - start_time
        times.append(cur_time)
        solutions.append(sol.clone())
    costs = torch.stack([compute_cost_and_check_feas(solution, dist_matrices) for solution in solutions])
    best_cost = costs.min(0)[0]
    # print(costs)
    # print(beam_size)
    return sol, best_cost, times, costs

def decode_subproblem(node_coords, dist_matrices, net, beam_size, reembed_steps):
    if beam_size == 1:
        tours, costs, _ = greedy_decoding_loop(node_coords, dist_matrices, net, reembed_steps)
    else:
        tours, costs, _ = beam_search_decoding_loop(node_coords, dist_matrices, net, beam_size, reembed_steps)
    return tours, costs
