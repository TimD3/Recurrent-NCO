import torch
from torch import Tensor
from torch.nn import Module
from learning.cvrp.decoding import greedy_decoding_loop as gdl, beam_search_decoding_loop as bdl, DecodingSubPb, greedy_decoding_step, beam_search_decoding_step
# from learning.cvrp.decoding import greedy_decoding_step, beam_search_decoding_loop
import copy
import numpy as np
from utils.misc import compute_tour_lens
from time import time

def permute_tour(sol, via_depots):
    # route_end_points = torch.cat((torch.argwhere(via_depots)[:,1], torch.tensor([sol.shape[-1]], device=via_depots.device)), dim=0)
    # route_start_points = route_end_points.roll(1)
    # route_start_points[0] = 1
    via_depots[0,1] = True
    route_start_points = torch.argwhere(via_depots)[:,1]
    route_end_points = route_start_points.roll(-1)
    route_end_points[-1] = sol.shape[-1]
    rand_perm = torch.randperm(route_start_points.shape[0])
    permuted_route_start_points = route_start_points[rand_perm]
    permuted_route_end_points = route_end_points[rand_perm]
    idxs = torch.concatenate([torch.arange(permuted_route_start_points[i], permuted_route_end_points[i]) for i in range(permuted_route_start_points.shape[0])])
    sol[0,1:] = sol[0,idxs]
    via_depots[0,1:-1] = via_depots[0,idxs]
    via_depots[0,1] = False
    return sol, via_depots

def compute_cost_and_check_feas(tour, via_depot, d_mat, demand, capacity):
    cost = d_mat[tour[0:-1][~via_depot[1:-1]], tour[1:][~via_depot[1:-1]]].sum() \
            + d_mat[tour[0:-1][via_depot[1:-1]], 0].sum() \
            + d_mat[0, tour[1:][via_depot[1:-1]]].sum() \
            + d_mat[tour[-1], tour[0]]
    # check feasibility
    # contains all nodes
    num_nodes = tour.shape[0] - 1
    assert num_nodes * (num_nodes + 1) * 0.5 == tour.sum(), "Not all nodes are served"
    
    # capacities check
    cum_demand = 0
    for i in range(num_nodes+1):
        node = tour[i]
        if via_depot[i]:
            assert cum_demand <= capacity, f"Capacity exceeded at node {node} with demand {demand[node]} and cum demand {cum_demand}"
            cum_demand = demand[node].clone()
        else:
            cum_demand += demand[node]
    return cost

def lns(node_coords, dist_matrices, demands, capacities, net, max_steps, beam_size_init, beam_size_subproblems, reembed_steps_init, reembed_steps_subproblems, subproblem_size, patience=0, recenter=False, min_max=False):
    start_time = time()
    device = node_coords.device
    sol, via_depots, cost, = decode_problem(node_coords, dist_matrices, demands, capacities, net, beam_size=beam_size_init, reembed_steps=reembed_steps_init)
    # print(cost)
    sol = sol[:,:-1]
    initial_sol_time = time() - start_time
    # decompose into subgraphs for resolving
    problem_size = node_coords.shape[1] - 1
    times = [initial_sol_time]
    solutions = [(sol.clone(), via_depots.clone())]
    # cost_improvement = 0.
    for i in range(max_steps):
        sol, via_depots = permute_tour(sol, via_depots)
        sol_without_depot = sol[:,1:]
        via_depots_without_depot = via_depots[:,1:-1]
        # subproblem must end at a depot since during training, the model only gets start and end node information and end node was implicitly always the depot
        # we additionally shuffle the routes at every iteration to increase diversity in the procedure
        route_idxs = torch.cat((torch.argwhere(via_depots)[:,1], torch.tensor([sol.shape[-1]], device=via_depots.device)), dim=0)
        route_idxs = route_idxs[route_idxs > subproblem_size]
        subproblem_end_idx = route_idxs[np.random.randint(0,route_idxs.shape[0])] - 1 
        subproblem_start_idx = subproblem_end_idx - subproblem_size
        sol_idxs = torch.arange(subproblem_start_idx, subproblem_end_idx) % sol_without_depot.shape[1]

        node_idxs = sol_without_depot[:,sol_idxs]
        node_idxs_w_depot = torch.cat((node_idxs, torch.zeros((1,1), dtype=int, device=device)), dim=1)
        via_depots_segment = torch.cat((via_depots_without_depot[:,sol_idxs], torch.zeros((1,1), dtype=bool, device=device)), dim=1)
        segment_costs = dist_matrices[0, node_idxs_w_depot[0, 0:-1][~via_depots_segment[0,1:]], node_idxs_w_depot[0, 1:][~via_depots_segment[0,1:]]].sum(-1) \
            + (dist_matrices[0, node_idxs_w_depot[0, 1:][via_depots_segment[0,1:]], -1] \
            + dist_matrices[0, node_idxs_w_depot[0, 0:-1][via_depots_segment[0,1:]], -1]).sum(-1)
        
        start_idx = sol_idxs[0].item()
        cap = capacities[0].item()
        while (not via_depots_without_depot[0, start_idx]) and start_idx != 0:
            cap = cap - demands[:,sol_without_depot[0, start_idx]] # wrong
            start_idx -= 1
        cap = cap - demands[:,sol_without_depot[0, start_idx]]
        assert cap >= 0, "something is wrong with the initial capacity"

        subproblem_coords = node_coords[0, node_idxs_w_depot]
        sub_problem_demands = demands[0, node_idxs_w_depot]
        subproblem_d_mat = dist_matrices[0, node_idxs_w_depot, node_idxs_w_depot.transpose(1,0)].unsqueeze(0)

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

        
        subpath, sub_via_depots, sub_lenghts = decode_subproblem(
            subproblem_coords, subproblem_d_mat, sub_problem_demands, capacities, cap, 
            net, beam_size=beam_size_subproblems, reembed_steps=reembed_steps_subproblems
        )
        # sub_costs = subproblem_d_mat[0, subpath[0, 0:-1][~sub_via_depots[0,1:]], subpath[0, 1:][~sub_via_depots[0,1:]]].sum(-1) + \
        #     (subproblem_d_mat[0, subpath[0, 1:][sub_via_depots[0,1:]], -1] + \
        #      subproblem_d_mat[0, subpath[0, 0:-1][sub_via_depots[0,1:]], -1]).sum(-1)

        # assert torch.allclose(sub_lenghts, sub_costs)
        improvement = sub_lenghts < segment_costs
        if improvement:
            # cost_improvement += segment_costs - sub_lenghts
            # print(f"Improvement of {segment_costs - sub_costs:.4f} found in iteration {i}")
            sol_without_depot[:,sol_idxs[1:]] = node_idxs_w_depot[0][subpath[0]][1:-1]
            via_depots_without_depot[:,sol_idxs[1:]] = sub_via_depots[0, 1:-1]

        cur_time = time() - start_time
        times.append(cur_time)
        solutions.append((sol.clone(), via_depots.clone()))
    costs = torch.stack([compute_cost_and_check_feas(solution[0][0], solution[1][0] , dist_matrices[0], demands[0], capacities[0]) for solution in solutions])
    best_cost = costs.min(0)[0]
    # assert torch.allclose(best_cost, cost-cost_improvement), "Cost mismatch"
    return (sol, via_depots), best_cost.unsqueeze(0), times, costs.unsqueeze(1)

def decode_subproblem(node_coords, dist_matrices, demands, capacities, current_remaining_cap, net, beam_size, reembed_steps):
    if beam_size == 1:
        paths, via_depots, lenghts, latencies = greedy_decoding_loop(node_coords, dist_matrices, demands, capacities, current_remaining_cap, net, reembed_steps)
    else:
    # TODO: add beam search decoding
        paths, via_depots, lenghts, latencies = beam_search_decoding_loop(node_coords, dist_matrices, demands, capacities, current_remaining_cap, net, beam_size, reembed_steps)
    return paths, via_depots, lenghts

def decode_problem(node_coords, dist_matrices, demands, capacities, net, beam_size, reembed_steps):
    if beam_size == 1:
        paths, via_depots, lenghts, latencies  = gdl(node_coords, dist_matrices, demands, capacities, net, reembed_steps)
    else:
        paths, via_depots, lenghts, latencies  = bdl(node_coords, dist_matrices, demands, capacities, net, beam_size, reembed_steps)
    return paths, via_depots, lenghts

def greedy_decoding_loop(node_coords: Tensor, adj_matrices: Tensor, demands: Tensor, capacities: Tensor, current_remaining_cap: Tensor, 
                         net: Module, reembed_steps: int = 1) -> Tensor:
    bs, num_nodes, _ = node_coords.shape
    original_idxs = torch.tensor(list(range(num_nodes)), device=node_coords.device)[None, :].repeat(bs, 1)
    paths = torch.zeros((bs, num_nodes), dtype=torch.long, device=node_coords.device)
    via_depots = torch.full((bs, num_nodes), False, dtype=torch.bool, device=node_coords.device)
    # initial_capacities = copy.deepcopy(capacities).unsqueeze(-1)
    initial_capacities = current_remaining_cap.unsqueeze(-1)
    paths[:, -1] = num_nodes - 1
    lenghts = torch.zeros(bs, device=node_coords.device)
    latencies = []
    sub_problem = DecodingSubPb(node_coords, adj_matrices, demands, initial_capacities, original_idxs)
    for dec_pos in range(1, num_nodes - 1):
        idx_selected, via_depot, sub_problem, fpl = greedy_decoding_step(capacities, sub_problem, net, reembed_next_step=dec_pos % reembed_steps == 0, recurrent=True)
        paths[:, dec_pos] = idx_selected
        via_depots[:, dec_pos] = via_depot
        latencies.append(fpl)

        # compute lenghts for direct edges
        direct_edge_costs = adj_matrices[~via_depots[:, dec_pos],
                                                         paths[~via_depots[:, dec_pos], dec_pos-1],
                                                         paths[~via_depots[:, dec_pos], dec_pos]]
        lenghts[~via_depots[:, dec_pos]] += direct_edge_costs
        # compute lenghts for edges via depot
        depot_edge_costs = adj_matrices[via_depots[:, dec_pos],
                                                        paths[via_depots[:, dec_pos], dec_pos-1],
                                                        paths[via_depots[:, dec_pos], -1]] +\
                                           adj_matrices[via_depots[:, dec_pos],
                                                        paths[via_depots[:, dec_pos], -1],
                                                        paths[via_depots[:, dec_pos], dec_pos]]
        
        lenghts[via_depots[:, dec_pos]] += depot_edge_costs
        # print(f"{direct_edge_costs.item() if direct_edge_costs.shape[0] != 0 else 0:.3f}, {depot_edge_costs.item() if depot_edge_costs.shape[0] != 0 else 0:.3f}")
    assert torch.count_nonzero(sub_problem.current_capacities < 0) == 0
    lenghts += adj_matrices[torch.arange(bs), paths[:, -2], paths[:, -1]]

    return paths, via_depots, lenghts, latencies

def beam_search_decoding_loop(node_coords: Tensor, adj_matrices: Tensor, demands: Tensor, capacities: Tensor, current_remaining_cap: Tensor,
                              net: Module, beam_size: int, reembed_steps: int = 1) -> Tensor:
    bs, num_nodes, _ = node_coords.shape  # (including repetition of begin=end node)
    original_idxs = torch.tensor(list(range(num_nodes)), device=node_coords.device)[None, :].repeat(bs, 1)
    paths = torch.zeros((bs * beam_size, num_nodes), dtype=torch.long, device=node_coords.device)
    via_depots = torch.full((bs * beam_size, num_nodes), False, dtype=torch.bool, device=node_coords.device)
    paths[:, -1] = num_nodes - 1
    latencies = []

    initial_capacities = current_remaining_cap.unsqueeze(-1)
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
                                                        paths[via_depots[:, dec_pos], -1]] + \
                                           adj_matrices[via_depots[:, dec_pos],
                                                        paths[via_depots[:, dec_pos], -1],
                                                        paths[via_depots[:, dec_pos], dec_pos]]

    lenghts += adj_matrices[torch.arange(bs * beam_size), paths[:, -2], paths[:, -1]]

    lenghts = lenghts.reshape(bs, -1)
    paths = paths.reshape(bs, -1, num_nodes)
    via_depots = via_depots.reshape(bs, -1, num_nodes)
    min_lenghts = torch.argmin(lenghts, dim=1)
    return paths[torch.arange(bs), min_lenghts], via_depots[torch.arange(bs), min_lenghts],\
           lenghts[torch.arange(bs), min_lenghts], latencies