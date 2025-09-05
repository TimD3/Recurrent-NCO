import argparse
import os
import lightning as L
from learning.tsp.lns import lns as lns_tsp
from learning.cvrp.lns import lns as lns_cvrp
from lightning.pytorch.loggers import WandbLogger
from args import add_common_args, add_common_training_args, add_lns_args
from utils.misc import get_opt_gap
from learning.common.data_iterator import DataIterator
from utils.exp import setup_traj_learner
import torch
import wandb
import numpy as np
import wandb as wb
import pandas as pd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='test trajectory learner')
    add_common_args(parser)
    add_lns_args(parser)
    # add_common_training_args(parser)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("medium")
    model = setup_traj_learner(args, is_test=True)
    data_iterator = DataIterator(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # model = torch.compile(model, fullgraph=False, dynamic=True)
    # args.lns_beam_sizes = args.lns_beam_sizes[0]
    # args.lns_subproblem_sizes = args.lns_subproblem_sizes[0]
    # args.lns_reembed_steps = args.lns_reembed_steps[0]

    # wandb_logger = WandbLogger(project=f"lls_{args.problem}{'_debug' if args.debug else ''}", save_dir=os.path.join(args.output_dir, "wb_logs"), config=args, settings=wandb.Settings(_disable_stats = not args.sys_metrics))

    # limit_train_batches, limit_val_batches, limit_test_batches = 1.0, 1.0, 1.0
    # if args.debug:
    #     limit_train_batches, limit_val_batches, limit_test_batches = 20, 2, 2

    # Pretty print args Namespace object
    # print("Arguments:")
    # for arg in vars(args):
    #     print(f"{arg}: {getattr(args, arg)}", flush=True)
    assert args.test_batch_size == 1, "Test batch size must be 1 for LNS"

    all_costs = []
    all_times = []
    # all_sols = []
    all_best_costs = []
    all_gaps = []
    all_best_gaps = []

    test_iterator = data_iterator.test_trajectories[0]
    for j, instance in enumerate(test_iterator):
        if args.debug and j >= 8:
            break
        with torch.inference_mode():
            if args.problem == "tsp":
                d_mat = instance['dist_matrices'].to(device)
                coords = instance['nodes_coord'].to(device)
                sol, best_cost, times, costs = lns_tsp(coords, d_mat, model.net, max_steps=args.lns_max_steps, beam_size_init=args.lns_beam_size_init, beam_size_subproblems=args.lns_beam_size_subproblems, reembed_steps_init=args.lns_reembed_steps_init, reembed_steps_subproblems=args.lns_reembed_steps_subproblems, subproblem_size=args.lns_subproblem_size, recenter=args.recenter, min_max=args.min_max)
            elif args.problem == "cvrp":
                d_mat = instance['dist_matrices'].to(device)
                coords = instance['node_coords'].to(device)
                demands = instance['demands'].to(device)
                capacities = instance['capacities'].to(device)
                sol, best_cost, times, costs = lns_cvrp(coords, d_mat, demands, capacities, model.net, max_steps=args.lns_max_steps, beam_size_init=args.lns_beam_size_init, beam_size_subproblems=args.lns_beam_size_subproblems, reembed_steps_init=args.lns_reembed_steps_init, reembed_steps_subproblems=args.lns_reembed_steps_subproblems, subproblem_size=args.lns_subproblem_size, recenter=args.recenter, min_max=args.min_max)
        all_costs.append(costs.cpu())
        all_times.append(times)
        # all_sols.append(sol.cpu())
        all_best_costs.append(best_cost.cpu())
        opt_value = instance["tour_len"].to(device)
        best_gap = 100*(best_cost - opt_value)/opt_value
        opt_gaps = 100*(costs - opt_value)/opt_value
        all_gaps.append(opt_gaps.cpu())
        all_best_gaps.append(best_gap.cpu())

    all_costs = np.array(all_costs).squeeze(2)
    all_gaps = np.array(all_gaps).squeeze(2)
    all_times = np.array(all_times)
    all_best_costs = np.array(all_best_costs)
    all_best_gaps = np.array(all_best_gaps)
    mean_best_costs = all_best_costs.mean()
    mean_best_gaps = all_best_gaps.mean()
    mean_time = all_times[:,-1].mean()

    time_df = pd.DataFrame(all_times)
    cost_df = pd.DataFrame(all_costs)
    gap_df = pd.DataFrame(all_gaps)
    avg_times_costs_df = pd.DataFrame({
        "times": all_times.mean(0), 
        "costs": all_costs.mean(0),
        "gaps": all_gaps.mean(0)
    })

    wb.init(
        project=f"{args.problem}_lns{'_debug' if args.debug else ''}",
        config=args,
        settings=wb.Settings(_disable_stats = True),
        # mode="offline",
        # dir=os.path.join(args.output_dir, "wb_logs_lns"),
    )

    wb.log({
        "mean_best_cost": mean_best_costs,
        "mean_best_gap": mean_best_gaps,
        "mean_time": mean_time,
    })


    # Convert the DataFrame into a W&B Table
    time_table = wandb.Table(dataframe=time_df)
    cost_table = wandb.Table(dataframe=cost_df)
    gap_table = wandb.Table(dataframe=gap_df)
    avg_times_costs_table = wandb.Table(dataframe=avg_times_costs_df)
    time_analysis_artifact = wandb.Artifact("time_analysis", type="time_analysis")
    time_analysis_artifact.add(time_table, "time_table")
    time_analysis_artifact.add(cost_table, "cost_table")
    time_analysis_artifact.add(gap_table, "gap_table")
    time_analysis_artifact.add(avg_times_costs_table, "avg_times_costs_table")
    wb.log_artifact(time_analysis_artifact)
    wb.log({
        "time_table": time_table,
        "cost_table": cost_table,
        "gap_table": gap_table,
        "avg_times_costs_table": avg_times_costs_table
    })
    wb.finish()

    # TODO:
    # start with fixed params beam_size, subproblem_size, recenter, min_max, reembed_steps
    # test combinations of params
    # plot results