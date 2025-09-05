

from typing import Any, Dict
import torch
from torch import nn
from learning.tsp.decoding import decode as decode_tsp
from learning.cvrp.decoding import decode as decode_cvrp
from learning.op.decoding import decode as decode_op
from utils.misc import get_opt_gap
import lightning as L
import time
from schedulefree import AdamWScheduleFree

class TrajectoryLearner(L.LightningModule):

    def __init__(self, args, net):
        # same supervisor is used for training and testing, during testing we do not have optimizer etc.
        super().__init__()
        self.save_hyperparameters(args, ignore=['net'])
        self.args = args
        self.net = net
        self.loss = nn.CrossEntropyLoss(reduction="mean")

    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        rezero_weights = set()
        for pn, p in self.named_parameters():
            if pn.endswith('alpha'):
                # rezero weights will have a different learning rate
                rezero_weights.add(pn)
            elif pn.endswith('bias') or pn.endswith('begin_end_tokens'):
                # all biases will not be decayed
                no_decay.add(pn)
            else:
                decay.add(pn)

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = (decay & no_decay) | (decay & rezero_weights) | (no_decay & rezero_weights)
        union_params = decay | no_decay | rezero_weights
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay/rezero sets!" % (str(inter_params), )
        assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay/rezero set!" \
                                                    % (str(param_dict.keys() - union_params), )

        # create the pytorch optimizer object
        optim_groups = [
            {"name": "rezero", "params": [param_dict[pn] for pn in sorted(list(rezero_weights))], "lr": self.args.rezero_lr if self.args.rezero_lr is not None else self.args.lr ,"weight_decay": self.args.weight_decay},
            {"name": "decayed_params", "params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": self.args.weight_decay},
            {"name": "non_decayed_params", "params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        if self.args.optimizer == "adam":
            optimizer = torch.optim.AdamW(optim_groups, lr=self.args.lr)
        elif self.args.optimizer == "schedulefree":
            optimizer = AdamWScheduleFree(optim_groups, lr=self.args.lr, warmup_steps=self.args.warmup_steps)
            return {"optimizer": optimizer}
        else:
            raise ValueError(f"Unknown optimizer {self.args.optimizer}")

        steps_per_epoch = self.trainer.estimated_stepping_batches // self.trainer.max_epochs

        def warmup(current_step: int):
            if current_step < self.args.warmup_steps:  # current_step / warmup_steps * base_lr
                return float(current_step / self.args.warmup_steps)
            else:                                 # (num_training_steps - current_step) / (num_training_steps - warmup_steps) * base_lr
                return float(self.args.decay_rate ** (current_step // (steps_per_epoch * self.args.decay_every)))
            
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup)
        
        # lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.args.decay_rate)
        lr_scheduler_config = {
            "scheduler": lr_scheduler,
            "interval": "step",
            "frequency": 1,
        }
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    def training_step(self, batch, batch_idx):
        # print("---------------Training step---------------------")

        step_metrics = {}
        if self.args.lls_training_strategy == "lls-only":

            inputs = self.prepare_sequence_training_inputs(batch)
            imitation_loss = torch.tensor(0., device=inputs[0][0].device)
            with torch.no_grad():
                initial_features, initial_kwargs = inputs[0]
                _, embedding = self.net(initial_features, decode=False, **initial_kwargs)

            t = torch.ones((initial_features.shape[0]), device=initial_features.device)
            # if len(inputs) == 1:
                # not enough steps to compute loss, need at east 2 steps before problem ends
                # print(f"Not enough steps to compute loss at step {batch_idx}")
                # return None
            for features, kwargs in inputs[1:]:
                remaining = embedding[:,1:,:]
                removed = embedding[:,0,:].unsqueeze(1)
                student_logits, embedding = self.net(features, t=t, remaining=remaining, removed=removed, decode=True, **kwargs)
                ground_truth = kwargs["imitation_target"]
                imitation_loss += self.loss(student_logits, ground_truth)
                t=t+1.

            if len(inputs[1:]) == 0:
                imitation_loss = torch.tensor(0., device=inputs[0][0].device, requires_grad=True)

            # TODO: optionally detach embedding every n steps for truncated backpropagation
            loss = imitation_loss

        elif self.args.lls_training_strategy == "lls-freeze":
            
            features, kwargs = self.prepare_one_step_training_inputs(batch)
            output_scores, _ = self.net(features, **kwargs)
            ground_truth = kwargs["imitation_target"]
            loss = self.loss(output_scores, ground_truth)
        else:
            raise ValueError(f"Unknown training strategy {self.args.lls_training_strategy}")
        step_metrics["training_loss"] = loss

        self.log_dict(step_metrics, on_epoch=True, sync_dist=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        # this is the validation loop
        decoding_metrics, metrics, problem_size = self.get_minibatch_val_test_metrics(batch)
        res = {f'val_{k}': v for k, v in decoding_metrics.items()}
        self.log_dict(res, on_epoch=True, sync_dist=True, add_dataloader_idx=False)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        # this is the test loop
        res = {}
        decoding_metrics, metrics, problem_size = self.get_minibatch_val_test_metrics(batch)
        if self.trainer.limit_test_batches == 1.0 and not isinstance(self.trainer.limit_test_batches, int):
            # only measure accuracy metrics for full test set
            res.update({f'test_{k}': v for k, v in decoding_metrics.items()})
        # res.update({f'test_{k}': v for k, v in decoding_metrics.items()})
        if self.trainer.test_dataloaders[dataloader_idx].batch_size == 1:
            # only measure speed metrics for batch size 1
            if "decoding_duration_1" in metrics:
                full_duration = metrics["decoding_duration_1"]
                for key in metrics:
                    if key.startswith("decoding_duration_"):
                        reembed_steps = key.split("_")[-1]
                        if reembed_steps == "1":
                            continue
                        else:
                            res[f"speedup_{reembed_steps}_{problem_size}"] = full_duration / metrics[key]
            res.update({f'test{problem_size}_{k}': v for k, v in metrics.items()})
        self.log_dict(res, on_epoch=True, sync_dist=True, add_dataloader_idx=False)

    def get_minibatch_val_test_metrics(self, data):
        metrics = {}
        # autoregressive decoding
        
        decoding_metrics = {}
        for i in self.args.reembed_steps:
            # print(f"------------------------ Reembeddings steps: {i} ---------------------------------")
            if self.args.problem == "tsp":
                node_coords, dist_matrices, opt_value = data['nodes_coord'], data['dist_matrices'], data['tour_len']
                problem_size = node_coords.shape[1] -1
                predicted_tours, predicted_tour_lens, decoding_duration, avg_latency = decode_tsp(node_coords, dist_matrices, self.net, self.args.beam_size, i)
                opt_gap = get_opt_gap(predicted_tour_lens, opt_value)
                decoding_metrics.update({f"tsp{problem_size}_opt_gap_{i}": opt_gap, f"tsp{problem_size}_tour_len_{i}": predicted_tour_lens.mean()})
            elif self.args.problem == "op":
                node_coords, node_values, upper_bounds, dist_matrices, opt_value = data['node_coords'], data['node_values'], data['upper_bounds'], data['dist_matrices'], data['collected_rewards']
                problem_size = node_coords.shape[1] -1
                predicted_tours, predicted_values, decoding_duration, avg_latency  = decode_op(node_coords, node_values, upper_bounds, dist_matrices, self.net, self.args.beam_size, i)
                opt_gap = -get_opt_gap(predicted_values, opt_value)
                decoding_metrics.update({f"op{problem_size}_opt_gap_{i}": opt_gap, f"op{problem_size}_collected_rewards_{i}": predicted_values.mean()})
            elif self.args.problem == "cvrp":
                dist_matrices, node_coords, demands, capacities, opt_value  = data['dist_matrices'], data['node_coords'], data['demands'], data['capacities'], data['tour_len']
                problem_size = node_coords.shape[1] - 1
                predicted_tours, predicted_tour_lens, decoding_duration, avg_latency = decode_cvrp(node_coords, dist_matrices, demands, capacities, self.net, self.args.beam_size, make_tours = True, reembed_steps = i)
                opt_gap = get_opt_gap(predicted_tour_lens, opt_value)
                decoding_metrics.update({f"cvrp{problem_size}_opt_gap_{i}": opt_gap, f"cvrp{problem_size}_tour_len_{i}": predicted_tour_lens.mean()})
                
            metrics[f"decoding_duration_{i}"] = decoding_duration
            metrics[f"avg_latency_{i}"] = avg_latency
        return decoding_metrics, metrics, problem_size
    
    def prepare_one_step_training_inputs(self, data):
        if self.args.problem == "tsp":
            inputs = data[f"nodes_coord_s"]
            targets = torch.ones((data[f"nodes_coord_s"].shape[0]), dtype=torch.long, device=data[f"nodes_coord_s"].device)
            kwargs = {"imitation_target": targets}

        elif self.args.problem == "op":
            node_coords = data[f"node_coords_s"]
            node_values = data[f"node_values_s"]
            upper_bounds = data[f"upper_bounds_s"]

            dist_matrices = data[f"dist_matrices_s"]
            inputs = torch.cat([node_coords, node_values.unsqueeze(-1),
                            upper_bounds.unsqueeze(-1).repeat(1, node_coords.shape[1]).unsqueeze(-1)],
                            dim=-1)
            targets = torch.ones((inputs.shape[0]), dtype=torch.long, device=inputs.device)
            kwargs = {"dist_matrices": dist_matrices, "imitation_target": targets}

        elif self.args.problem == "cvrp":
            node_coords = data[f"node_coords_s"]
            demands = data[f"demands_s"]
            capacities = data[f"capacities_s"]
            remaining_capacities = data[f"remaining_capacities_s"]
            via_depots = data[f"via_depots_s"]
            # x_coord, y_coord, demand, current_capacity
            
            inputs = torch.cat([node_coords, 
                                (demands / capacities.unsqueeze(-1)).unsqueeze(-1),
                                (remaining_capacities / capacities).unsqueeze(-1).repeat(1, node_coords.shape[1]).unsqueeze(-1)], 
                                dim=-1)
               
            targets = torch.full((node_coords.shape[0], ), 2, dtype=torch.long, device=node_coords.device)
            # update ground truth for edges via depot
            targets[via_depots[:, 1] == 1.] += 1
            kwargs = {"demands": demands, "remaining_capacities": remaining_capacities, "imitation_target": targets}

        return inputs, kwargs
    
    def prepare_sequence_training_inputs(self, data):
        inputs = []
        if self.args.problem == "tsp":
            nodes = data["nodes_coord_s"]
            num_nodes = nodes.shape[1]
            for i in range(0, num_nodes-3):
                features = nodes[:,i:,]
                targets = torch.ones((features.shape[0]), dtype=torch.long, device=features.device)
                kwargs = {"imitation_target": targets}
                inputs.append((features, kwargs))
        
        elif self.args.problem == "cvrp":
            num_nodes = data["node_coords_s"].shape[1]
            for i in range(0, num_nodes-3):
                original_idx = data["node_coords"].shape[1] - data["node_coords_s"].shape[1] + i
                step_data = {
                    k:data[k] for k in ['dist_matrices', 'node_coords', 'demands', 'capacities', 'remaining_capacities', 'tour_len', 'via_depots', 'capacities_s', 'tour_len_s']
                }
                step_data.update({
                    "node_coords_s": data["node_coords_s"][:,i:],
                    "demands_s": data["demands_s"][:,i:],
                    "via_depots_s": data["via_depots_s"][:,i:],
                    "dist_matrices_s": data["dist_matrices_s"][:,i:,i:],
                    "remaining_capacities_s": data["remaining_capacities"][:, original_idx]
                })

                features, kwargs = self.prepare_one_step_training_inputs(step_data)
                inputs.append((features, kwargs))

        elif self.args.problem == "op":
            sol_length = data['solution_lengths_s'].min()
            cum_dists = data["dist_matrices_s"][:, torch.arange(0,sol_length-1), torch.arange(1,sol_length)].cumsum(-1)
            cum_dists = torch.cat((torch.zeros((cum_dists.shape[0],1), device=cum_dists.device), cum_dists), dim=-1)
            upper_bounds = data['upper_bounds_s'].unsqueeze(1) - cum_dists
            for i in range(0, sol_length-1):
                node_coords = data['node_coords_s'][:,i:,]
                node_values = data[f"node_values_s"][:,i:]
                upper_bound = upper_bounds[:,i]
                dist_matrices = data[f"dist_matrices_s"][:,i:,i:]
                features = torch.cat([node_coords, node_values.unsqueeze(-1),
                            upper_bound.unsqueeze(-1).repeat(1, node_coords.shape[1]).unsqueeze(-1)],
                            dim=-1)
                targets = torch.ones((features.shape[0]), dtype=torch.long, device=features.device)
                kwargs = {"dist_matrices": dist_matrices, "imitation_target": targets}
                inputs.append((features, kwargs))

        if self.args.max_seq_len is not None:
            inputs = inputs[:self.args.max_seq_len]
        return inputs
    
    def on_load_checkpoint(self, checkpoint: dict) -> None:
        state_dict = checkpoint["state_dict"]
        model_state_dict = self.state_dict()
        is_changed = False
        for k in state_dict:
            if k in model_state_dict:
                if state_dict[k].shape != model_state_dict[k].shape:
                    print(f"Skip loading parameter: {k}, "
                                f"required shape: {model_state_dict[k].shape}, "
                                f"loaded shape: {state_dict[k].shape}")
                    state_dict[k] = model_state_dict[k]
                    is_changed = True
            else:
                print(f"Dropping parameter {k}")
                is_changed = True

        if is_changed:
            print("Some parameters were dropped or changed shape, dropping the optimizer state")
            checkpoint.pop("optimizer_states", None)

    def set_optimizer_state(self, state: str):
        opts = self.optimizers()
        if not isinstance(opts, list):
            opts = [opts]

        for opt in opts:
            if isinstance(opt, AdamWScheduleFree):
                if state == "train":
                    opt.train()
                elif state == "eval":
                    opt.eval()
                else:
                    raise ValueError(f"Unknown train state {state}")

    def on_train_epoch_start(self) -> None:
        self.set_optimizer_state("train")

    def on_validation_epoch_start(self) -> None:
        self.set_optimizer_state("eval")