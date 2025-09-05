

import os
import torch
import time
from model.lls_model import LLSModel
from lightning import seed_everything
from learning.common.traj_learner import TrajectoryLearner

def setup_traj_learner(args, is_test=False):
    print(args)
    seed_everything(args.seed)
    if args.problem == "tsp":
        node_input_dim = 2
    elif args.problem == "kp":
        node_input_dim = 3
    elif args.problem == "cvrp" or args.problem == "op":
        node_input_dim = 4

    if is_test and args.pretrained_model != "":
        # extract the model parameters from the checkpoint
        params = torch.load(args.pretrained_model, map_location="cpu")["hyper_parameters"]
        args.dim_emb = params["dim_emb"]
        args.dim_ff = params["dim_ff"]
        args.activation_ff = params["activation_ff"]
        args.nb_layers_encoder = params["nb_layers_encoder"]
        args.nb_heads = params["nb_heads"]
        # args.activation_attention = params["activation_attention"]
        args.dropout = params["dropout"]
        # args.batchnorm = params["batchnorm"]
        args.lls_emb_size = params["lls_emb_size"]
        args.lls_dim_ff = params["lls_dim_ff"]
        args.lls_activation_ff = params["lls_activation_ff"]
        args.lls_nb_layers = params["lls_nb_layers"]
        args.lls_nb_heads = params["lls_nb_heads"]
        args.norm = params["norm"]
        args.pre_norm = params["pre_norm"]
        args.use_separate_decoder = params["use_separate_decoder"]
        # args.use_timesteps = params["use_timesteps"]
        args.sa_first = params["sa_first"]
        args.share_begin_end_tokens = params["share_begin_end_tokens"]
        args.residuum_type = params["residuum_type"]
        args.crossattention_type = params["crossattention_type"]
        # args.v2 = params["v2"]
    net = LLSModel(node_input_dim, args.dim_emb, args.dim_ff, args.activation_ff, args.nb_layers_encoder, args.nb_heads, args.lls_emb_size, args.lls_dim_ff, args.lls_activation_ff, args.lls_nb_layers, args.lls_nb_heads, args.dropout, args.norm, args.pre_norm, problem=args.problem, separate_decoder=args.use_separate_decoder, sa_first=args.sa_first, share_begin_end_tokens=args.share_begin_end_tokens, residuum_type=args.residuum_type, crossattention_type=args.crossattention_type)

    if args.pretrained_model != "":
        # loads the the checkpoint weights if weights match with net and overrides the args, for testing ensure strict=True to ensure the model is loaded correctly
        print(f"Loading pretrained model from {args.pretrained_model}")
        traj_learner = TrajectoryLearner.load_from_checkpoint(args.pretrained_model, args=args, net=net, strict=is_test)
    else:
        traj_learner = TrajectoryLearner(args, net)

    # unfreeze all parameters and then freeze them depending on strategy
    traj_learner.unfreeze()

    if is_test:
        traj_learner.freeze()
    else:
        if args.lls_training_strategy == "lls-freeze":
            print("Freezing only LLS module and training all other parameters")
            for name, param in traj_learner.named_parameters():
                if "lls" in name:
                    print(f"Freezing {name}")
                    param.requires_grad = False

        elif args.lls_training_strategy == "lls-only":
            print("Training only LLS module and freezing all other parameters")
            for name, param in traj_learner.named_parameters():
                if "lls" not in name:
                    print(f"Freezing {name}")
                    param.requires_grad = False
    return traj_learner