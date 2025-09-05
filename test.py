

import argparse
import os
import lightning as L
from lightning.pytorch.loggers import WandbLogger
from args import add_common_args, add_common_training_args
from learning.common.data_iterator import DataIterator
from utils.exp import setup_traj_learner
import torch
import wandb

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='test trajectory learner')
    add_common_args(parser)
    # add_common_training_args(parser)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("medium")
    model = setup_traj_learner(args, is_test=True)
    data_iterator = DataIterator(args)

    wandb_logger = WandbLogger(project=f"lls_test_{args.problem}{'_debug' if args.debug else ''}", save_dir=os.path.join(args.output_dir, "wb_logs_test"), config=args, settings=wandb.Settings(_disable_stats = not args.sys_metrics))

    limit_train_batches, limit_val_batches, limit_test_batches = 1.0, 1.0, 1.0
    if args.debug:
        limit_train_batches, limit_val_batches, limit_test_batches = 20, 10, 10

    # Pretty print args Namespace object
    print("Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}", flush=True)

    trainer = L.Trainer(accelerator="auto", devices=-1 if torch.cuda.is_available() else 1, strategy=args.strategy, logger=wandb_logger, callbacks=None, precision=args.precision, limit_train_batches=limit_train_batches, limit_val_batches=limit_val_batches, limit_test_batches=limit_test_batches, enable_progress_bar=args.debug)
    trainer.test(model=model, dataloaders=data_iterator.test_trajectories)