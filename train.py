import argparse
import os
import lightning as L
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from args import add_common_args, add_common_training_args
from learning.common.data_iterator import DataIterator
from utils.exp import setup_traj_learner
from utils.lightning_utils import AbortTrainingOnModelNan, GradNormLogger, SizeSchedule, LossSpikeDetector, FindUnusedParameters, ScheduleFreeModelCheckpoint
import torch
import time
import wandb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='train trajectory learner')
    add_common_args(parser)
    add_common_training_args(parser)
    args = parser.parse_args()
    # unique checkpoint path based on timestamp
    model_save_dir = os.path.join(args.output_dir, "models", f"{int(time.time_ns())}")
    args.model_save_dir = model_save_dir
    if os.environ.get("SLURM_JOB_ID") is not None:
        args.job_id = os.environ.get("SLURM_JOB_ID")
    wandb_logger = WandbLogger(project=f"lls_{args.problem}{'_debug' if args.debug else ''}", save_dir=os.path.join(args.output_dir, "wb_logs"), config=args, settings=wandb.Settings(_disable_stats= not args.sys_metrics))

    torch.set_float32_matmul_precision("medium")
    # setup model
    model = setup_traj_learner(args)
    # setup dataloaders
    data_iterator = DataIterator(args)

    check_val_every_n_epoch = 10
    limit_train_batches, limit_val_batches, limit_test_batches = 1.0, 1.0, 1.0
    if args.debug:
        limit_train_batches, limit_val_batches, limit_test_batches = 20, 2, 2
        check_val_every_n_epoch = 1

    # setup callbacks
    callbacks = []
    # sizes = {"tsp": 100, "op": 101, "cvrp": 101}
    sizes = {"tsp": 100, "op": 101, "cvrp": 101}
    monitor = f"val_{args.problem}{sizes[args.problem]}_opt_gap_{args.reembed_steps[-1] if args.lls_training_strategy == "lls-only" else args.reembed_steps[0]}"
    print(f"Monitoring {monitor} for checkpointing")
    checkpoint_callback = ScheduleFreeModelCheckpoint(dirpath=args.model_save_dir, save_top_k=5, monitor=monitor, save_last=True)
    callbacks.append(checkpoint_callback)
    early_stop_callback = EarlyStopping(monitor=monitor, min_delta=0.00, patience=100//check_val_every_n_epoch, verbose=False, mode="min")
    callbacks.append(early_stop_callback)
    callbacks.append(LearningRateMonitor(logging_interval='step'))
    callbacks.append(AbortTrainingOnModelNan())
    # callbacks.append(LossSpikeDetector(threshold=1.))
    callbacks.append(GradNormLogger())
    # callbacks.append(FindUnusedParameters())

    if args.seq_len_start_value is not None:
        callbacks.append(SizeSchedule(args.seq_len_start_value, args.seq_len_end_value, args.seq_len_end_epoch, args.seq_len_start_epoch, log_schedule=True))

    # Pretty print args Namespace object
    print("Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}", flush=True)

    #setup trainer
    trainer = L.Trainer(accelerator="auto", devices=-1 if torch.cuda.is_available() else 1, strategy=args.strategy, logger=wandb_logger, callbacks=callbacks, max_epochs=args.nb_total_epochs, precision=args.precision, check_val_every_n_epoch=check_val_every_n_epoch, limit_train_batches=limit_train_batches, limit_val_batches=limit_val_batches, limit_test_batches=limit_test_batches, log_every_n_steps=250 if not args.debug else 1, enable_progress_bar=args.debug, gradient_clip_val=args.gradient_clip_val, gradient_clip_algorithm=args.gradient_clip_algorithm, accumulate_grad_batches=args.accumulate_grad_batches)
    # trainer = L.Trainer(accelerator="cpu", strategy="ddp", devices=2, logger=wandb_logger, max_epochs=args.nb_total_epochs, precision=args.precision, check_val_every_n_epoch=1, limit_train_batches=limit_train_batches, limit_val_batches=limit_val_batches, limit_test_batches=limit_test_batches, log_every_n_steps=5, enable_progress_bar=False)
    
    trainer.fit(model=model, train_dataloaders=data_iterator.train_trajectories, val_dataloaders=data_iterator.val_trajectories, ckpt_path=args.resume_path)

    from lightning.fabric.loggers.logger import _DummyExperiment
    if isinstance(wandb_logger.experiment, _DummyExperiment):
        print("Not rank zero, skipping modifying config")
    else:
        wandb_logger.experiment.config.update({"best_model_path" : checkpoint_callback.best_model_path})
