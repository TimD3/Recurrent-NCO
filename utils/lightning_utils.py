from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.utilities import grad_norm
import torch
from schedulefree import AdamWScheduleFree

class SizeSchedule(Callback):
    def __init__(self, starting_value: int, end_value: int, end_epoch: int, starting_epoch: int = 0, log_schedule: bool = False) -> None:
        super().__init__()
        self.starting_value = starting_value
        self.end_value = end_value
        self.starting_epoch = starting_epoch
        self.end_epoch = end_epoch
        self.log_schedule = log_schedule
        assert starting_value is not None, "Starting value must be provided"
        assert end_value is not None, "End value must be provided"
        assert starting_epoch is not None, "Starting epoch must be provided"
        assert end_epoch is not None, "End epoch must be provided"
        assert starting_epoch < end_epoch, "Starting epoch must be less than end epoch"

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        trainer.max_seq_len = int(self.starting_value)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.current_epoch >= self.starting_epoch and trainer.current_epoch < self.end_epoch:
            val = int(self.starting_value + (self.end_value - self.starting_value) * (trainer.current_epoch - self.starting_epoch) / (self.end_epoch - self.starting_epoch))
        elif trainer.current_epoch >= self.end_epoch:
            val = int(self.end_value)
        else:
            val = int(self.starting_value)
        trainer.max_seq_len = val
        if self.log_schedule:
            self.log_dict({"max_seq_len": trainer.max_seq_len}, on_step=False, on_epoch=True)

class MyPrintingCallback(Callback):
    def on_train_start(self, trainer, pl_module):
        print("Training is starting")

    def on_train_end(self, trainer, pl_module):
        print("Training is ending")

class AbortTrainingOnModelNan(Callback):
    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        for name, param in pl_module.named_parameters():
            if torch.isnan(param).any():
                print(f"Model has NaN values in {name}", flush=True)
                trainer.should_stop = True
                break

class GradNormLogger(Callback):
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        norms = grad_norm(pl_module, norm_type=2)
        # device = norms['grad_2.0_norm/lls_input_emb.bias'].device
        # norms['grad_2.0_norm_total'] = norms['grad_2.0_norm_total'].to(device)
        # for some reason grad norm total is not on the same device as the rest of the norms, which causes a problem with sync_dist when ddp is used
        # we can fix it either by the above two lines or turning off sync_dist
        self.log_dict(norms, on_step=True, on_epoch=False)

class LossSpikeDetector(Callback):
    def __init__(self, threshold: float = 1e6, patience_epochs=1) -> None:
        super().__init__()
        self.threshold = threshold
        self.patience_epochs = patience_epochs

    def on_train_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx) -> None:
        if outputs["loss"] > self.threshold and trainer.current_epoch + 1 > self.patience_epochs:
            print(f"Loss spike detected: {outputs['loss']:.7f} batch_idx: {batch_idx} epoch {trainer.current_epoch}")
            print({key:batch[key].shape for key in batch}, flush=True)

class FindUnusedParameters(Callback):
    def on_after_backward(self, trainer: Trainer, pl_module: LightningModule) -> None:
        print("on_after_backward exit")
        for name, param in pl_module.named_parameters():
            if param.grad is None:
                print(name, param.requires_grad)
        print("on_after_backward exit")

class ScheduleFreeModelCheckpoint(ModelCheckpoint):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        opts = trainer.optimizers
        if not isinstance(opts, list):
            opts = [opts]

        # save current train/eval state so that we can restore them
        states = []
        for opt in opts:
            if isinstance(opt, AdamWScheduleFree):
                # probe optimizer state by checking the train state of the first parameter group
                is_train_mode = opt.param_groups[0]["train_mode"]
                if is_train_mode:
                    opt.eval()
            else:
                is_train_mode = None
            states.append(is_train_mode)

        super()._save_checkpoint(trainer, filepath)

        # restore previous state
        for (opt, wasintrainmode) in zip(opts, states):
            if isinstance(opt, AdamWScheduleFree):
                if wasintrainmode:
                    opt.train()