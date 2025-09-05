

from argparse import Namespace
from learning.tsp.dataloading.dataset import load_dataset as load_tsp_dataset
from learning.cvrp.dataloading.dataset import load_dataset as load_cvrp_dataset
from learning.op.dataloading.dataset import load_dataset as load_op_dataset

LOADING_FUNCTIONS = {
    "tsp": load_tsp_dataset,
    "cvrp": load_cvrp_dataset,
    "op": load_op_dataset
}

class DataIterator:
    def __init__(self, args: Namespace):
        load_dataset = LOADING_FUNCTIONS[args.problem]
        if args.train_dataset is not None:
            recurrent_training = args.lls_training_strategy == "lls-only"
            self.train_trajectories = load_dataset(filename=args.train_dataset, batch_size=args.train_batch_size, shuffle=True, what="train", recurrent_training=recurrent_training)
        
        if args.val_dataset is not None:
            if isinstance(args.val_dataset, list):
                self.val_trajectories = []
                for i, val_dataset in enumerate(args.val_dataset):
                    self.val_trajectories.append(load_dataset(filename=val_dataset, batch_size=args.val_batch_size, shuffle=False, what="val"))
            elif isinstance(args.val_dataset, str):
                self.val_trajectories = load_dataset(filename=args.val_dataset, batch_size=args.val_batch_size, shuffle=False, what="val")
        
        if args.test_dataset is not None:
            if isinstance(args.test_dataset, list):
                self.test_trajectories = []
                for i, test_dataset in enumerate(args.test_dataset):
                    self.test_trajectories.append(load_dataset(filename=test_dataset, batch_size=args.test_batch_size, shuffle=False, what="test"))
            elif isinstance(args.test_dataset, str):
                self.test_trajectories = load_dataset(filename=args.test_dataset, batch_size=args.test_batch_size, shuffle=False, what="test")
