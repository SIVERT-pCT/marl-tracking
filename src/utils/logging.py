import os
import torch
from torch import nn
from copy import deepcopy
from datetime import datetime
from npy_append_array import NpyAppendArray


def get_summary_writer_path(algorithm: str, comment: str = None):
    current_time = datetime.now().strftime("%b%d_%H-%M-%S")
    path = os.path.join("runs", algorithm, current_time)
    return f"{path}_{comment}" if comment != None else path


def parameters_to_vector(parameters):
    return torch.cat([p.flatten() for p in parameters])


class CheckpointWriter:
    def __init__(self, checkpoint_dir: str, run: int, checkpoint_freq: int, half_precision: bool) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_freq = checkpoint_freq
        self.half_precision = half_precision
        self.run = run
        self._step = 0

    def __enter__(self):
        dtype_str = "fp16" if self.half_precision else "fp32"
        if not os.path.exists(self.checkpoint_dir):
            os.mkdir(self.checkpoint_dir)

        file_path = os.path.join(self.checkpoint_dir, f"checkpoints_{dtype_str}_{self.run}.npy")
        if os.path.isfile(file_path):
            os.remove(file_path)

        self.npy_append_array = NpyAppendArray(file_path)
        return self

    def __exit__(self, type, value, traceback):
        self.npy_append_array.close()

    def append_checkpoint(self, model: nn.Module, force: bool = False):

        if self._step % self.checkpoint_freq == 0 or force:
            if self.half_precision:
                model_fp16 = deepcopy(model)
                for m in model_fp16.modules(): m.half()

            
            parameters = model_fp16.parameters() if self.half_precision else model.parameters()
            self.npy_append_array.append(parameters_to_vector(parameters).unsqueeze(dim=0).detach().cpu().numpy())

        self._step += 1