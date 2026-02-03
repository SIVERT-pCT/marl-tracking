from typing import List, Union, Generator

import torch
from torch import nn
from glob import glob
from sklearn.decomposition import PCA
from src.utils.experiments import ExperimentBase
from src.utils.experiments import set_random_seeds


def load_parameter_matrix_from_checkpoints(exp: ExperimentBase, run: int, device: str) -> torch.Tensor:
    parameter_matrix = []

    for model in exp.model.iterate_checkpoints(run=run, device=device):
        parameter_matrix += [torch.cat([p.detach().cpu().flatten() for p in model.parameters()])]
        del model

    return torch.stack(parameter_matrix)


def parameters_to_vector(parameters):
    return torch.cat([p.flatten() for p in parameters])


def vector_to_parameter_shape(parameters: Union[List[torch.nn.Parameter], Generator], 
                              parameter_like_vector: torch.Tensor) -> List[torch.Tensor]:

    if isinstance(parameters, Generator):
        parameters = list(parameters)
        
    shapes = [p.shape for p in parameters]
    sizes = [p.numel() for p in parameters]
    parameter_shape_list = list(parameter_like_vector.split(sizes))

    for i in range(len(parameter_shape_list)):
        parameter_shape_list[i] = parameter_shape_list[i].reshape(shapes[i])

    return parameter_shape_list


def get_principal_components_for_parameter_matrix(parameter_matrix: torch.Tensor):
    pca = PCA(2).fit(parameter_matrix)
    v0 = torch.from_numpy(pca.components_[0])
    v1 = torch.from_numpy(pca.components_[1])

    evr = pca.explained_variance_ratio_

    return (v0, v1), (evr[0], evr[1])