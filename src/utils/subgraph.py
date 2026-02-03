
import torch
from typing import List, Tuple
from src.reinforcement.environment import ParallelEnvironment
from src.utils.graph import TGraph
from torch_geometric.utils import subgraph


def get_opt_subset(var: torch.Tensor, subset: torch.Tensor):
    """Get optional values from graph given a subset of nods

    @param var: Variables with shape [n-nodes x N].
    @param subset: Subset of node features (n-subset in n-nodes).
    
    @return: Subset of variable vector or none.
    """
    if var is None:
        return var
    
    return var[subset]


def subgraph_from_tracks(env: ParallelEnvironment, tracks: List[torch.Tensor], 
                         duplicates: torch.Tensor = None) -> Tuple[TGraph, torch.Tensor]:
    """Create a subgraph from the original environment by removing nodes
    involved in the provided tracks.

    @param env: Original parallel environment.
    @param tracks: Filtered track indices containing a subset of the 
                   original nodes of the graph.
    @param duplicates: Duplicate nodes before filtering -> might involve 
                       errors, defaults to None
    
    @return: Tuple containing a subset of the graph and a mapping from 
             subgraph to graph nodes.
    """
    tracks = torch.cat(tracks)
    graph_nodes = set(torch.arange(env.graph.num_nodes).tolist())
    subset = torch.tensor(list(graph_nodes - set(tracks.tolist())), device=env.graph.x.device)
    
    if duplicates is not None:
        subset = torch.cat((subset, duplicates))
        subset = torch.unique(subset)
    
    edge_index, edge_attr = subgraph(subset, env.graph.edge_index, env.graph.edge_attr, relabel_nodes=True)
    
    #FIXME: Only works if round clearly separates the layers
    #_, num_nodes_layerwise = torch.unique(torch.round(env.graph.pos[subset, -1]), return_counts=True)
    #num_nodes_layerwise = torch.fliplr(num_nodes_layerwise.unsqueeze(0)).squeeze(0)
    
    G = TGraph(x=env.graph.x[subset], edge_index=edge_index, 
               pos=env.graph.pos[subset], y=get_opt_subset(env.graph.y, subset), is_tracker=env.graph.is_tracker[subset], 
               next_is_tracker=env.graph.next_is_tracker[subset],
               edep=env.graph.edep[subset], z=env.graph.z[subset],
               skip_tracker=not env.graph._contains_tracker, to_wepl=env.graph._to_wepl, 
               is_primary=get_opt_subset(env.graph.is_primary, subset))
    
    G.edge_attr = edge_attr
    return G, subset