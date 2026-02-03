
from typing import Optional
import pandas as pd
from .experiments import RLExperiment

def compare_algorithms_to_table(def_exp: RLExperiment, output: str):
    """Calculates performance gap between default experiment and 
    heuristic search  and writes results into latex table.

    @param def_exp: Experiment definition of default experiment.
    @param output: Output file used for latex table.
    """
    df_res = pd.DataFrame()

    for wpt in [100, 150, 200]:
        get_file = lambda exp, wpt: f"{exp.model.model_dir}/results_water{wpt}.pkl"
        df_def = pd.read_pickle(get_file(def_exp, wpt)).loc[["pur_mu", "eff_mu"]]
        df_com = pd.read_csv(f"data/comparison/results_water{wpt}.csv", index_col="Unnamed: 0")
        df = (df_def - df_com)
        d = df.applymap(lambda x: fr"{x.mean() * 100:.1f}$\pm${x.std() * 100:.1f}")
        
        df_res[f"{wpt}_p"] = d.loc["pur_mu"]
        df_res[f"{wpt}_e"] = d.loc["eff_mu"]
    
    with open(output, "w") as f:
        df_res.to_latex(index=False, escape=False, buf=f)
        
        
    return df

def ablation_to_table(def_exp: RLExperiment, abl_exp: RLExperiment, output: str):
    """Calculates performance gap between default and ablation experiment 
    and writes results into latex table.

    @param def_exp: Experiment definition of default experiment.
    @param abl_exp: Experiment definition of ablation experiment.
    @param output: Output file used for latex table.
    """
    df_res = pd.DataFrame()

    for wpt in [100, 150, 200]:
        get_file = lambda exp, wpt: f"{exp.model.model_dir}/results_water{wpt}.pkl"
        df_def = pd.read_pickle(get_file(def_exp, wpt)).iloc[::2]
        df_abl = pd.read_pickle(get_file(abl_exp, wpt)).iloc[::2]
        df = (df_def - df_abl)
        d = df.applymap(lambda x: fr"{x.mean() * 100:.1f}$\pm${x.std() * 100:.1f}")
        
        df_res[f"{wpt}_p"] = d.loc["pur_mu"]
        df_res[f"{wpt}_e"] = d.loc["eff_mu"]
    
    with open(output, "w") as f:
        df_res.to_latex(index=False, escape=False, buf=f)
        
    return df
        
        
def experiment_to_table(exp: RLExperiment, output: str, file_prefix: Optional[str] = None):
    """Export experiment results to latex table.

    @param def_exp: Experiment definition.
    @param output: Output file used for latex table.
    """
    df_res = pd.DataFrame()

    for wpt in [100, 150, 200]:
        file_name_pkl = f"{file_prefix}_results_water{wpt}.pkl" if file_prefix != None else f"results_water{wpt}.pkl"
        get_file = lambda exp, wpt: f"{exp.model.model_dir}/{file_name_pkl}"
        df = pd.read_pickle(get_file(exp, wpt)).iloc[::2]
        df = df.applymap(lambda x: fr"{x.mean() * 100:.1f}$\pm${x.std() * 100:.1f}")
        
        df_res[f"{wpt}_p"] = df.loc["pur_mu"]
        df_res[f"{wpt}_e"] = df.loc["eff_mu"]
    
    with open(output, "w") as f:
        df_res.to_latex(index=False, escape=False, buf=f)