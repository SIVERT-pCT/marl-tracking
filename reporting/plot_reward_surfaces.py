import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import colors as colors
from src.utils.experiments import RLExperiment
from mpl_toolkits.axes_grid1 import make_axes_locatable
from src.reward_surface.slice import generate_landscape
import matplotlib.colors as colors
from matplotlib import ticker as ticker

if not os.path.exists("figures"):
    os.makedirs("figures")


def plot_loss_contour(XX, YY, losses, ax, log_transform: bool = False):
    ZZ = losses
    vmin = None if log_transform else 0
    vmax = None if log_transform else 100
    norm = None if not log_transform else colors.SymLogNorm(linthresh=0.4, linscale=0.1, vmin=-2, vmax=0, base=10)

    ax.set_rasterization_zorder(100)

    cf = ax.contourf(XX, YY, ZZ, 75, cmap="GnBu", vmin=vmin, vmax=vmax, extend="both", norm=norm)
    cl = ax.contour(XX, YY, ZZ, 10, colors='black', vmin=vmin, vmax=vmax, linewidths=0.1)
    ax.scatter(0, 0, color="red", s=35, marker="*", zorder=2)
    return cf

def add_colorbar(ax, c, title: str):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.15)
    cbar = plt.colorbar(c, cax=cax, extend="both")
    cbar.set_label(title, rotation=270, labelpad=10)


for run in range(5):

    names = ["experiments/multi_agent/matd3/matd3_bb_g_0_75.json", 
            "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json"]

    fig, ax = plt.subplots(3, 2, sharex=True, sharey=False, figsize=(5.3, 5.5))

    for a in ax.flatten():
        a.set_yticks(np.arange(-1, 1.1, 0.5))
        a.set_xticks(np.arange(-1, 1.1, 0.5))

    for i, name in enumerate(names):
        exp = RLExperiment.from_file(name)
        XX, YY, losses, purities, efficiencies, expl_var = generate_landscape(exp, run, num_steps=25, x_range=(-1, 1), y_range=(-1, 1), include_ray_dashboard=True, force_recompute=False)

        x = np.linspace(-1, 1, 25)
        y = np.linspace(-1, 1, 25)
        XX, YY = np.meshgrid(x, y)

        cs_r = plot_loss_contour(XX, YY, losses, ax[0,i], True)
        cs_p = plot_loss_contour(XX, YY, purities * 100, ax[1,i])
        cs_e = plot_loss_contour(XX, YY, efficiencies * 100, ax[2,i])

        ax[-1,i].set_xlabel(r"$1^{st}$"+f" PC ({expl_var[0]*100:.2f}%)", fontsize=9)

        for a in ax[:,i]:
            a.set_ylabel(r"$2^{nd}$"+f" PC ({expl_var[1]*100:.2f}%)", fontsize=9)    

    for a, cs, t in zip(ax[:,-1], [cs_r, cs_p, cs_e], [r"Reward (sym-log)", r"Purity [%]", r"Efficiency [%]"]):
        add_colorbar(a, cs, t)

        
    ax[0,0].set_title(r"MATD3+LSA (BB)", fontweight="bold", fontsize=10)
    ax[0,1].set_title(r"MATD3+LSA (BB$^\leftrightarrow_{\nu=0.1}$)", fontweight="bold", fontsize=10)

    plt.tight_layout()
    plt.savefig(f"figures/reward_surfaces_marl_margins_{run}.pdf", dpi=300)



for run in range(5):

    names = ["experiments/multi_agent/mappo/mappo.json", 
            "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json"]

    fig, ax = plt.subplots(3, 2, sharex=True, sharey=False, figsize=(5.5, 5.5))

    for a in ax.flatten():
        a.set_yticks(np.arange(-3, 3.1, 1.5))
        a.set_xticks(np.arange(-3, 3.1, 1.5))
        a.set_facecolor("black")  


    for i, name in enumerate(names):
        exp = RLExperiment.from_file(name)
        XX, YY, losses, purities, efficiencies, expl_var = generate_landscape(exp, run, num_steps=11, x_range=(-3, 3), y_range=(-3, 3), 
                                                                            force_recompute=False, use_safety_layer=False)
        

        x = np.linspace(-3, 3, 25)
        y = np.linspace(-3, 3, 25)
        XX, YY = np.meshgrid(x, y)

        cs_r = plot_loss_contour(XX, YY, losses, ax[0,i], True)
        cs_p = plot_loss_contour(XX, YY, purities * 100, ax[1,i])
        cs_e = plot_loss_contour(XX, YY, efficiencies * 100, ax[2,i])

        ax[-1,i].set_xlabel(r"$1^{st}$"+f" PC ({expl_var[0]*100:.2f}%)", fontsize=9)

        for a in ax[:,i]:
            a.set_ylabel(r"$2^{nd}$"+f" PC ({expl_var[1]*100:.2f}%)", fontsize=9)    

    def add_colorbar(ax, cs, title: str):
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.15)
        cbar = plt.colorbar(cs, cax=cax, extend="both")
        cbar.set_label(title, rotation=270, labelpad=10)

    for a, cs, t in zip(ax[:,-1], [cs_r, cs_p, cs_e], [r"Reward (sym-log)", r"Purity [%]", r"Efficiency [%]"]):
        add_colorbar(a, cs, t)

        
    ax[0,0].set_title(r"MAPPO", fontweight="bold", fontsize=10)
    ax[0,1].set_title(r"MATD3+LSA (BB$^\leftrightarrow_{\nu=0.1}$)", fontweight="bold", fontsize=10)

    plt.tight_layout()
    plt.savefig(f"figures/reward_surfaces_marl_lsa_{run}.pdf", dpi=300)