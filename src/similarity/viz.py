
import numpy  as np
from matplotlib import colors
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

def plot_similarities(x, ax):
    im = ax.imshow(x, cmap="GnBu")
    ax.tick_params('x', length=15, width=1)
    ax.set_xticks([-0.5,4.5, 9.5])

    ax.set_xticks([2.2, 7.2], minor=True)
    ax.set_xticklabels(['PPO+LSA', 'MATD3+LSA'], minor=True)
    ax.set_xticklabels('')
    ax.tick_params(axis='x', which='minor', pad=2)

    ax.tick_params('y', length=15, width=1)
    ax.set_yticks([-0.5, 4.5, 9.5])
    ax.set_yticklabels('')

    ax.set_yticks([2.2, 7.0], minor=True)
    ax.set_yticklabels(['PPO+LSA', 'MATD3+LSA'], minor=True)
    ax.tick_params(axis='y', which='minor', pad=2, labelrotation=90)

    for label in ax.get_yticklabels(minor=True):
        label.set_verticalalignment('center')



    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(im, cax=cax, extend="both")
    cbar.set_label("Prediction instability [%]", rotation=270, labelpad=15)


def plot_boxes(x, ax):
    short_names = [r"PPO+LSA", r"Mixture", r"MATD3+LSA"]

    groups = {}
    ind = 0
    for i in range(2):
        for j in range(i+1):
            block = x[i*5:i*5+5, j*5:j*5+5].flatten()
            elements = block[~np.isinf(block)]
            groups[f"{short_names[ind]}"] = elements
            ind = ind + 1

    bplot = ax.boxplot(groups.values(), patch_artist=True)
    x = np.stack(list(map(np.median, groups.values())))
    norm = colors.Normalize(vmin=x.min(), vmax=x.max())

    for patch, avg in zip(bplot["boxes"], groups.values()):
        patch.set_facecolor(plt.cm.GnBu(norm(np.median(avg))))
        print(plt.cm.GnBu(norm(np.median(avg))))

    for patch in bplot["medians"]:
        patch.set_color("black")

    ax.set_xticklabels(groups.keys())

    return groups
    