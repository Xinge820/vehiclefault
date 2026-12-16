"""Draw signed paired model differences from the aggregate CSV, no vehicle inputs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent


def plot(folder):
    df = pd.read_csv(folder / 'paired.csv')
    df = df[(df.control == 'TimesNet') & df.arm.isin(['B3', 'Combined'])]
    rows = [('plan', 'B3'), ('plan', 'Combined'), ('shift_mean', 'B3'), ('shift_mean', 'Combined')]
    names = ['B3', 'Combined'] * 2
    colors = ['#20547C', '#008175'] * 2
    y = [3.5, 2.65, 1.05, .2]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.25))
    fig.subplots_adjust(left=.215, right=.975, top=.70, bottom=.19, wspace=.26)
    fig.text(.03, .9, 'Scania   /   SGS-MoE compared with TimesNet', size=16, weight='bold', color='#173149')
    fig.text(.03, .825, 'Positive differences favor SGS-MoE. Each bar shows a paired 95% interval across development vehicles.', size=10, color='#4B6071')
    for ax, (name, title, sign) in zip(axes, [('C_mean120', 'C-index', 1), ('C120', 'C120', 1),
                                            ('IBS', 'IBS reduction', -1), ('event_RMSE', 'RMSE reduction', -1)]):
        ax.set_title(title, size=11, weight='bold', color='#173149')
        ax.set_ylim(-.3, 4.25)
        ax.set_yticks([])
        ax.axvline(0, color='#758697', lw=1., ls='--')
        ax.axhline(1.85, color='#DCE5EB', lw=.9)
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#BDCBD6')
        ax.tick_params(axis='x', colors='#4B6071', labelsize=9, length=0, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1,2,2.5,5,10]))
        for j, (key, arm) in enumerate(rows):
            g = df[(df.schedule==key) & (df.arm==arm) & (df.metric==name)]
            assert len(g) == 1
            r = g.iloc[0]
            lo, hi = sorted([sign*r.low, sign*r.high])
            ax.plot([lo, hi], [y[j], y[j]], lw=2.7, c=colors[j], solid_capstyle='round')
            ax.scatter([sign*r.delta], [y[j]], s=59, color=colors[j], edgecolor='white', linewidth=.9, zorder=4)
            if ax == axes[0]:
                ax.text(-.055, y[j], names[j], transform=ax.get_yaxis_transform(), ha='right',
                        va='center', color=colors[j], size=10)
        ax.margins(x=.12)
    for pos, text in [(4.13, 'SELECTION SCHEDULE'), (1.69, 'THREE SHIFTED SCHEDULES')]:
        axes[0].text(-.055, pos, text, transform=axes[0].get_yaxis_transform(), ha='right',
                     va='center', weight='bold', size=8, color='#4B6071')
    fig.text(.03,.042,'Means of three seeds. Shifted schedules have equal weight. RMSE includes only repairs observed within 120 units.', size=9, color='#4B6071')
    fig.savefig(folder/'comparison.png', dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('reports', type=Path, nargs='?', default=HERE/'reports')
    plot(p.parse_args().reports)
