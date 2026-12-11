"""Matplotlib style and DDM plotting helpers for the paper figures."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator, NullLocator


PAPER_PLOT_RC = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.25,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
    "pdf.fonttype": 42,
    "savefig.dpi": 220,
}

# ACM sigconf \columnwidth (241 pt): figures print 1:1 under \includegraphics[width=\columnwidth].
COLUMN_WIDTH = 3.33
PAPER_COLUMN_RC = {
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "figure.titlesize": 7,
    "figure.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "axes.titlepad": 3,
    "axes.labelpad": 2,
    "lines.linewidth": 1.0,
    "lines.markersize": 3,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "grid.linewidth": 0.5,
    "legend.handlelength": 1.5,
    "legend.columnspacing": 1.0,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
}

SBOX_COLORS = {3: "tab:blue", 4: "tab:orange", 5: "tab:green", 6: "tab:red", 8: "tab:purple", 9: "tab:brown"}
SBOX_MARKERS = {3: "o", 4: "s", 5: "^", 6: "D", 8: "v", 9: "P"}
EMPIRICAL_MEAN_COLOR = "#d46b1f"
REFERENCE_COLOR = "0.25"
SAUL_STYLE = {"color": "#a31d20", "marker": "^"}


def thin_log_colorbar(colorbar, max_labels=3):
    """Label at most ``max_labels`` evenly spaced decades, ends included; drop minor ticks."""
    top = int(np.floor(np.log10(colorbar.norm.vmax)))
    span = top - int(np.ceil(np.log10(colorbar.norm.vmin)))
    step = next(step for step in range(1, span + 2)
                if step > span or (span % step == 0 and span // step + 1 <= max_labels))
    colorbar.set_ticks(10.0 ** np.arange(top, top - span - 1, -min(step, span or 1)))
    colorbar.ax.yaxis.set_minor_locator(NullLocator())


def even_ticks(axis, count=5):
    """At most ``count`` equally spaced values of ``axis``, starting at its first value."""
    return axis[::-(-len(axis) // count)]


def draw_probability_matrix(ax, matrix, input_axis, output_axis, *, norm, title='', ylabel='Input HD'):
    """Heatmap of a DDM: rows are inputs (top to bottom), columns output HDs; zeros stay white."""
    dx = output_axis[1] - output_axis[0] if len(output_axis) > 1 else 1
    dy = input_axis[1] - input_axis[0] if len(input_axis) > 1 else 1
    extent = (output_axis[0] - dx/2, output_axis[-1] + dx/2, input_axis[-1] + dy/2, input_axis[0] - dy/2)
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('white')
    image = ax.imshow(np.ma.masked_equal(np.asarray(matrix), 0), origin='upper', aspect='auto',
                      interpolation='nearest', extent=extent, cmap=cmap, norm=norm)
    ax.set(title=title, xlabel='Output HD', ylabel=ylabel)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    return image


def annotate_probabilities(ax, matrix, *, norm, input_axis, output_axis, fontsize):
    """Write each nonzero probability into its cell (``.23``; ``1`` for a certain outcome)."""
    for row, column in zip(*np.nonzero(matrix)):
        probability = matrix[row, column]
        label = '1' if probability >= 0.995 else f'{probability:.2f}'.lstrip('0')
        ax.text(output_axis[column], input_axis[row], label, ha='center', va='center', fontsize=fontsize,
                color='white' if norm(probability) > 0.65 else '#17202a')


def draw_probability_difference(ax, difference, input_axis, output_axis, *, norm, fontsize, blank):
    """Signed differences (in units of 10^-3) with integer cell labels; ``blank`` cells stay unlabeled."""
    dx = output_axis[1] - output_axis[0] if len(output_axis) > 1 else 1
    dy = input_axis[1] - input_axis[0] if len(input_axis) > 1 else 1
    extent = (output_axis[0] - dx/2, output_axis[-1] + dx/2, input_axis[-1] + dy/2, input_axis[0] - dy/2)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#dce1e7')
    image = ax.imshow(np.ma.masked_invalid(difference), origin='upper', aspect='auto',
                      interpolation='nearest', extent=extent, cmap=cmap, norm=norm)
    limit = max(abs(norm.vmin), abs(norm.vmax))
    for row, column in np.ndindex(difference.shape):
        if blank[row, column]:
            continue
        gap = difference[row, column]
        label = f'{gap:+.0f}'.replace('-', '−')
        label = '0' if label[1:] == '0' else label
        ax.text(output_axis[column], input_axis[row], label, ha='center', va='center',
                fontsize=fontsize, color='white' if abs(gap) > 0.6 * limit else '#17202a')
    ax.set(xlabel='Output HD', ylabel='Input HD')
    return image


def plot_local_comparison(theoretical, empirical, axis, *, probability_norm, difference_norm, title):
    """One-column figure: theoretical local DDM, empirical local DDM and their difference.

    The difference panel shows theoretical minus empirical in units of 10^-3.
    """
    theory, measured = np.asarray(theoretical), np.asarray(empirical)
    difference = (theory - measured) * 1e3
    difference_norm = Normalize(vmin=difference_norm.vmin * 1e3, vmax=difference_norm.vmax * 1e3)
    fontsize = 4.5
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN_WIDTH, 1.3), sharex=True, sharey=True, constrained_layout=True)
    for ax, matrix, label in zip(axes[:2], (theory, measured), ('Theoretical', 'Empirical')):
        image = draw_probability_matrix(ax, matrix, axis, axis, norm=probability_norm, title=label)
        annotate_probabilities(ax, matrix, norm=probability_norm, input_axis=axis, output_axis=axis,
                               fontsize=fontsize)
    difference_image = draw_probability_difference(
        axes[2], difference, axis, axis, norm=difference_norm, fontsize=fontsize,
        blank=(theory == 0) & (measured == 0),
    )
    axes[2].set_title('Difference')
    step = axis[1] - axis[0] if len(axis) > 1 else 1
    for ax in axes:
        ax.set(xlabel='', ylabel='Input HD' if ax is axes[0] else '')
        ax.set_box_aspect(1)
        ax.tick_params(labelleft=ax is axes[0])
        ax.set(xticks=axis, yticks=axis)
        ax.set_xticks(np.r_[axis - step/2, axis[-1] + step/2], minor=True)
        ax.set_yticks(np.r_[axis - step/2, axis[-1] + step/2], minor=True)
        ax.grid(which='minor', color='#d5dce4', linewidth=0.35)
        ax.tick_params(which='minor', bottom=False, left=False)
    probability_bar = fig.colorbar(image, ax=list(axes[:2]))
    difference_bar = fig.colorbar(difference_image, ax=axes[2])
    if isinstance(probability_norm, LogNorm):
        thin_log_colorbar(probability_bar)
    difference_bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True))
    difference_bar.ax.yaxis.set_minor_locator(NullLocator())
    difference_bar.ax.set_title('$\\times10^{-3}$', fontsize='small', loc='left')
    fig.supxlabel('Output HD')
    fig.suptitle(title)
    return fig
