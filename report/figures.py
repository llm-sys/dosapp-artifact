"""Paper panels with axes determined by the measurements available locally."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .metrics import METHOD, MILLION, NAMES

COLORS = {"native": "#364253", "lisa": "#4e7fb0", "hisa": "#e18b33",
          "resmisa": "#bd5671", "cache2": "#9281be", "cache4": "#97755b", "dosapp": "#078573"}
MARKERS = {"native": "s", "lisa": "D", "hisa": "^", "dosapp": "o",
           "resmisa": "^", "cache2": "v", "cache4": "x"}
RECALL = dict(COLORS, native="#69788a", lisa="#395fc1", hisa="#c33e71",
              resmisa="#cb6400", cache2="#8654b0", cache4="#646f80", dosapp="#007d6c")
COLORS["dosapp"] = "#3543b0"
plt.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                     "axes.edgecolor": "#94a0af", "axes.labelcolor": "#344253",
                     "text.color": "#172633", "xtick.color": "#344253", "ytick.color": "#344253",
                     "axes.axisbelow": True, "grid.color": "#e3e9ec", "grid.linewidth": 0.7,
                     "pdf.fonttype": 42})


def label(n):
    return "1M" if n == MILLION else f"{n // 1024}K"


def series(ax, name, xs, ys, *, palette=COLORS):
    style = {"native": "--", "lisa": "--", "cache2": "--", "cache4": "-."}.get(name, "-")
    ax.plot(xs, ys, color=palette[name], marker="s" if name == "hisa" and palette is RECALL else MARKERS[name],
            markersize=4, ls=":" if name == "hisa" and palette is RECALL else style,
            mfc="white" if name != "dosapp" else palette[name],
            linewidth=2.1 if name == "dosapp" else 1.4, zorder=5 if name == "dosapp" else 2)


def export(fig, folder, name, handles):
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.6, w_pad=1.5)
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def panels(data):
    models = [m for m in NAMES if any(k[0] == m for k in data)]
    fig, axes = plt.subplots(2, len(models), figsize=(4 * len(models) + 1, 5.2), squeeze=False)
    for j, model in enumerate(models):
        axes[0, j].set_title(NAMES[model], weight="bold")
        for ax in axes[:, j]:
            ax.grid(axis="y")
    return fig, axes, models


def legend(names, palette=COLORS):
    return [Line2D([], [], marker="s" if m == "hisa" and palette is RECALL else MARKERS[m], color=palette[m], label=METHOD[m], markersize=4)
            for m in COLORS if m in names]


def figure4(data, folder):
    if not data:
        return
    fig, axes, models = panels(data)
    names = set()
    for j, model in enumerate(models):
        for i, methods in enumerate((("native", "dosapp"), ("lisa", "hisa", "dosapp"))):
            ax = axes[i, j]
            for method in methods:
                points = sorted((n if i == 0 else c, time) for (m, c, n, arm), time in data.items()
                                if m == model and arm == method and (c == 16384 if i == 0 else n == MILLION))
                if points:
                    names.add(method)
                    series(ax, method, *zip(*points))
            if not ax.lines:
                ax.set_visible(False)
                continue
            ticks = [32768, 262144, 524288, 786432, MILLION] if i == 0 else [4096, 8192, 16384, 32768]
            ax.set_xticks(ticks, list(map(label, ticks)))
            ax.set_xlabel("Context length · 16K chunks" if i == 0 else "Chunk size · 1M context")
            if i == 1:
                ax.set_xscale("log", base=2)
                ax.set_xticks(ticks, list(map(label, ticks)))
                ax.axvspan(15000, 17900, color="#ebedfb", zorder=0)
            if i == 0:
                ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel("TTFT (s)")
        key = (model, 16384, MILLION)
        if (*key, "native") in data and (*key, "dosapp") in data:
            gain = data[*key, "native"] / data[*key, "dosapp"]
            axes[0, j].text(.07, .86, f"{gain:.2f}× at 1M", transform=axes[0, j].transAxes,
                            color=COLORS["dosapp"], weight="bold")
    export(fig, folder, "figure4", legend(names))


def figure5(data, folder):
    if not data:
        return
    heads = sorted({k[0] for k in data})
    fig, axes = plt.subplots(len(heads), 1, figsize=(12, 2.7 * len(heads) + .5), squeeze=False)
    fills = {"native": "#ffe5a3", "lisa": "#b5ceeb", "dosapp": "#bfdeb3"}
    for h, (ax,) in zip(heads, axes):
        groups = defaultdict(set)
        for count, chunk, n, _ in data:
            if count == h:
                groups[chunk].add(n)
        xs, labels, start = [], [], 0
        for chunk in sorted(groups):
            lengths = sorted(groups[chunk])
            if start:
                ax.axvline(start - .75, linestyle=":", color="#91a4b6", lw=.8)
            center = start + (len(lengths) - 1) / 2
            ax.text(center, 1.03, f"Chunk {label(chunk)}", ha="center", transform=ax.get_xaxis_transform())
            for i, n in enumerate(lengths):
                xs.append(start + i)
                labels.append(label(n))
                for off, method in enumerate(fills):
                    y = 1 if method == "native" else data.get((h, chunk, n, method))
                    if y is not None:
                        ax.bar(start + i + (off - 1) * .26, y, .25, color=fills[method],
                               hatch=("", "//", "--")[off], linewidth=.55, edgecolor="#354956")
            start += len(lengths) + .5
        ax.set_xticks(xs, labels, rotation=42)
        ax.set_ylabel(f"{h} heads\nSpeedup (×)")
        ax.grid(axis="y")
        ax.set_yticks([1, 5, 10, 15, 20] if ax.get_ylim()[1] > 15 else ax.get_yticks())
        ax.axhline(1, color="#637481", lw=.8, linestyle="--")
        ax.margins(x=.014)
    axes[-1, 0].set_xlabel("Context length")
    export(fig, folder, "figure5", [Patch(facecolor=v, edgecolor="#354956", hatch=("", "//", "--")[i],
            label=METHOD[k]) for i, (k, v) in enumerate(fills.items())])


def figure6(data, folder):
    if not data:
        return
    fig, axes, models = panels(data)
    for j, model in enumerate(models):
        lengths = sorted({n for m, n, _ in data if m == model})
        native = [data[model, n, "native"][1] for n in lengths]
        for i, ax in enumerate(axes[:, j]):
            for arm in COLORS:
                ys = [data.get((model, n, arm), (float("nan"),) * 2)[i] for n in lengths]
                if i:
                    ys = [v - ref for v, ref in zip(ys, native)]
                series(ax, arm, range(len(lengths)), ys, palette=RECALL)
            ax.set_xticks(range(len(lengths)), list(map(label, lengths)))
        prior = [max((v[0] for (m, x, arm), v in data.items()
                     if (m, x) == (model, n) and arm not in ("native", "dosapp")),
                     default=float("nan")) for n in lengths]
        ours = [data[model, n, "dosapp"][0] for n in lengths]
        axes[0, j].fill_between(range(len(lengths)), prior, ours, color="#d3eee7")
        axes[1, j].set_xlabel("Context length")
        for i, (low, high) in enumerate(((40, 103), (-16, 1))):
            ax = axes[i, j]
            y0, y1 = ax.get_ylim()
            ax.set_ylim(min(y0, low), max(y1, high))
            last = ours[-1] if i == 0 else data[model, lengths[-1], "dosapp"][1] - native[-1]
            label_end = f"{last:.2f}%" if i == 0 else f"{last:+.2f} pp"
            ax.text(.98, 1.03, label_end, ha="right", transform=ax.transAxes, color=RECALL["dosapp"])
    axes[0, 0].set_ylabel("Set recall (%)")
    axes[1, 0].set_ylabel("Mass recall − native (pp)")
    export(fig, folder, "figure6", legend({m for _, _, m in data}, RECALL))
