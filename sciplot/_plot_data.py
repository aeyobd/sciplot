import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .colorbar import Colorbar


class PlotData:
    """Collects the x, y, hue, size, and style columns of data into a
    DataFrame with standard column names, dropping rows with missing values."""
    def __init__(self, data, x=None, y=None, hue=None, size=None, style=None):
        self._vars = {}
        self._data = pd.DataFrame()

        for var, name in [(x, "x"),
                (y, "y"),
                (hue, "hue"),
                (size, "size"),
                (style, "style")]:

            if var is None:
                continue
            self._data[name] = data[var]
            self._vars[name] = var

        self._data.dropna(inplace=True)
        self.group_cols = [c for c in ["hue", "style", "size"] if c in self._vars]
        self.hue_bins = None


    @property
    def data(self):
        return self._data

    @property
    def vars(self):
        return self._vars

    def __getitem__(self, key):
        return self.data[key]

    def bin_hues(self, bins=None, binrange=None, binwidth=None):
        """Replaces each hue with the lower edge of its hue bin
        (NaN, and dropped, if outside the bins).
        Does nothing unless hue and one of bins, binrange, binwidth is given."""
        if "hue" not in self.vars or (bins is None and binrange is None
                                      and binwidth is None):
            return

        hue_bins, _ = make_bins(self.data.hue, bins, binrange, binwidth)
        self.hue_bins = hue_bins

        hue = self.data.hue.to_numpy(dtype=float)
        idx = np.digitize(hue, hue_bins) - 1
        idx[hue == hue_bins[-1]] = len(hue_bins) - 2
        inside = (idx >= 0) & (idx < len(hue_bins) - 1)

        self._data["hue"] = np.where(inside, hue_bins[np.clip(idx, 0, len(hue_bins) - 2)], np.nan)
        self._data.dropna(inplace=True)

    def groups(self):
        """Returns a list of (key, DataFrame) for each hue/style/size group."""
        if len(self.group_cols) == 0:
            return [(None, self.data)]

        return [(key, g) for key, g in self.data.groupby(self.group_cols)
                if len(g) > 0]



def plot_err(data, has_errors=False,
             color=None, aes="scatter", err_kwargs=None, **kwargs):
    """Plots data.y against data.x, with errors from data.y_l and data.y_h
    as bars (aes="scatter") or a shaded band (aes="line")."""
    if err_kwargs is None:
        err_kwargs = {}

    if aes == "scatter":
        plt.scatter(data["x"], data["y"], color=color, **kwargs)

        if has_errors:
            marker = "_"
            plt.scatter(data["x"], data["y_l"], marker=marker,
                    color=color, **err_kwargs)
            plt.scatter(data["x"], data["y_h"], marker=marker,
                    color=color, **err_kwargs)

    else:
        plt.plot(data["x"], data["y"], color=color, **kwargs)

        if has_errors:
            err_kwargs.setdefault("alpha", 0.3)
            plt.fill_between(data["x"], data["y_l"], data["y_h"],
                    color=color, lw=0, **err_kwargs)


def plot_groups(dat, cb=None, color=None, aes="scatter", err_kwargs=None,
                **kwargs):
    """Plots each group of a binned PlotData, coloured by cb if given,
    otherwise by color or the next colour in the axes cycle."""
    for key, group in dat.groups():
        if cb is not None:
            c = cb(group["hue"].mean())
        elif color is not None:
            c = color
        else:
            c = plt.gca()._get_lines.get_next_color()

        kw = dict(kwargs)
        if key is not None and cb is None:
            kw.setdefault("label", ", ".join(str(k) for k in key))

        plot_err(group, has_errors=dat.has_errors, color=c, aes=aes,
                 err_kwargs=err_kwargs, **kw)


def create_cb(dat, hue_label, legend):
    """Returns a Colorbar for a continuous (>2 values) hue, otherwise None."""
    if "hue" not in dat.vars or dat.data.hue.nunique() <= 2:
        return None

    if dat.hue_bins is not None:
        return Colorbar((dat.hue_bins[0], dat.hue_bins[-1]), norm=dat.hue_bins,
                        label=hue_label, create=legend)

    return Colorbar((min(dat.data.hue), max(dat.data.hue)), label=hue_label,
                    create=legend)


def make_bins(x_dat, bins=None, binrange=None, binwidth=None):
    """Returns bin edges and centres. Defaults to Bayesian blocks."""
    if binrange is None:
        binrange = (min(x_dat), max(x_dat))

    if bins is None:
        if binwidth is None:
            import astropy.stats
            _, bins = astropy.stats.histogram(x_dat, range=binrange, bins="blocks")
        else:
            bins = np.arange(binrange[0], binrange[1] + binwidth, binwidth)

    elif isinstance(bins, int):
        bins = np.linspace(binrange[0], binrange[1], bins + 1)

    bins = np.asarray(bins)
    bin_centers = (bins[1:] + bins[:-1])/2

    return bins, bin_centers
