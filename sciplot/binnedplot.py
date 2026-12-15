import numpy as np
import pandas as pd

from scipy.stats import binned_statistic

from ._plot_data import PlotData, plot_groups, create_cb, make_bins


class BinnedData(PlotData):
    def __init__(self, data, x=None, y=None, hue=None, style=None, size=None,
            bins=None, binwidth=None, binrange=None,
            hue_bins=None, hue_binwidth=None, hue_binrange=None,
            stat="mean", errorbar="std",
            cmin=2
            ):

        super().__init__(data, x=x, y=y, hue=hue, style=style, size=size)
        self.has_errors = errorbar is not None
        self.bin_hues(hue_bins, hue_binrange, hue_binwidth)


        self.bins, self.bin_centers = make_bins(
                self.data["x"],
                bins=bins, binrange=binrange, binwidth=binwidth)

        binned = [self.make_binned(group, stat, errorbar, cmin=cmin)
                  for _, group in self.groups()]

        self._old_data = self.data
        self._data = pd.concat(binned, ignore_index=True)


    def make_binned(self, df, stat, errorbar, cmin=2):
        data = pd.DataFrame()
        data["x"] = self.bin_centers
        if errorbar is not None:
            y_l, y_bin, y_h = _binned_stat_range(df.x, df.y, self.bins,
                                               stat=stat, errorbar=errorbar)
            data["y_l"] = y_l
            data["y_h"] = y_h
        else:
            y_bin = _binned_stat(df.x, df.y, self.bins, stat=stat)

        data["y"] = y_bin
        for col in self.group_cols:
            data[col] = df[col].iloc[0]
        counts = _binned_stat(df.x, df.y, self.bins, stat="count")
        data["counts"] = counts
        filt = counts >= cmin

        return data[filt]




def binnedplot(data,
               # data and processing
               x=None, y=None,
               hue=None, style=None, size=None,
               bins=None, binwidth=None, binrange=None,
               hue_bins=None, hue_binwidth=None, hue_binrange=None,
               stat="mean", errorbar="std",
               # aesthetics
               hue_label=None,
               aes="scatter",
               cmin=2,
               legend=True,
               color=None,
               err_kwargs=None,
               **kwargs
               ):
    """
    Creates a binned scatter plot. For each bin in x,
    the chosen stat of y is plotted.

    Params
    ------
    data :  :class:`pandas.DataFrame`, or mapping
        The Input data for the plot.
    x, y :  keys in ``data``
    hue, style, size : keys in ``data``
        Each unique combination is binned separately. A hue with more than
        two values is coloured by a colorbar.
    bins : ``int`` or list-like
        number of bins or bin edges. Defaults to Bayesian blocks,
        or binwidth if given.
    binwidth : ``float``
    binrange : (``float``, ``float``)
    hue_bins, hue_binwidth, hue_binrange :
        bin a continuous hue (same meanings as for x)
    stat : "mean", "median", or "count"
    errorbar : "std", "sterr" (for mean), "pi" (16-84 percentile for median),
        or None
    aes : "scatter" for points with error ticks, "line" for a line with a band
    cmin : minimum count for a bin to be plotted
    legend : whether to draw the colorbar (if hue is continuous)
    color : colour for all groups (if no colorbar)
    err_kwargs : passed to the error marker / band

    kwargs are passed to plt.scatter or plt.plot.
    Returns the :class:`BinnedData`.
    """
    if hue_label is None:
        hue_label = hue

    dat = BinnedData(data, x=x, y=y, hue=hue, style=style, size=size,
                bins=bins, binwidth=binwidth, binrange=binrange,
                hue_bins=hue_bins, hue_binwidth=hue_binwidth,
                hue_binrange=hue_binrange,
                stat=stat, errorbar=errorbar,
                cmin=cmin
                )

    cb = create_cb(dat, hue_label, legend)
    plot_groups(dat, cb=cb, color=color, aes=aes, err_kwargs=err_kwargs,
                **kwargs)

    return dat



def _binned_stat(x, y, bins, stat="count", percentile=None):
    """
    Calculates statistics for the vectors x, y over the given bins.
    """
    if percentile is not None:
        return binned_statistic(x, y,
                    statistic=lambda a: np.percentile(a, percentile), bins=bins)[0]

    if stat in ("count", "mean", "median", "std"):
        return binned_statistic(x, y, bins=bins, statistic=stat)[0]

    raise NotImplementedError(stat)


def _binned_stat_range(x, y, bins, stat="count", errorbar="std"):
    """
    Calculates statistics for the vectors x, y over the given bins.
    Returns xl, xc, xh, where xl and xh are the lower and upper
    values based on the errorbar setting.
    """
    if stat == "count":
        x_c = _binned_stat(x, y, bins=bins, stat="count")
        if errorbar == "std":
            e = np.sqrt(x_c)
            return x_c - e, x_c, x_c + e

    elif stat == "mean":
        x_c = _binned_stat(x, y, bins=bins, stat="mean")
        if errorbar == "std":
            e = _binned_stat(x, y, bins=bins, stat="std")
            return x_c - e, x_c, x_c + e
        elif errorbar == "sterr":
            e = _binned_stat(x, y, bins=bins, stat="std")
            c = _binned_stat(x, y, bins=bins, stat="count")
            e /= np.sqrt(c)
            return x_c - e, x_c, x_c + e

    elif stat == "median":
        x_c = _binned_stat(x, y, bins=bins, stat="median")
        if errorbar == "pi":
            x_l = _binned_stat(x, y, bins=bins, percentile=16)
            x_h = _binned_stat(x, y, bins=bins, percentile=84)
            return x_l, x_c, x_h

    raise NotImplementedError(f"stat={stat}, errorbar={errorbar}")
