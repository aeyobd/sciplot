import numpy as np
import pandas as pd

from ._plot_data import PlotData, plot_groups, create_cb



def medianplot(data,
               # data and processing
               x=None, y=None,
               hue=None, style=None, size=None,
               binsize=20,
               numbins=None,
               hue_bins=None, hue_binwidth=None, hue_binrange=None,
               stat="median", errorbar="pi",
               # aesthetics
               hue_label=None,
               aes="scatter",
               legend=True,
               color=None,
               err_kwargs=None,
               **kwargs
               ):
    """
    Creates a running-statistic plot. The data is sorted by x and split
    into bins of (roughly) equal number of points; for each bin the chosen
    stat of x and y is plotted.

    Params
    ------
    data :  :class:`pandas.DataFrame`, or mapping
        The Input data for the plot.
    x, y :  keys in ``data``
    hue, style, size : keys in ``data``
        Each unique combination is binned separately. A hue with more than
        two values is coloured by a colorbar.
    binsize : number of points per bin
    numbins : number of bins (overrides binsize)
    hue_bins, hue_binwidth, hue_binrange :
        bin a continuous hue: number of bins or edges, width, and range
    stat : "median" or "mean"
    errorbar : "pi" (16-84 percentile, for median), "std" or "sterr"
        (for mean), or None
    aes : "scatter" for points with error ticks, "line" for a line with a band
    legend : whether to draw the colorbar (if hue is continuous)
    color : colour for all groups (if no colorbar)
    err_kwargs : passed to the error marker / band

    kwargs are passed to plt.scatter or plt.plot.
    Returns the :class:`MedianData`.
    """
    if hue_label is None:
        hue_label = hue

    dat = MedianData(data, x=x, y=y, hue=hue, style=style, size=size,
            hue_bins=hue_bins, hue_binwidth=hue_binwidth,
            hue_binrange=hue_binrange,
            binsize=binsize, numbins=numbins, stat=stat, errorbar=errorbar)

    cb = create_cb(dat, hue_label, legend)
    plot_groups(dat, cb=cb, color=color, aes=aes, err_kwargs=err_kwargs,
                **kwargs)

    return dat


class MedianData(PlotData):
    def __init__(self, data, x=None, y=None,
            hue=None, style=None, size=None,
            hue_bins=None, hue_binwidth=None, hue_binrange=None, **kwargs):

        super().__init__(data, x=x, y=y, hue=hue, style=style, size=size)
        self.bin_hues(hue_bins, hue_binrange, hue_binwidth)

        self.has_errors = kwargs.get("errorbar") is not None

        binned = [self.bin(group, **kwargs) for _, group in self.groups()]

        self._old_data = data
        self._data = pd.concat(binned, ignore_index=True)


    def bin(self, df, stat, binsize=10, numbins=None, errorbar=None):
        df_sorted = df.sort_values(by="x")

        N = len(df_sorted)
        if numbins is None:
            numbins = N // binsize + (N % binsize > 0)
        numbins = max(min(numbins, N), 1)
        edges = np.round(np.linspace(0, N, numbins + 1)).astype(int)

        rows = []
        for i, j in zip(edges[:-1], edges[1:]):
            group = df_sorted.iloc[i:j]

            row = dict(x=_stat(group["x"], stat), y=_stat(group["y"], stat),
                       counts=len(group))
            if self.has_errors:
                row["y_l"], row["y_h"] = _stat_range(group.y, stat=stat,
                                                     errorbar=errorbar)
            for col in self.group_cols:
                row[col] = group[col].iloc[0]
            rows.append(row)

        return pd.DataFrame(rows)


    @property
    def x(self):
        return self.data["x"]

    @property
    def y(self):
        return self.data["y"]

    @property
    def hue(self):
        return self.data["hue"]

    @property
    def y_l(self):
        return self.data["y_l"]

    @property
    def y_h(self):
        return self.data["y_h"]




def _stat(x, stat="count", percentile=None):
    """
    Calculates the given statistic of x.
    """
    if percentile is not None:
        return np.percentile(x, percentile)

    if stat == "count":
        return len(x)
    elif stat == "mean":
        return np.mean(x)
    elif stat == "median":
        return np.median(x)
    elif stat == "std":
        return np.std(x)

    raise NotImplementedError(stat)



def _stat_range(x, stat="count", errorbar="std"):
    """
    Returns xl, xh, the lower and upper values of x
    based on the stat and errorbar setting.
    """

    if stat == "mean":
        x_c = np.mean(x)
        if errorbar == "std":
            e = np.std(x)
            return x_c - e, x_c + e
        elif errorbar == "sterr":
            e = np.std(x) / np.sqrt(len(x))
            return x_c - e, x_c + e

    elif stat == "median":
        if errorbar == "pi":
            return _stat(x, percentile=16), _stat(x, percentile=84)

    raise NotImplementedError(f"stat={stat}, errorbar={errorbar}")
