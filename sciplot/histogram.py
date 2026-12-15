import numpy as np
import matplotlib.pyplot as plt



def scotts_bin_width(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return 3.49 * np.std(x) / np.cbrt(len(x))

def scotts_bins(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    width = scotts_bin_width(x)
    return np.arange(np.min(x), np.max(x) + width, width)

def hist(x, bins=None, **kwargs):
    """plt.hist with Scott's-rule bins by default"""
    if bins is None:
        bins = scotts_bins(x)
    return plt.hist(x, bins=bins, **kwargs)

def hist2d(x, y, bins=None, norm="log", **kwargs):
    """plt.hist2d with Scott's-rule bins and a log colour scale by default"""
    if bins is None:
        bins = (scotts_bins(x), scotts_bins(y))

    return plt.hist2d(x, y, norm=norm, bins=bins, **kwargs)
