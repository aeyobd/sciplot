import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np



class HueMap:
    """Map values to colours. norm may be "linear", "log", or bin edges."""
    def __init__(self, clim, norm="linear", cmap=None):
        if cmap is None:
            cmap = plt.get_cmap()
        elif isinstance(cmap, str):
            cmap = plt.get_cmap(cmap)

        if isinstance(norm, (tuple, list, np.ndarray)):
            norm = np.asarray(norm)
            xs = 0.5*(norm[1:] + norm[: -1])
            colors = cmap((xs-clim[0])/(clim[1] - clim[0]))
            cmap = mpl.colors.ListedColormap(colors)
            norm = mpl.colors.BoundaryNorm(norm, len(norm) - 1)
        elif norm == "linear":
            norm = mpl.colors.Normalize(vmin=clim[0], vmax=clim[1])
        elif norm == "log":
            norm = mpl.colors.LogNorm(vmin=clim[0], vmax=clim[1])

        self._mpl = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)

    def __call__(self, val):
        return self._mpl.to_rgba(val)


class Colorbar:
    """A HueMap with a matching colorbar (drawn unless create=False).
    kwargs are passed to plt.colorbar."""
    def __init__(self, clim=None, norm="linear", huemap=None,
                 create=True, cmap=None, **kwargs):
        if huemap is None:
            self.map = HueMap(clim, norm, cmap=cmap)
        else:
            self.map = huemap

        if create:
            self._mpl = plt.colorbar(mappable=self.map._mpl, ax=plt.gca(),
                                     **kwargs)

            if isinstance(norm, (tuple, list, np.ndarray)):
                norm = np.asarray(norm)
                xs = 0.5*(norm[1:] + norm[: -1])
                self._mpl.set_ticks(xs)

    def __call__(self, val):
        return self.map(val)
