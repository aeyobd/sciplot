import itertools

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox


# matplotlib legend location codes, plus two outside the axes
LOCS = {
    "upper right": 1,
    "upper left": 2,
    "lower left": 3,
    "lower right": 4,
    "outside right": -1,
    "outside bottom": -2,
}


class Legend:
    """
    A legend placed in the emptiest corner of the axes (or outside the
    axes if every corner is crowded).

    Params
    ------
    loc : one of LOCS, a matplotlib location code, or None to choose
    ax : axes (default current axes)
    labels : replacement label texts
    color_only : hide the handles and colour the labels instead
    transpose : fill columns row-first (needs ncols)

    kwargs are passed to ax.legend.
    """
    def __init__(self, loc=None, ax=None, labels=None,
                 color_only=False, transpose=False, **kwargs):

        if ax is None:
            ax = plt.gca()
        self.mpl_ax = ax

        if color_only:
            kwargs["handlelength"] = 0

        self.kwargs = kwargs
        self.transpose = transpose
        self._handles, self._labels = ax.get_legend_handles_labels()
        self.mpl_leg = ax.legend(self._handles, self._labels, **kwargs)

        self.locate(loc=loc)
        if labels is not None:
            self.labels = labels

        if color_only:
            self.hide_handles()
            self.color_labels()


    @property
    def labels(self):
        return [t.get_text() for t in self.mpl_leg.texts]

    @labels.setter
    def labels(self, a):
        for text, label in zip(self.mpl_leg.texts, a):
            text.set_text(label)

    @property
    def handles(self):
        return self.mpl_leg.legend_handles

    @property
    def ms(self):
        return [h.get_markersize() for h in self.handles]

    @ms.setter
    def ms(self, size):
        if isinstance(size, (int, float)):
            size = [size] * len(self.handles)
        elif len(size) != len(self.handles):
            raise ValueError("size must be same len as handles")

        for h, s in zip(self.handles, size):
            if isinstance(h, mpl.collections.PathCollection):
                h.set_sizes([s**2])
            else:
                h.set_markersize(s)

    def hide_handles(self):
        for h in self.handles:
            h.set_visible(False)

        self.mpl_leg.handlelength = 0


    def color_labels(self):
        for t, c in zip(self.mpl_leg.get_texts(), self.colors):
            t.set_color(c)


    @property
    def colors(self):
        cs = []
        for handle in self.handles:
            if isinstance(handle, mpl.lines.Line2D):
                cs.append(handle.get_color())
                continue

            c = np.atleast_2d(handle.get_edgecolor())
            if len(c) == 0 or c[0][3] == 0:
                c = np.atleast_2d(handle.get_facecolor())
            cs.append(c[0])
        return cs


    @colors.setter
    def colors(self, cs):
        for h, c in zip(self.handles, cs):
            h.set_color(c)


    def create_legend(self):
        handles, labels = self._handles, self._labels
        if self.transpose:
            ncols = self.kwargs["ncols"]
            handles = list(transpose(handles, ncols))
            labels = list(transpose(labels, ncols))

        self.mpl_leg = self.mpl_ax.legend(handles, labels, **self.kwargs)


    def locate(self, loc=None):
        if loc is None:
            loc = find_best_position(self.mpl_leg)

        if isinstance(loc, str):
            loc = LOCS.get(loc, loc)

        # have to remove and recreate
        self.mpl_leg.remove()

        if loc == -1:
            self.kwargs["loc"] = "upper left"
            self.kwargs["bbox_to_anchor"] = (1, 1)
        elif loc == -2:
            self.kwargs["loc"] = "upper left"
            self.kwargs["bbox_to_anchor"] = (0, 0)
        else:
            self.kwargs["loc"] = loc

        self.create_legend()



def transpose(items, ncol):
    return itertools.chain(*[items[i::ncol] for i in range(ncol)])


def find_best_position(legend, max_bad=5):
    """Returns the corner (location code 1-4) whose legend overlaps
    the least data, or -1 (outside right) if all overlap more than max_bad."""
    locs = [1, 2, 3, 4]
    badnesses = [eval_position(legend, code) for code in locs]

    if min(badnesses) > max_bad:
        return -1
    else:
        return locs[badnesses.index(min(badnesses))]



def eval_position(legend, code):
    """
    Counts how much plotted data a legend at location code would cover,
    following matplotlib's Legend._find_best_position.
    Uses matplotlib private methods.
    """
    renderer = legend.figure._get_renderer()
    bbox_full = legend.get_window_extent(renderer)
    width, height = bbox_full.width, bbox_full.height

    bboxes, lines, offsets = legend._auto_legend_data(renderer)

    bbox = Bbox.from_bounds(0, 0, width, height)

    l, b = legend._get_anchored_bbox(code, bbox,
                                     legend.get_bbox_to_anchor(),
                                     renderer)

    legendBox = Bbox.from_bounds(l, b, width, height)

    badness = (sum(legendBox.count_contains(line.vertices)
                   for line in lines)
               + legendBox.count_contains(offsets)
               + legendBox.count_overlaps(bboxes)
               + sum(line.intersects_bbox(legendBox, filled=False)
                     for line in lines))

    return badness
