# sciplot

Plotting functions for scientific data on top of matplotlib.
Pairs well with the arya styles but does not depend on them.

```python
import sciplot

sciplot.binnedplot(df, x="mass", y="radius", hue="age", binwidth=0.5)
sciplot.medianplot(df, x="mass", y="radius", binsize=50, aes="line")
sciplot.Legend(color_only=True)
```

- `binnedplot`: mean / median / count of y in bins of x (Bayesian blocks by
  default), with std, standard-error or 16-84 percentile errors. Groups by
  hue/style/size; a continuous hue gets a colorbar, and can be binned with
  `hue_bins` / `hue_binwidth`.
- `medianplot`: running median (or mean) in bins of equal numbers of points.
- `Colorbar`, `HueMap`: map values to colours, with a matching colorbar.
- `Legend`: places the legend in the emptiest corner (or outside the axes),
  with options to colour labels and hide handles.
- `hist`, `hist2d`: `plt.hist` / `plt.hist2d` with Scott's-rule bins.

Requires matplotlib >= 3.8, numpy, pandas, scipy, and astropy.
