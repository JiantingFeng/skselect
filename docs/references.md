# References

[Download the BibTeX bibliography](references.bib). The numbers below identify sources in the [method guide](methods.md). The [real-data guide](real_data.md#literature) links each example to a particular section, table or figure.

## Tests, scores and feature selection

1. Benjamini, Y. & Hochberg, Y. (1995). [Controlling the false discovery rate](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x). *JRSS B* 57, 289–300. The BH step-up procedure.
2. Golub, G. H., Heath, M. & Wahba, G. (1979). [Generalized cross-validation as a method for choosing a good ridge parameter](https://doi.org/10.1080/00401706.1979.10489751). *Technometrics* 21, 215–223. Selection of the ridge penalty.
3. Breiman, L. (2001). [Random forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning* 45, 5–32. Permutation importance and early benchmark datasets.
4. Guyon, I., Weston, J., Barnhill, S. & Vapnik, V. (2002). [Gene selection for cancer classification using support vector machines](https://doi.org/10.1023/A:1012487302797). *Machine Learning* 46, 389–422. Recursive elimination. Here the ranking can use a different estimator.
5. Strobl, C. et al. (2008). [Conditional variable importance for random forests](https://doi.org/10.1186/1471-2105-9-307). *BMC Bioinformatics* 9, 307. Background on conditioning when inputs are correlated.
6. Rothman, A. J., Levina, E. & Zhu, J. (2009). [Generalized thresholding of large covariance matrices](https://doi.org/10.1198/jasa.2009.0101). *JASA* 104, 177–186. The threshold family motivates the fitted correlation estimate. The numerical cutoff is a package choice.
7. Altmann, A. et al. (2010). [Permutation importance: a corrected feature importance measure](https://doi.org/10.1093/bioinformatics/btq134). *Bioinformatics* 26, 1340–1347. The null importance method uses an empirical quantile rather than fitting a parametric null.
8. Kursa, M. B. & Rudnicki, W. R. (2010). [Feature selection with the Boruta package](https://doi.org/10.18637/jss.v036.i11). *Journal of Statistical Software* 36(11), 1–13. Source of the shadow comparison. Our implementation uses a fixed number of rounds.

## Knockoffs and tree models

9. Barber, R. F. & Candès, E. J. (2015). [Controlling the false discovery rate via knockoffs](https://doi.org/10.1214/15-AOS1337). *Annals of Statistics* 43, 2055–2085. Knockoff and Knockoff+ thresholds.
10. Chen, T. & Guestrin, C. (2016). [XGBoost: A scalable tree boosting system](https://doi.org/10.1145/2939672.2939785). *KDD*, 785–794.
11. Ke, G. et al. (2017). [LightGBM: A highly efficient gradient boosting decision tree](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *NeurIPS* 30.
12. Candès, E., Fan, Y., Janson, L. & Lv, J. (2018). [Panning for gold: Model-X knockoffs for high-dimensional controlled variable selection](https://doi.org/10.1111/rssb.12265). *JRSS B* 80, 551–577. See [Definition 3.1 and Theorem 3.4](https://arxiv.org/pdf/1610.02351) for exchangeability, sign flips and the error criterion.
13. Barber, R. F. & Candès, E. J. (2019). [A knockoff filter for high-dimensional selective inference](https://doi.org/10.1214/18-AOS1755). *Annals of Statistics* 47, 2504–2537. Background for screening on a separate sample.
14. Fisher, A., Rudin, C. & Dominici, F. (2019). [All models are wrong, but many are useful](https://www.jmlr.org/papers/v20/18-760.html). *JMLR* 20(177), 1–81. Model reliance and permutation scores.
15. Lundberg, S. M. et al. (2020). [From local explanations to global understanding with explainable AI for trees](https://doi.org/10.1038/s42256-019-0138-9). *Nature Machine Intelligence* 2, 56–67. Tree attribution and aggregation.
16. Watson, D. S. & Wright, M. N. (2021). [Testing conditional independence in supervised learning algorithms](https://doi.org/10.1007/s10994-021-06030-6). *Machine Learning* 110, 2107–2129. Their conditional predictive impact uses knockoff sampling. The package's CPI uses residual permutation or categorical resampling.
17. Spector, A. & Janson, L. (2022). [Powerful knockoffs via minimizing reconstructability](https://doi.org/10.1214/21-AOS2104). *Annals of Statistics* 50, 252–276. Minimum variance-based reconstructability (MVR).
18. Chamma, A., Engemann, D. A. & Thirion, B. (2023). [Statistically valid variable importance assessment through conditional permutations](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d60e14c19cd6e0fc38556ad29ac8fbc9-Abstract-Conference.html). *NeurIPS* 36, 67662–67685. Conditional permutation methodology.
19. Barber, R. F., Candès, E. J. & Samworth, R. J. (2020). [Robust inference with knockoffs](https://doi.org/10.1214/19-AOS1852). *Annals of Statistics* 48, 1409–1431. Consequences of an estimated feature distribution.
20. Benjamini, Y. & Yekutieli, D. (2001). [The control of the false discovery rate in multiple testing under dependency](https://doi.org/10.1214/aos/1013699998). *Annals of Statistics* 29, 1165–1188. Dependence assumptions for BH.

## Dataset sources

- Efron, B., Hastie, T., Johnstone, I. & Tibshirani, R. (2004). [Least angle regression](https://doi.org/10.1214/009053604000000067). *Annals of Statistics* 32, 407–499. The [scikit-learn diabetes loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) includes 442 observations.
- Sejnowski, T. & Gorman, R. (1988). [Connectionist Bench (Sonar, Mines vs. Rocks)](https://doi.org/10.24432/C5T01Q). UCI Machine Learning Repository, CC BY 4.0.
- Wolberg, W. et al. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI Machine Learning Repository, CC BY 4.0.
- [OpenML Ozone, dataset 41197, version 1](https://www.openml.org/d/41197). See the [mlbench codebook](https://search.r-project.org/CRAN/refmans/mlbench/html/Ozone.html) for units and column descriptions.

## Documentation design

The chart pairs vermilion and indigo from [Color Hunt](https://colorhunt.co/palettes/blue-orange-navy). The warm paper and deep navy themes follow the [Radix Colors scale guidance](https://www.radix-ui.com/colors/docs/palette-composition/understanding-the-scale). [IBM Plex Sans](https://fontsource.org/fonts/ibm-plex-sans) and [IBM Plex Mono](https://fontsource.org/fonts/ibm-plex-mono) ship with the site. Chinese text uses available system fonts. [Zensical](https://zensical.org/docs/setup/offline/) builds the HTML, and [KaTeX](https://katex.org/docs/browser) renders the equations locally.
