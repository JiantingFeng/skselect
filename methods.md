# Selection methods

Choose a method by the question you need to answer. A model may use a feature for prediction even if a correlated feature could replace it. A ranking, a subset with good validation performance and a set of statistical discoveries answer different questions.

| Method | What the score measures | Validation data |
| --- | --- | --- |
| [`gain`](#gain) | Importance assigned by the fitted estimator | No |
| [`permutation`](#permutation) | Drop in a chosen score after shuffling a column | Required |
| [`null_importance`](#null) | Importance relative to shuffled targets | No |
| [`rfe`](#rfe) | Quality of a nested sequence of subsets | Explicit or internal |
| [`boruta_shap`](#boruta) | Wins against shuffled shadow features | No |
| [`knockoffs`](#knockoffs) | Contrast with a paired synthetic copy | No |
| [`cpi`](#cpi) | Loss increase after a conditional perturbation | Explicit or internal |

`method="auto"` uses CPI for $p\leq 80$. For $p>80$, it first ranks columns by gain, keeps $\min(p,\max(30,\operatorname{round}(0.35p)))$ candidates and runs CPI on them. The internal holdout is reserved before this screen. Use [two explicit stages](#stages) to change the ratio or the selection models.

<a id="errors"></a>

## What counts as a false discovery?

Suppose the rows of $(X,Y)$ are independent draws, $X$ has $p$ columns and $X_{-j}$ contains every column except $j$. One possible null hypothesis is conditional independence,

$$
H_{0j}: Y \perp\!\!\!\perp X_j \mid X_{-j}.
$$

If a proxy is generated from a signal plus independent noise, its marginal association with the response may be strong even though it adds no information given the signal. Selecting that proxy counts as a false discovery under this definition. Finding all predictors related to the response is a different objective. None of these procedures establishes causality.

For selected indices $\widehat S$ and null indices $\mathcal H_0$, define

$$
\operatorname{FDP}=\frac{|\widehat S\cap\mathcal H_0|}{\max(1,|\widehat S|)},
\qquad
\operatorname{FDR}=\mathbb E[\operatorname{FDP}].
$$

A single trial has one false discovery proportion. The [benchmark](benchmarks.md) averages these proportions over independent generated datasets within a setting. An empty selection has FDP zero and, when signals exist, power zero.

### Multiple testing

Given ordered p-values $p_{(1)}\leq\cdots\leq p_{(m)}$, Benjamini–Hochberg (BH) uses

$$
p_{(k)}^{\mathrm{BH}}=\min\left(1,\min_{r\geq k}\frac{m}{r}p_{(r)}\right).
$$

`p_adjust="bonferroni"` uses $\min(1,mp_j)$, and `"none"` retains the raw value. BH requires valid null p-values and suitable dependence, such as independence or positive regression dependence on the null subset. Bonferroni requires valid individual tests. Neither correction repairs an invalid null model. See [Benjamini & Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) and [Benjamini & Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998).

> **Check the mask before interpreting discoveries.** `raw_support_` records the method's decision. `get_support()` includes requested lower and upper column counts. Forcing extra columns or truncating a discovery set can change its error properties.

<a id="gain"></a>

## Gain and attribution

The gain score for a tree ensemble sums the objective improvements at nodes splitting on column $j$,

$$
I_j=\sum_t\sum_{v\in\mathcal V_t:\,j(v)=j}\Delta\mathcal L_v .
$$

`gain` selects $I_j>\max(0,\tau)$, where $\tau$ defaults to the mean importance across all columns. XGBoost uses `total_gain`. LightGBM sums split gains. For histogram gradient boosting, the implementation reads fitted tree nodes and restores the input order when the model internally moves categorical columns first. The numerical scales depend on the learner.

For methods accepting `importance_type="shap"`, XGBoost uses `pred_contribs=True` and LightGBM uses `pred_contrib=True`. Discard the bias column, reshape multiclass predictions into sample, class and feature axes and average absolute attributions,

$$
I_j^{\mathrm{SHAP}}=\frac{1}{nC}\sum_{i=1}^n\sum_{c=1}^{C}|\phi_{icj}|.
$$

Here $C=1$ for regression and binary outputs. Other scikit-learn estimators use histogram split gain, `feature_importances_`, absolute coefficients scaled by column standard deviation, or a three-shuffle prediction-sensitivity score. Only the XGBoost and LightGBM paths compute native TreeSHAP. See [references 3, 10, 11 and 15](references.md).

<a id="permutation"></a>

## Permutation importance

For a validation score $M$ where larger values are better, shuffle column $j$ independently in each of $R$ repeats. Let $X^{(j,r)}$ denote the perturbed validation matrix.

$$
\Delta_{jr}=M(\hat f,X,y)-M(\hat f,X^{(j,r)},y),\qquad
I_j=\frac{1}{R}\sum_{r=1}^R\Delta_{jr}.
$$

`importances_std_` is the sample standard deviation across repeats. Reusing the same validation rows does not create $R$ independent datasets. Unconditional shuffles can also produce unrealistic combinations of correlated inputs.

- For log loss and squared error, compute each row's average loss change across repeats and use the [paired test](#paired). With negative RMSE, score changes are in RMSE units, while the paired test uses squared losses.
- For binary `"roc_auc"` or a two-argument metric with at least ten validation rows, draw 120 paired bootstrap row samples, cycling through the stored permutations. Skip invalid draws. If $B$ scores are valid, the estimated tail fraction is $(1+\#\{b:\Delta_b^*\leq0\})/(1+B)$. This has limited resolution and is approximate.
- Other scorers use a one-sided t statistic over repeat differences. That describes variation from shuffling a fixed holdout. With only one repeat there is no repeat variance estimate and the fallback p-value is one.

Keep columns above `threshold` (default zero) whose adjusted p-values are at most `alpha`. For a custom loss, use [a negative scorer](quickstart.md#validation). For background, see [Breiman (2001)](https://doi.org/10.1023/A:1010933404324) and [Fisher et al. (2019)](https://www.jmlr.org/papers/v20/18-760.html).

<a id="null"></a>

## Null importance

Fit the original model to obtain $I_j$. Refit a clone after each of $K$ independent target permutations to obtain $I_j^{(k)}$. The selection rule and reported tail fraction are

$$
\begin{aligned}
\tau_j &= Q_u\!\left(I_j^{(1)},\ldots,I_j^{(K)}\right),\\
\widehat S &= \{j:I_j>\max(\tau_j,10^{-12})\},\\
p_j&=\frac{1+\sum_{k=1}^K \mathbf{1}\{I_j^{(k)}\ge I_j\}}{K+1}.
\end{aligned}
$$

Defaults are $K=50$ and $u=0.95$. Selection uses the quantile. The tail fractions are unadjusted diagnostics. Shuffling the entire target removes associations with all predictors, so the reference distribution represents a global null. See [Altmann et al. (2010)](https://doi.org/10.1093/bioinformatics/btq134).

<a id="rfe"></a>

## Recursive feature elimination

Begin with all columns. At step $k$, fit on the remaining subset $A_k$, score it on validation rows, then remove the least important columns. A fractional `step` rounds the product of the fraction and the current width, with at least one removal. An integer step removes a fixed count. The final subset is the smallest visited one within the score tolerance $\epsilon$,

$$
k^\star\in\arg\min_{k:\,V_k\geq\max_\ell V_\ell-\epsilon}|A_k|.
$$

`rfe_history_` contains feature counts, indices, validation scores and available best iterations. The repeated use of validation rows makes the peak score optimistic. Use an outer test fold for performance. See [Guyon et al. (2002)](https://doi.org/10.1023/A:1012487302797).

<a id="boruta"></a>

## Boruta with shadow features

Independently shuffle every column to create shadows. Shuffle the order of the $2p$ columns before training and undo that permutation when reading scores. At round $k$, compare each original score with a quantile $u_s$ of the shadows, by default their maximum.

$$
H_j=\sum_{k=1}^K\mathbf 1\!\left\{I^{(k)}_j>
\max(10^{-12},Q_{u_s}(I_{\rm shadow}^{(k)}))\right\}.
$$

Compare $H_j$ with $B\sim\operatorname{Binomial}(K,1/2)$. Adjust the upper and lower tails separately, by default using Bonferroni. A small upper tail yields `Accepted`, a small lower tail yields `Rejected`, and the rest are `Tentative`. The upper tail takes precedence. `include_tentative=True` retains undecided columns.

The binomial tail calculation is exact for that reference law. Reusing rows across rounds and competing against a maximum do not guarantee independent fair-coin wins. Interpret the labels as screening decisions. See [Kursa & Rudnicki (2010)](https://doi.org/10.18637/jss.v036.i11).

<a id="knockoffs"></a>

## Gaussian knockoffs

A model-X knockoff $\widetilde X$ should be independent of the response conditional on $X$, and the joint distribution of $(X,\widetilde X)$ should be invariant to swapping any subset of feature pairs. The feature statistic must change sign for each swapped pair while leaving the others unchanged. These conditions are central to the [model-X guarantee](https://arxiv.org/pdf/1610.02351#page=13).

### Fit the feature distribution

For nonconstant standardized columns $Z$, let $R=Z^\top Z/n$. The off-diagonal correlation estimate uses adaptive thresholding inspired by [Rothman et al. (2009)](https://doi.org/10.1198/jasa.2009.0101),

$$
\widehat\Sigma_{jk}=\operatorname{sign}(R_{jk})
\max\left(0,|R_{jk}|-\frac{\tau^3}{\max(R_{jk}^2,10^{-12})}\right),
\qquad \tau=\frac{2}{\sqrt n}.
$$

Set the diagonal to one. If needed, clip eigenvalues below $10^{-3}$ and rescale to a correlation matrix. Missing values are imputed from the training data. Categorical copies are rounded and clipped to valid codes.

### Choose the pairing strength

Let $S=\operatorname{diag}(s)$. Positive semidefiniteness of the joint covariance requires $S\succeq0$ and $2\widehat\Sigma-S\succeq0$.

$$
G=\begin{pmatrix}
\widehat\Sigma & \widehat\Sigma-S \\
\widehat\Sigma-S & \widehat\Sigma
\end{pmatrix}.
$$

- `"equi"` uses a common diagonal initialized from $1.8\lambda_{\min}(\widehat\Sigma)$, clipped to $[10^{-4},0.99]$ for multiple active columns.
- `"sdp"` uses damped coordinate increases toward larger $\sum_j s_j$. This is a heuristic without a global optimality certificate.
- `"mvr"` uses the [minimum variance-based reconstructability objective](https://doi.org/10.1214/21-AOS2104). With $M=2\widehat\Sigma-S$, the objective is

$$
\operatorname{tr}(M^{-1})+\sum_j s_j^{-1}.
$$

The Sherman–Morrison identity gives an unconstrained update for coordinate $j$. Writing $d=(M^{-1})_{jj}$ and $c=\lVert M^{-1}e_j\rVert_2^2$, the variable part of the objective and its stationary update are

$$
g(\delta)=\frac{c\,\delta}{1-d\delta}+\frac1{s_j+\delta},
\qquad
\delta^\star=\frac{1-s_j\sqrt{c}}{\sqrt{c}+d}.
$$

The implementation clips each step to preserve feasibility and uses at most 25 coordinate sweeps.

### Draw copies and apply the filter

With independent standard Gaussian noise $V$ and $LL^\top=2S-S\widehat\Sigma^{-1}S$, draw

$$
\widetilde Z=Z(I-\widehat\Sigma^{-1}S)+VL^\top .
$$

The sampler uses the symmetric square root $L=Q\sqrt{D_+}Q^\top$ of the conditional covariance, with negative numerical eigenvalues clipped to zero. The two factors of $Q$ cancel arbitrary eigenvector sign choices. This stabilizes a fixed random draw across linear algebra libraries. Small floating-point and learner differences may remain.

Restore the original scales. Fit once on the randomly reordered augmented matrix and restore the original pair order. The contrast is $W_j=|I_j|-|\widetilde I_j|$. For offset $a\in\{0,1\}$, search the observed nonzero magnitudes $\mathcal T=\{|W_j|: W_j\ne0\}$,

$$
T_a=\min\left\{t\in\mathcal T:
\frac{a+\#\{j:W_j\leq-t\}}{\max(1,\#\{j:W_j\geq t\})}\leq q\right\}.
$$

Select $W_j\geq T_a$. With no admissible threshold, set $T_a=+\infty$ and select nothing. Write $R$ for the number selected and $V$ for the number of selected nulls. Under the required assumptions, the two filters target different error rates [Barber & Candès (2015)](https://doi.org/10.1214/15-AOS1337).

$$
\begin{aligned}
a=1\quad &\operatorname{FDR}=\mathbb E\left[\frac{V}{\max(1,R)}\right]\leq q,\\
a=0\quad &\operatorname{mFDR}=\mathbb E\left[\frac{V}{R+1/q}\right]\leq q.
\end{aligned}
$$

The [calibration table](benchmarks.md#calibration) reports both ratios for the offset-zero filter.

**Why zero columns?** With $a=1$, the numerator is at least one. A nonempty raw result needs at least $\lceil 1/q\rceil$ discoveries. At $q=0.05$ that means at least 20 selected columns. It does not require 20 known true signals. Changing the offset changes the error criterion.

**What the implementation can claim.** The package estimates the feature distribution from the data. An estimated covariance, non-Gaussian dependence, categorical rounding and asymmetric learners can violate the ideal assumptions. The threshold is implemented directly, but finite-sample FDR control is not guaranteed for arbitrary inputs. See [Robust inference with knockoffs](https://doi.org/10.1214/19-AOS1852).

<a id="cpi"></a>

## Conditional permutation importance

Fit a predictor $\hat f$ on training rows. For each column $j$, fit a second model $\hat m_j$ predicting $X_j$ from $X_{-j}$ on those same training rows. For a quantitative feature, form residuals on validation rows and shuffle them,

$$
\begin{aligned}
e_{ij}&=x_{ij}-\hat m_j(x_{i,-j}),\\
\widetilde x_{ij}^{(r)}&=\hat m_j(x_{i,-j})+e_{\pi_r(i),j}.
\end{aligned}
$$

Shuffling residuals relies on an adequate conditional mean and approximately exchangeable errors. In particular, changing variance across the conditioning variables can invalidate the approximation.

### Conditional models

For complete numeric predictors the default is ridge regression. Let $A=UDV^\top$ be the thin SVD of the centered conditioning matrix. Let $z$ be the centered **feature being predicted**, $X_j$. For each candidate penalty $\lambda$ define $h_k=d_k^2/(d_k^2+\lambda)$. The [GCV](https://doi.org/10.1080/00401706.1979.10489751) criterion used to rank penalties is

$$
\frac{\lVert z-U\operatorname{diag}(h)U^\top z\rVert_2^2}
     {\max(10^{-6},n_{\rm train}-1-\sum_k h_k)^2}.
$$

The search covers 30 log-spaced penalties from $10^{-4}$ through $10^3$. With missing or categorical conditioning columns, `"auto"` falls back to a shallow tree unless `nan_strategy="impute"` requests the ridge path. When $X_j$ itself is categorical, a shallow classifier estimates category probabilities and the method samples from them. Missing entries of the perturbed column stay in place.

<a id="paired"></a>

### Paired loss test

Use squared error for regression and negative log probability for classification. Average changes over $R$ draws for each of $m$ validation rows before estimating variability.

$$
d_{ij}=\frac1R\sum_{r=1}^R\ell(y_i,\hat f(\widetilde x_i^{(j,r)}))
-\ell(y_i,\hat f(x_i)),\qquad
t_j=\frac{\sqrt{m}\,\overline d_j}{s_{d,j}}.
$$

For positive means and nonzero sample standard deviation the one-sided p-value is $1-F_{t_{m-1}}(t_j)$. Other cases receive one. `importances_std_` measures variation across validation rows here. With BH, compare the adjusted p-value to `fdr`. Other corrections use `alpha`. Importance must also exceed `threshold`, default zero.

These p-values are approximate. A misspecified conditional model, dependence across rows or a predictor insensitive to a relevant column can distort inference. See [Chamma et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d60e14c19cd6e0fc38556ad29ac8fbc9-Abstract-Conference.html). [Watson & Wright (2021)](https://doi.org/10.1007/s10994-021-06030-6) use a related knockoff-based construction under the same acronym.

<a id="stages"></a>

## Two stages

Stage one builds a candidate set $C$. Stage two tests or ranks only those columns and maps its results back to the original order. A discarded column cannot return. Conditioning on $C\setminus\{j\}$ can also change the null hypothesis compared with conditioning on all other columns.

For second-stage knockoffs, `sample_split="auto"` assigns 35% of rows to screening and the rest to testing if $n\geq300$. Smaller samples reuse rows unless you set an explicit fraction. With other second-stage methods, the default reuses training rows. For CPI, reserve an independent validation set before screening. Sample separation reduces one source of selection bias. It cannot restore omitted signals or repair an inaccurate conditional sampler. See [Barber & Candès (2019)](https://doi.org/10.1214/18-AOS1755).
