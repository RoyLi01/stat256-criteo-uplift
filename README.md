# The Incremental Value of Treatment Effect Targeting in Online Advertising under Capacity Constraints

**Ruoyang Li · STAT 256 · Causal Inference**

[Research paper](report.pdf) · [Slides](presentation/Criteo.pdf) · [Speaker notes](presentation/Criteo_Speaker_Script.md) · [Results](results/)

When only a fraction of users can enter an ad auction, should an advertiser prioritize people who are likely to visit the website or people whose decision to visit is most likely to change because of the campaign?

This project compares the two strategies using 13,979,592 records from the Criteo Uplift Dataset. It extends the empirical analysis in Section 5.2 of [Diemert et al.](https://arxiv.org/abs/2111.10106) using observed visits and conversions. The primary outcome is a website visit. The analysis uses the same targeting decisions to evaluate conversions as a secondary outcome.

## Findings

**At 20% coverage, the two strategies performed similarly.** Ranking users by the estimated conditional average treatment effect (CATE) yielded an estimated 2.5 additional visitors per 100,000 candidates relative to ranking by predicted visit probability under treatment. The paired 95% confidence interval included zero. At 10% coverage, the estimated advantage rose to 79.2 visitors. This exploratory result warrants a follow-up experiment at the tighter quota.

| Share eligible | Random selection | Response ranking | TARNet | TARNet minus response (95% CI) |
|---|---:|---:|---:|---:|
| 20% (primary) | 145.4 | 651.1 | 653.6 | 2.5 [−21.9, 27.0] |
| 10% (exploratory) | 72.7 | 499.5 | 578.7 | 79.2 [50.0, 108.5] |

The first three estimates measure additional visitors per 100,000 **candidates** relative to making everyone ineligible. The last column compares policies on the same test users. Differences are computed before rounding. The intervals are pointwise and do not adjust for multiple comparisons.

![Estimated additional visitors per 100,000 candidates by share eligible for ads](results/figures/visit_curve.png)

## Study design

- **Treatment.** The experiment assigned eligibility to participate in ad auctions. Actual exposure occurred after assignment and is excluded from the predictors. Each eligible user counts as one unit of capacity. The data lack auction costs and order values, so the analysis cannot estimate financial returns.
- **Training and selection.** A seeded shuffle splits users into training (60%), validation (20%), and test (20%) samples. The response policy ranks users by their predicted visit probability under treatment. A LightGBM T-learner, an honest causal forest, and a PyTorch TARNet estimate visit lift using features `f0` through `f11`. TARNet achieved the highest validation gain at 20% coverage. The analysis keeps that choice fixed for testing.
- **Evaluation.** Each policy selects the top-ranked users up to the same quota. The estimate averages their augmented inverse probability weighted (AIPW) scores over all candidates, assigning zero to unselected users. The main analysis uses a treatment probability of 0.85. A sensitivity analysis uses fitted propensity scores. A paired bootstrap with 499 draws recalculates each ranking cutoff while keeping the trained models fixed.
- **Identification.** The pooled release shows small differences in covariates across treatment groups. At full coverage, the unadjusted test-set difference in visit rates is 1.041 percentage points, compared with 0.727 after AIPW adjustment. A causal interpretation requires pretreatment covariates, conditional exchangeability, overlap, and no interference. The release lacks advertiser identifiers, which prevents clustering standard errors by advertiser.

## Reproduce the analysis

The paper, slides, and aggregate results are available without running the code. To set up Python 3.11 and run the four tests that require no data download, run these commands from the repository root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_project.Estimation
```

Both runs below use `curl` to download the full archive if it is missing. Allow about 3 GB of disk space for the analysis. The full run was tested on a CPU with 16 GB of RAM. On macOS, LightGBM may require `libomp`.

### Quick run

The source file is ordered by treatment group. The pipeline shuffles the entire dataset before taking a 100,000-row sample. This run writes to `run_100000/` and leaves the reported results unchanged.

```sh
python run.py --n 100000 --reps 49
```

### Full analysis

This command verifies and unpacks the data, fits the models, updates `results/`, regenerates the paper figures, and runs all ten tests.

```sh
python run.py --prepare
```

After the full run, use `python run.py --evaluate-only` to reuse cached scores or `python -m unittest -v test_project` to rerun the tests. The cache stores validation scores followed by test scores. Scoring new users with the causal forest requires refitting it.

### Build the paper and slides

The repository includes all vector figures. To compile the [paper](report.tex) with [BibTeX references](references.bib) and the [Beamer slides](presentation/Criteo.tex), run the following commands with a LaTeX installation that includes `latexmk`.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
(cd presentation && latexmk -pdf -interaction=nonstopmode -halt-on-error Criteo.tex)
```

For Overleaf, import the [paper source archive](latex-source.zip) or the [slide source archive](presentation/Criteo_LaTeX.zip) and select pdfLaTeX. The paper and slides contain fixed numerical summaries. Check the text and tables against the new results after changing the data, models, or random seed.

## Code and results

| Step | Implementation | Outputs |
|---|---|---|
| Verify and shuffle the data with seed 256 | [prepare.py](prepare.py) | [Study design](results/design.json), [group counts](results/groups.csv), [covariate balance](results/balance.csv), [average effects](results/ate.csv) |
| Fit the outcome and treatment effect models | [train.py](train.py) | Local prediction scores for the validation and test samples |
| Estimate treatment probabilities | [overlap.py](overlap.py) | [Overlap diagnostics](results/overlap.json) |
| Select and compare policies | [evaluate.py](evaluate.py) | [Validation estimates](results/validation.csv), [selected model](results/selected.json), [policy gains](results/policy.csv), [paired contrasts](results/contrasts.csv), [score deciles](results/deciles.csv), [heterogeneity](results/heterogeneity.csv) |
| Check sensitivity to assumptions and quotas | [evaluate.py](evaluate.py), [bootstrap.py](bootstrap.py) | [Sensitivity estimates](results/sensitivity.csv), [optional quota use](results/positive_only.csv), [area under the gain curve](results/area.csv), [bootstrap intervals](results/bootstrap.csv) |
| Examine users selected by only one policy | [disagreement.py](disagreement.py) | [Selection differences](results/disagreement.csv), [post hoc comparison across quotas](results/quota_difference.csv) |
| Generate graphics | [figures.py](figures.py), [paper_figures.py](paper_figures.py), [make_figures.py](presentation/make_figures.py) | [Analysis plots](results/figures/), [paper figures](results/paper/), [slide figures](presentation/figures/) |

In the policy table, `gain` is the AIPW estimate, `raw` is the within-group difference in means multiplied by the selected share, and `selected` is the number of eligible test users. In the contrasts table, `gain_diff` compares a policy with its baseline and `adjusted_diff` uses fitted propensity scores. Average effects are in probability units. Decile and heterogeneity estimates are in percentage points.

## Public data

[Download page](https://github.com/maks-sh/scikit-uplift-data/releases/tag/criteo-v1) · [Variable definitions and versions](https://www.uplift-modeling.com/en/latest/tutorials/criteo-uplift-data-analysis.html) · [Checksum source](https://github.com/maks-sh/scikit-uplift/blob/master/sklift/datasets/datasets.py)

The mirror uses the release tag `criteo-v1`. The file `criteo.csv.gz` contains 12 features and an exposure indicator. Its MD5 checksum is `d2236769ef69e9be52556110102911ec`. The raw data, local environment, and user-level prediction caches are excluded from version control.
