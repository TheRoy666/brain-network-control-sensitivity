# 06 · Model checks

Checks of the estimator, the signal scaling, the model order, the penalty and the operator normalization, reported in Supplementary Sections S8 to S11 and Supplementary Tables S4 and S5. Every script runs on standardized timeseries (`00_preprocessing/standardize_timeseries.py`) with the exact GraphNet estimator, except where a script compares against the originally submitted analysis, which it then names.

| order | script | what it computes | output in `results/06_model_checks/` |
|---|---|---|---|
| — | `checks_common.py` | shared code: loading, the GraphNet estimator in closed form for AR(p), the iterative solver of the originally submitted analysis (for Section S9 only), residual autocorrelation, Ljung–Box with Benjamini–Hochberg correction | — |
| 1 | `ar_order_and_residuals.py` | first-, second- and third-order operators by blocked five-fold cross-validation and BIC; residual auto- and cross-correlation and Ljung–Box tests; the iterative solver against the exact minimizer | `ar_order_{HCP,ADNI-400,ADNI-450,epilepsy}.csv` (standardized signals); `original_solver_convergence.csv` (signals as originally scaled) |
| 2 | `penalty_cross_validation.py` | held-out error over ridge 0.01–10⁴ and graph 0–10³ for first and second order; driver rankings at each participant's best setting; incoming against outgoing strength in the real data and in a simulated network fitted with and without standardization | `penalty_cv_summary.txt` |
| 3 | `../02_ec_uncertainty/graphnet_sensitivity.py` with 50 resamples over cells that include each cohort's best setting, summarized by `penalty_bootstrap_summary.py` | the bootstrap of Section 2.4 at the cross-validated settings: median driver τ and top-five overlap; HCP against ADNI | `penalty_bootstrap_summary.txt` |
| 4 | `operator_normalizations.py` | spectral radius 0.9, division by 1 + spectral radius (nctpy), largest singular value 0.9 | `operator_normalizations_summary.txt` |
| 5 | `fit_cost.py` | time per exact fit, per iterative fit, per minimum-energy evaluation and per Lyapunov solution, one thread | `fit_cost_summary.txt` |
| 6 | `signal_scale_diagnostic.py` | regional mean over standard deviation, and the spread of regional standard deviations, per cohort | printed (reads timeseries only) |
| 7 | `signal_scaling_comparison.py` | operator-divergence and clinical quantities under the original submission, the exact estimator without standardization, demeaned only, and standardized; `--repo` must be a checkout of commit `475c38c` for the original arm | `signal_scaling_comparison.csv` |

Outputs that name participants (per-subject tables) stay with the data; the deposited files are cohort summaries.

`reported_values.py` recomputes every number of Supplementary Sections S8 (normalization), S9, S10 and S11 and every cell of Supplementary Tables S4 and S5 from `results/06_model_checks/` and prints it beside the printed value (`make values` runs all stages).
