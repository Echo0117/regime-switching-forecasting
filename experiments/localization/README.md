# Switch-localization uncertainty layer

Turns each detected regime boundary into a **candidate set of plausible switch
locations**, and evaluates how often that set contains the true switch. This
produces Table 2 and Figure 3 of the paper.

Run both scripts **from this directory** (they import each other as top-level
modules):

```bash
cd experiments/localization
python regime_localization_experiment.py     # Table 2 (add --quick for a smoke test)
python regime_localization_gallery.py        # Figure 3 gallery
```

Output goes to `output/localization/` at the repository root.

## Files

| File | Role |
|---|---|
| `regime_localization_experiment.py` | Coverage study (Table 2). Also holds the Bayesian HPD baseline (`bayesian_changepoint_posterior`, `bayesian_hpd_set`). |
| `calibrated_localization.py` | Block bootstrap (`calibrated_changepoint_set`) and candidate-wise block permutation (`permutation_changepoint_set`). |
| `mcp_localization.py` | Matrix-of-conformal-p-values construction ("Raw MCP") and the synthetic single-change generators. |
| `regime_localization_gallery.py` | Figure 3: the four candidate sets drawn over the DS3M residual signal, per dataset. |

## The four constructions

All target level `1 - alpha` (default `alpha = 0.10`) on a local window, using
the two-segment Gaussian profile log-likelihood ratio
`D(tau) = 2[l(tau_hat) - l(tau)]` as the statistic.

| Method | Idea | Caveat |
|---|---|---|
| **Bayesian HPD** | Smallest set with posterior mass `1 - alpha` under a conjugate Normal-Inverse-Gamma single-change posterior. | Efficient when the independent-Gaussian segment model holds; the credible level does not imply frequentist coverage under dependence or misspecification. |
| **Raw MCP** | Per-candidate conformal rank p-values on each segment, tested for uniformity with a KS statistic, then test inversion. | Assumes exchangeable segments, so the nominal level is only approximate under serial dependence. The set can come back empty. |
| **Block bootstrap** | One mildly conservative cutoff for `D(tau)`, calibrated by a circular block bootstrap under the model fitted at `tau_hat`. | Cheaper, but anchored at the argmax: it does not test each candidate separately. |
| **Candidate-wise block permutation** | For every candidate, permute contiguous blocks (length set by the window's lag-1 autocorrelation) within its left and right segments; `B = 199` permutations give a p-value per candidate. | Finite-sample valid under within-segment block exchangeability; an approximation under general short-range dependence. Always contains `tau_hat`, since `D(tau_hat) = 0`. |
