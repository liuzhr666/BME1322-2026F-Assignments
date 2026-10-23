# Diagnostics (official test set)

These numbers explain model behaviour; no threshold, alpha, or edge was chosen from them.

NB joint probability without logs: median for the best class 10^-72.5; minimum over all classes 10^-462.2; smallest normal double 10^-307.7.

| Model | Errors | Errors with confidence > 0.99 | Median confidence on errors |
| --- | ---: | ---: | ---: |
| naive_bayes | 1567 | 66.7% | 0.9997 |
| bayes_net | 2187 | 1.6% | 0.6287 |
