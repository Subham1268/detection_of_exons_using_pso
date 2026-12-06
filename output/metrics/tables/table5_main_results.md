**Table 5. Exon-CNN-PSO performance (mean ± SD; CV over 5 folds, test over 5 training seeds)**

| Metric      | Development 5-fold gene-grouped CV   | Held-out test genes, threshold 0.5   | Held-out test genes, validation threshold (0.10–0.44)   |
|:------------|:-------------------------------------|:-------------------------------------|:--------------------------------------------------------|
| AUROC       | 0.927 ± 0.018                        | 0.933 ± 0.004                        | 0.933 ± 0.004                                           |
| AUPRC       | 0.776 ± 0.044                        | 0.794 ± 0.009                        | 0.794 ± 0.009                                           |
| Accuracy    | 0.906 ± 0.013                        | 0.909 ± 0.009                        | 0.911 ± 0.006                                           |
| Precision   | 0.788 ± 0.105                        | 0.872 ± 0.052                        | 0.728 ± 0.039                                           |
| Recall      | 0.596 ± 0.143                        | 0.504 ± 0.111                        | 0.692 ± 0.027                                           |
| Specificity | 0.964 ± 0.036                        | 0.985 ± 0.010                        | 0.951 ± 0.011                                           |
| F1          | 0.661 ± 0.052                        | 0.630 ± 0.074                        | 0.708 ± 0.009                                           |
| MCC         | 0.628 ± 0.045                        | 0.617 ± 0.050                        | 0.657 ± 0.013                                           |

The development CV is the data on which the architecture was selected, so it is optimistic; the held-out test genes were used once, after all choices were fixed.
