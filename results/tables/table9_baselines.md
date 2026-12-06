**Table 9. Comparison with k-mer baselines under identical gene-level splits**

| Model                       | Features   | CV AUPRC      | CV F1         | Test AUROC    | Test AUPRC    | Test F1       | Test MCC      |
|:----------------------------|:-----------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| kmer1-6_logistic_regression | 5460       | 0.556 ± 0.038 | 0.541 ± 0.033 | 0.856         | 0.585         | 0.564         | 0.477         |
| kmer1-4_gradient_boosting   | 340        | 0.717 ± 0.035 | 0.650 ± 0.022 | 0.910         | 0.738         | 0.660         | 0.599         |
| Exon-CNN-PSO                | –          | 0.776 ± 0.044 | 0.661 ± 0.052 | 0.933 ± 0.004 | 0.794 ± 0.009 | 0.630 ± 0.074 | 0.617 ± 0.050 |
