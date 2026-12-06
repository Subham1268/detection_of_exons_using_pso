**Table 3. Architecture search on development genes; test genes evaluated once (mean ± SD over 5 seeds)**

| Model                   |   Candidates trained | Best inner-validation AUPRC   | Test AUROC    | Test AUPRC    | Test F1       | Test MCC      |
|:------------------------|---------------------:|:------------------------------|:--------------|:--------------|:--------------|:--------------|
| Default CNN (no search) |                    0 | –                             | 0.905 ± 0.003 | 0.726 ± 0.009 | 0.517 ± 0.174 | 0.523 ± 0.110 |
| Random search CNN       |                   64 | 0.830                         | 0.933 ± 0.009 | 0.800 ± 0.018 | 0.654 ± 0.114 | 0.627 ± 0.074 |
| PSO CNN                 |                   64 | 0.827                         | 0.933 ± 0.004 | 0.794 ± 0.009 | 0.630 ± 0.074 | 0.617 ± 0.050 |
