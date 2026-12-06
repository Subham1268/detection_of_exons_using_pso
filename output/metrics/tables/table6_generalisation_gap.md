**Table 6. Training–validation gap, gene-grouped 5-fold CV on development genes (PSO architecture)**

| Training regime                                                                     | Train AUPRC   | Validation AUPRC   |   Gap | Train F1      | Validation F1   |   Gap (F1) |   Mean epochs |
|:------------------------------------------------------------------------------------|:--------------|:-------------------|------:|:--------------|:----------------|-----------:|--------------:|
| Original regime (50 epochs, no early stopping, no L2, batch 32)                     | 1.000 ± 0.000 | 0.749 ± 0.038      | 0.251 | 0.998 ± 0.001 | 0.684 ± 0.032   |      0.313 |            50 |
| Revised regime (early stopping on separate training-fold genes, L2 1e-4, batch 128) | 0.886 ± 0.045 | 0.776 ± 0.044      | 0.11  | 0.761 ± 0.057 | 0.661 ± 0.052   |      0.099 |            14 |

Training metrics are computed on each fold's real fitting windows (synthetic SMOTE windows excluded). In the revised regime the stopping epoch is chosen on genes split off the training fold; the validation fold is used only for scoring.
