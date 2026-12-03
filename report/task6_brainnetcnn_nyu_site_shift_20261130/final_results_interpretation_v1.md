# Final results interpretation (v1)

**Scope:** exploratory

**Result scope warning:** these are exploratory results from a NONFINAL ABIDE release; formal Task 4 acceptance is pending, so present them as exploratory rather than confirmatory production results.

This report answers four computational questions: known-population classification reliability,
whether MSP ranks model errors, whether the same score separates the shifted population,
and whether calibration changes after temperature scaling. It makes no medical or mechanistic
claim. Undefined metrics are retained as `NA` with reasons in `metrics_per_seed_v1.csv`.

## Classification

Per-seed classification metrics were computed separately on `id_test` and `shift_test`, with ASD
as the positive diagnostic class. Use the complete per-seed table below; aggregate values are the
mean and sample SD of per-seed point estimates, not a pooled participant sample.

```text
 seed                                     checkpoint_id      split   n  n_td  n_asd  balanced_accuracy  roc_auc  macro_f1  sensitivity  specificity undefined_reason
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358    id_test  89    47     42           0.571682  0.64539  0.571682     0.547619     0.595745
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358 shift_test 155    88     67           0.645098 0.689111  0.645098     0.597015     0.693182
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085    id_test  89    47     42           0.548379 0.566363  0.527434     0.309524     0.787234
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085 shift_test 155    88     67           0.618725 0.682497  0.602391     0.328358     0.909091
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd    id_test  89    47     42           0.595491  0.60233  0.595046     0.595238     0.595745
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd shift_test 155    88     67            0.64442  0.71133  0.637971     0.686567     0.602273
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c    id_test  89    47     42           0.645643 0.643364  0.639311     0.738095     0.553191
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c shift_test 155    88     67           0.637636 0.734566  0.637866      0.58209     0.693182
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961    id_test  89    47     42           0.673759 0.721378  0.673498     0.666667     0.680851
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961 shift_test 155    88     67           0.575136 0.619742  0.572038      0.58209     0.568182
```

```text
      analysis            metric      split  n_seeds  n_defined_seeds  seed_mean  seed_std undefined_reason
classification balanced_accuracy    id_test        5                5   0.606991 0.0518804
classification balanced_accuracy shift_test        5                5   0.624203 0.0294253
classification          macro_f1    id_test        5                5   0.601394 0.0570743
classification          macro_f1 shift_test        5                5   0.619073 0.0311376
classification           roc_auc    id_test        5                5   0.635765 0.0579105
classification           roc_auc shift_test        5                5   0.687449 0.0430168
classification       sensitivity    id_test        5                5   0.571429   0.16323
classification       sensitivity shift_test        5                5   0.555224  0.134079
classification       specificity    id_test        5                5   0.642553 0.0932294
classification       specificity shift_test        5                5   0.693182  0.132765
```

## Error detection and selective classification

Positive cases are incorrect predictions and the ranking score is `1 - MSP`. Error detection on
`id_test` is primary; `shift_test` is a separate secondary diagnostic. Risk-coverage curves rank
raw MSP at T=1 and do not select an operating point.

```text
 seed                                     checkpoint_id      split   n  n_incorrect  error_rate  error_auroc  error_aupr  correct_msp_mean  incorrect_msp_mean undefined_reason
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358    id_test  89           38    0.426966     0.647059    0.578932          0.702051            0.650356
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358 shift_test 155           54    0.348387     0.596626    0.384388          0.714098            0.669775
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085    id_test  89           39    0.438202     0.522051    0.450164          0.583933            0.577329
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085 shift_test 155           53    0.341935     0.561968    0.378197          0.601377            0.580861
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd    id_test  89           36    0.404494     0.521488    0.405905          0.568193            0.563323
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd shift_test 155           56     0.36129     0.659632    0.490108           0.57111            0.541431
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c    id_test  89           32    0.359551     0.474781    0.361911          0.719032            0.733033
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c shift_test 155           55    0.354839     0.706909    0.582804          0.749149            0.658685
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961    id_test  89           29    0.325843     0.617816    0.461303          0.645976            0.614648
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961 shift_test 155           66    0.425806     0.589207    0.467491          0.636855            0.608705
```

```text
 seed                                     checkpoint_id      split   n  n_incorrect  full_coverage_risk  aurc_discrete
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358    id_test  89           38            0.426966       0.341567
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358 shift_test 155           54            0.348387       0.244926
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085    id_test  89           39            0.438202       0.407839
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085 shift_test 155           53            0.341935       0.277966
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd    id_test  89           36            0.404494       0.377353
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd shift_test 155           56             0.36129       0.243043
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c    id_test  89           32            0.359551       0.387858
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c shift_test 155           55            0.354839       0.210213
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961    id_test  89           29            0.325843       0.271163
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961 shift_test 155           66            0.425806       0.346148
```

```text
analysis      metric      split  n_seeds  n_defined_seeds  seed_mean  seed_std undefined_reason
   error  error_aupr    id_test        5                5   0.451643 0.0813046
   error  error_aupr shift_test        5                5   0.460598 0.0843363
   error error_auroc    id_test        5                5   0.556639 0.0725449
   error error_auroc shift_test        5                5   0.622868 0.0590445
```

## Shifted-population detection

`id_test` is negative and the `shift_test` population is positive; score is `1 - MSP`.
The shifted participants keep the same two diagnostic classes. The TD-only and ASD-only rows
expose class-composition effects rather than defining a new detector.

```text
 seed                                     checkpoint_id diagnostic_group  n_id  n_shift  shift_prevalence  shift_auroc  shift_aupr  id_msp_mean  shift_msp_mean undefined_reason
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358          overall    89      155          0.635246     0.456832    0.615449     0.679979        0.698657
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358               TD    47       88          0.651852     0.416344    0.610324     0.680859        0.720418
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358              ASD    42       67          0.614679      0.51919    0.647369     0.678994        0.670075
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085          overall    89      155          0.635246     0.459877    0.642756     0.581039        0.594362
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085               TD    47       88          0.651852     0.404497    0.614417     0.585236        0.611812
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085              ASD    42       67          0.614679     0.536958    0.701711     0.576343        0.571442
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd          overall    89      155          0.635246     0.559841    0.701538     0.566223        0.560387
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd               TD    47       88          0.651852     0.536509    0.696642     0.568561        0.569292
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd              ASD    42       67          0.614679     0.590618    0.714616     0.563607        0.548691
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c          overall    89      155          0.635246     0.512287    0.683994     0.724066        0.717049
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c               TD    47       88          0.651852     0.431335    0.639964     0.710523        0.734092
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c              ASD    42       67          0.614679     0.603056    0.738601     0.739221        0.694663
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961          overall    89      155          0.635246     0.531134    0.662087     0.635768        0.624868
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961               TD    47       88          0.651852     0.552466    0.683823     0.641741         0.62446
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961              ASD    42       67          0.614679     0.502488    0.643449     0.629085        0.625404
```

```text
analysis      metric              split subgroup  n_seeds  n_defined_seeds  seed_mean  seed_std undefined_reason
   shift  shift_aupr id_test+shift_test      ASD        5                5   0.689149 0.0420887
   shift  shift_aupr id_test+shift_test       TD        5                5   0.649034 0.0395472
   shift  shift_aupr id_test+shift_test  overall        5                5   0.661165 0.0338407
   shift shift_auroc id_test+shift_test      ASD        5                5   0.550462 0.0442734
   shift shift_auroc id_test+shift_test       TD        5                5    0.46823 0.0704858
   shift shift_auroc id_test+shift_test  overall        5                5   0.503994 0.0449855
```

## Calibration and temperature scaling

One positive scalar T was fitted per model seed on calibration logits only. NLL, binary Brier,
and five-bin confidence ECE were then evaluated before and after scaling on `id_test` and
`shift_test` separately. Calibration-fit NLL is an optimization diagnostic, not held-out evidence.

```text
 seed                                     checkpoint_id  temperature  calibration_nll_before  calibration_nll_after fit_warning
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358      1.47162                0.652993               0.644998
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085     0.420065                0.623761               0.595203
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd     0.303783                0.635435               0.595067
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c      2.20939                0.700338                0.65884
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961     0.784992                0.614678               0.611589
```

```text
 seed                                     checkpoint_id      split   n  temperature  nll_before  nll_after  brier_binary_before  brier_binary_after  ece_before  ece_after fit_warning
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358    id_test  89      1.47162    0.695307   0.671538             0.243673            0.237387    0.106946  0.0679841
   42 BrainNetCNN_small_v1_seed42_epoch018_e620d3bf1358 shift_test 155      1.47162    0.631962   0.623504             0.223089             0.21864   0.0859036  0.0556248
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085    id_test  89     0.420065    0.689092   0.745346             0.247224            0.264321   0.0569202   0.138007
   43 BrainNetCNN_small_v1_seed43_epoch016_257ef2c0d085 shift_test 155     0.420065    0.641607   0.654768             0.225462            0.229201   0.0687585  0.0867479
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd    id_test  89     0.303783    0.676375   0.727267             0.241728            0.258375   0.0887333   0.165982
   44 BrainNetCNN_small_v1_seed44_epoch013_643f0bc991fd shift_test 155     0.303783    0.644216   0.617254             0.226314             0.21449    0.107625  0.0527914
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c    id_test  89      2.20939    0.738392   0.673749             0.256966             0.23949    0.170893  0.0934825
   45 BrainNetCNN_small_v1_seed45_epoch018_4da9ea5b928c shift_test 155      2.20939    0.601657   0.612431             0.208323            0.211488   0.0787497   0.103538
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961    id_test  89     0.784992    0.627028   0.627876             0.215888            0.214291   0.0691373  0.0674759
   46 BrainNetCNN_small_v1_seed46_epoch013_00c04ba50961 shift_test 155     0.784992     0.67485   0.686107             0.240871            0.245202   0.0562632  0.0794127
```

```text
   analysis       metric      split        stage  n_seeds  n_defined_seeds  seed_mean  seed_std undefined_reason
calibration brier_binary    id_test   calibrated        5                5   0.242773 0.0197404
calibration brier_binary    id_test uncalibrated        5                5   0.241096 0.0152636
calibration brier_binary shift_test   calibrated        5                5   0.223804 0.0137125
calibration brier_binary shift_test uncalibrated        5                5   0.224812 0.0115696
calibration          ece    id_test   calibrated        5                5   0.106586 0.0438934
calibration          ece    id_test uncalibrated        5                5  0.0985258 0.0447172
calibration          ece shift_test   calibrated        5                5  0.0756229 0.0214393
calibration          ece shift_test uncalibrated        5                5  0.0794599 0.0192865
calibration          nll    id_test   calibrated        5                5   0.689155 0.0472037
calibration          nll    id_test uncalibrated        5                5   0.685239 0.0400268
calibration          nll shift_test   calibrated        5                5   0.638813 0.0311708
calibration          nll shift_test uncalibrated        5                5   0.638859 0.0262827
```

For a fixed binary model and positive T, MSP is monotone in the absolute logit margin, so
rank-based error and shift AUROC/AP must not be described as improved by temperature scaling. The
per-seed checks are in `temperature_invariance_v1.csv`.

## Uncertainty across seeds and participants

Seed SD reflects training-run variability. Participant bootstrap intervals in
`participant_bootstrap_v1.csv` reflect finite-cohort sampling variability for one fixed model and
one evaluated cohort. They do not include temperature-estimation uncertainty, checkpoint
selection uncertainty, training randomness, or site/age population uncertainty.

```text
      analysis                  metric              split diagnostic_group  n_seeds  seed_mean  seed_std undefined_reason
   calibration            brier_binary            id_test          overall        5   0.241096 0.0152636
   calibration            brier_binary         shift_test          overall        5   0.224812 0.0115696
   calibration calibrated_brier_binary            id_test          overall        5   0.242773 0.0197404
   calibration calibrated_brier_binary         shift_test          overall        5   0.223804 0.0137125
   calibration          calibrated_ece            id_test          overall        5   0.106586 0.0438934
   calibration          calibrated_ece         shift_test          overall        5  0.0756229 0.0214393
   calibration          calibrated_nll            id_test          overall        5   0.689155 0.0472037
   calibration          calibrated_nll         shift_test          overall        5   0.638813 0.0311708
   calibration                     ece            id_test          overall        5  0.0985258 0.0447172
   calibration                     ece         shift_test          overall        5  0.0794599 0.0192865
   calibration                     nll            id_test          overall        5   0.685239 0.0400268
   calibration                     nll         shift_test          overall        5   0.638859 0.0262827
classification       balanced_accuracy            id_test          overall        5   0.606991 0.0518804
classification       balanced_accuracy         shift_test          overall        5   0.624203 0.0294253
classification                 roc_auc            id_test          overall        5   0.635765 0.0579105
classification                 roc_auc         shift_test          overall        5   0.687449 0.0430168
         error              error_aupr            id_test          overall        5   0.451643 0.0813046
         error              error_aupr         shift_test          overall        5   0.460598 0.0843363
         error             error_auroc            id_test          overall        5   0.556639 0.0725449
         error             error_auroc         shift_test          overall        5   0.622868 0.0590445
     selective           aurc_discrete            id_test          overall        5   0.357156  0.053752
     selective           aurc_discrete         shift_test          overall        5   0.264459 0.0515712
     selective      full_coverage_risk            id_test          overall        5   0.391011 0.0472712
     selective      full_coverage_risk         shift_test          overall        5   0.366452 0.0339553
         shift              shift_aupr id_test+shift_test          overall        5   0.661165 0.0338407
         shift             shift_auroc id_test+shift_test              ASD        5   0.550462 0.0442734
         shift             shift_auroc id_test+shift_test               TD        5    0.46823 0.0704858
         shift             shift_auroc id_test+shift_test          overall        5   0.503994 0.0449855
```

## Limitations

The study measures robustness of functional-connectivity classification under a predeclared
population or site shift. It does not establish an ASD diagnostic biomarker, clinical
uncertainty, or a neural mechanism. Results can be driven by sample size, class imbalance,
age/diagnosis confounding, site and scanner differences, motion, preprocessing, and imperfect
classifier accuracy. Weak or unstable results remain valid findings; no seed, participant, shift,
or score definition was changed to improve the reported numbers.
