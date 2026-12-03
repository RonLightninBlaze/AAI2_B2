# Final results interpretation (v1)

**Scope:** production

This report answers four computational questions: known-population classification reliability,
whether MSP ranks model errors, whether the same score separates the shifted population,
and whether calibration changes after temperature scaling. It makes no medical or mechanistic
claim. Undefined metrics are retained as `NA` with reasons in `metrics_per_seed_v1.csv`.

## Classification

Per-seed classification metrics were computed separately on `id_test` and `shift_test`, with ASD
as the positive diagnostic class. Use the complete per-seed table below; aggregate values are the
mean and sample SD of per-seed point estimates, not a pooled participant sample.

```text
 seed                                   checkpoint_id      split   n  n_td  n_asd  balanced_accuracy  roc_auc  macro_f1  sensitivity  specificity undefined_reason
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736    id_test  77    43     34                0.5 0.526676  0.358333            0            1
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736 shift_test 219   114    105                0.5 0.486299  0.342342            0            1
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48    id_test  77    43     34                0.5 0.538988  0.358333            0            1
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48 shift_test 219   114    105                0.5 0.481287  0.342342            0            1
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8    id_test  77    43     34                0.5  0.53762  0.358333            0            1
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8 shift_test 219   114    105                0.5 0.480702  0.342342            0            1
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b    id_test  77    43     34           0.497606 0.509576  0.418303    0.0882353     0.906977
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b shift_test 219   114    105           0.449373      0.5  0.405548     0.161905     0.736842
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072    id_test  77    43     34                0.5 0.529412  0.358333            0            1
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072 shift_test 219   114    105                0.5  0.49056  0.342342            0            1
```

```text
      analysis            metric      split  n_seeds  n_defined_seeds  seed_mean   seed_std undefined_reason
classification balanced_accuracy    id_test        5                5   0.499521 0.00107062
classification balanced_accuracy shift_test        5                5   0.489875  0.0226409
classification          macro_f1    id_test        5                5   0.370327  0.0268195
classification          macro_f1 shift_test        5                5   0.354984  0.0282666
classification           roc_auc    id_test        5                5   0.528454  0.0117838
classification           roc_auc shift_test        5                5   0.487769  0.0079296
classification       sensitivity    id_test        5                5  0.0176471    0.03946
classification       sensitivity shift_test        5                5   0.032381   0.072406
classification       specificity    id_test        5                5   0.981395  0.0416013
classification       specificity shift_test        5                5   0.947368   0.117688
```

## Error detection and selective classification

Positive cases are incorrect predictions and the ranking score is `1 - MSP`. Error detection on
`id_test` is primary; `shift_test` is a separate secondary diagnostic. Risk-coverage curves rank
raw MSP at T=1 and do not select an operating point.

```text
 seed                                   checkpoint_id      split   n  n_incorrect  error_rate  error_auroc  error_aupr  correct_msp_mean  incorrect_msp_mean undefined_reason
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736    id_test  77           34    0.441558     0.526676    0.457113          0.547918            0.545959
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736 shift_test 219          105    0.479452     0.486299    0.452376          0.541142            0.539643
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48    id_test  77           34    0.441558     0.538988    0.468213          0.549714            0.547848
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48 shift_test 219          105    0.479452     0.481287    0.449251          0.543744            0.542991
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8    id_test  77           34    0.441558      0.53762    0.465988          0.549684            0.547395
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8 shift_test 219          105    0.479452     0.480702    0.448144          0.542137            0.541062
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b    id_test  77           35    0.454545      0.52381     0.47212          0.561534            0.559126
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b shift_test 219          118    0.538813     0.584578    0.621695          0.558639            0.547389
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072    id_test  77           34    0.441558     0.529412    0.460585          0.561877            0.559538
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072 shift_test 219          105    0.479452      0.49056    0.453402          0.554262             0.55214
```

```text
 seed                                   checkpoint_id      split   n  n_incorrect  full_coverage_risk  aurc_discrete
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736    id_test  77           34            0.441558       0.426212
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736 shift_test 219          105            0.479452       0.455608
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48    id_test  77           34            0.441558       0.424802
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48 shift_test 219          105            0.479452       0.458342
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8    id_test  77           34            0.441558       0.424411
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8 shift_test 219          105            0.479452       0.457396
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b    id_test  77           35            0.454545       0.437367
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b shift_test 219          118            0.538813       0.454157
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072    id_test  77           34            0.441558       0.428368
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072 shift_test 219          105            0.479452       0.453137
```

```text
analysis      metric      split  n_seeds  n_defined_seeds  seed_mean   seed_std undefined_reason
   error  error_aupr    id_test        5                5   0.464804  0.0059895
   error  error_aupr shift_test        5                5   0.484974  0.0764602
   error error_auroc    id_test        5                5   0.531301 0.00670998
   error error_auroc shift_test        5                5   0.504685  0.0448418
```

## Shifted-population detection

`id_test` is negative and the `shift_test` population is positive; score is `1 - MSP`.
The shifted participants keep the same two diagnostic classes. The TD-only and ASD-only rows
expose class-composition effects rather than defining a new detector.

```text
 seed                                   checkpoint_id diagnostic_group  n_id  n_shift  shift_prevalence  shift_auroc  shift_aupr  id_msp_mean  shift_msp_mean undefined_reason
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736          overall    77      219          0.739865     0.578663    0.798514     0.547053        0.540423
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736               TD    43      114          0.726115     0.588943    0.798827     0.547918        0.541142
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736              ASD    34      105          0.755396     0.563585    0.801834     0.545959        0.539643
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48          overall    77      219          0.739865      0.58661    0.793453      0.54889        0.543383
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48               TD    43      114          0.726115     0.598327     0.78954     0.549714        0.543744
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48              ASD    34      105          0.755396     0.566106    0.807229     0.547848        0.542991
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8          overall    77      219          0.739865     0.583941    0.792288     0.548673        0.541622
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8               TD    43      114          0.726115     0.593839    0.787621     0.549684        0.542137
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8              ASD    34      105          0.755396     0.566387    0.805521     0.547395        0.541062
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b          overall    77      219          0.739865     0.562771    0.768016     0.560439        0.552577
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b               TD    43      114          0.726115     0.551408    0.772559     0.560809        0.554616
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b              ASD    34      105          0.755396     0.572549    0.780904     0.559972        0.550364
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072          overall    77      219          0.739865     0.579019    0.800971     0.560844        0.553245
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072               TD    43      114          0.726115     0.586699    0.798982     0.561877        0.554262
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072              ASD    34      105          0.755396     0.566947     0.80702     0.559538         0.55214
```

```text
analysis      metric              split subgroup  n_seeds  n_defined_seeds  seed_mean   seed_std undefined_reason
   shift  shift_aupr id_test+shift_test      ASD        5                5   0.800502  0.0111667
   shift  shift_aupr id_test+shift_test       TD        5                5   0.789506    0.01081
   shift  shift_aupr id_test+shift_test  overall        5                5   0.790648  0.0131454
   shift shift_auroc id_test+shift_test      ASD        5                5   0.567115  0.0033001
   shift shift_auroc id_test+shift_test       TD        5                5   0.583843  0.0186812
   shift shift_auroc id_test+shift_test  overall        5                5   0.578201 0.00925524
```

## Calibration and temperature scaling

One positive scalar T was fitted per model seed on calibration logits only. NLL, binary Brier,
and five-bin confidence ECE were then evaluated before and after scaling on `id_test` and
`shift_test` separately. Calibration-fit NLL is an optimization diagnostic, not held-out evidence.

```text
 seed                                   checkpoint_id  temperature  calibration_nll_before  calibration_nll_after fit_warning
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736     0.391865                0.676263               0.666599
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48     0.456411                0.678027               0.671796
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8     0.404346                0.675222               0.665619
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b     0.476264                0.667154               0.657679
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072     0.539408                0.674724                0.66988
```

```text
 seed                                   checkpoint_id      split   n  temperature  nll_before  nll_after  brier_binary_before  brier_binary_after  ece_before  ece_after fit_warning
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736    id_test  77     0.391865    0.686066   0.697667             0.246461             0.25144   0.0665357  0.0807417
   23 ConnectivityCNN_v1_seed23_epoch016_a2bbc3f7d736 shift_test 219     0.391865    0.692878    0.71023             0.249888            0.258234   0.0830217   0.113474
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48    id_test  77     0.456411    0.685446   0.690671             0.246158             0.24855   0.0812916  0.0648349
   37 ConnectivityCNN_v1_seed37_epoch011_8a154720eb48 shift_test 219     0.456411    0.693369   0.705397             0.250121            0.255989   0.0846483   0.109333
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8    id_test  77     0.404346    0.685666   0.696571             0.246262            0.250995   0.0661809  0.0811781
   41 ConnectivityCNN_v1_seed41_epoch029_b213b87476f8 shift_test 219     0.404346    0.693464   0.711215             0.250177            0.258703   0.0922477   0.131539
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b    id_test  77     0.476264    0.689796   0.708661              0.24831            0.256718   0.0528361   0.080687
   42 ConnectivityCNN_v1_seed42_epoch041_7ab108e7086b shift_test 219     0.476264    0.698107     0.7217             0.252505            0.263771   0.0944362   0.145858
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072    id_test  77     0.539408    0.685972   0.694393             0.246397            0.250097   0.0534049   0.072397
   53 ConnectivityCNN_v1_seed53_epoch015_f49b7b2bb072 shift_test 219     0.539408     0.69403   0.706395             0.250469             0.25645   0.0844673   0.106605
```

```text
   analysis       metric      split        stage  n_seeds  n_defined_seeds  seed_mean    seed_std undefined_reason
calibration brier_binary    id_test   calibrated        5                5    0.25156  0.00308784
calibration brier_binary    id_test uncalibrated        5                5   0.246717 0.000897947
calibration brier_binary shift_test   calibrated        5                5   0.258629  0.00309498
calibration brier_binary shift_test uncalibrated        5                5   0.250632  0.00106747
calibration          ece    id_test   calibrated        5                5  0.0759678   0.0072267
calibration          ece    id_test uncalibrated        5                5  0.0640499   0.0116947
calibration          ece shift_test   calibrated        5                5   0.121362    0.016795
calibration          ece shift_test uncalibrated        5                5  0.0877642  0.00518864
calibration          nll    id_test   calibrated        5                5   0.697593  0.00673995
calibration          nll    id_test uncalibrated        5                5   0.686589  0.00180966
calibration          nll shift_test   calibrated        5                5   0.710987  0.00647558
calibration          nll shift_test uncalibrated        5                5   0.694369  0.00212877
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
      analysis                  metric              split diagnostic_group  n_seeds  seed_mean    seed_std undefined_reason
   calibration            brier_binary            id_test          overall        5   0.246717 0.000897947
   calibration            brier_binary         shift_test          overall        5   0.250632  0.00106747
   calibration calibrated_brier_binary            id_test          overall        5    0.25156  0.00308784
   calibration calibrated_brier_binary         shift_test          overall        5   0.258629  0.00309498
   calibration          calibrated_ece            id_test          overall        5  0.0759678   0.0072267
   calibration          calibrated_ece         shift_test          overall        5   0.121362    0.016795
   calibration          calibrated_nll            id_test          overall        5   0.697593  0.00673995
   calibration          calibrated_nll         shift_test          overall        5   0.710987  0.00647558
   calibration                     ece            id_test          overall        5  0.0640499   0.0116947
   calibration                     ece         shift_test          overall        5  0.0877642  0.00518864
   calibration                     nll            id_test          overall        5   0.686589  0.00180966
   calibration                     nll         shift_test          overall        5   0.694369  0.00212877
classification       balanced_accuracy            id_test          overall        5   0.499521  0.00107062
classification       balanced_accuracy         shift_test          overall        5   0.489875   0.0226409
classification                 roc_auc            id_test          overall        5   0.528454   0.0117838
classification                 roc_auc         shift_test          overall        5   0.487769   0.0079296
         error              error_aupr            id_test          overall        5   0.464804   0.0059895
         error              error_aupr         shift_test          overall        5   0.484974   0.0764602
         error             error_auroc            id_test          overall        5   0.531301  0.00670998
         error             error_auroc         shift_test          overall        5   0.504685   0.0448418
     selective           aurc_discrete            id_test          overall        5   0.428232  0.00533644
     selective           aurc_discrete         shift_test          overall        5   0.455728  0.00216845
     selective      full_coverage_risk            id_test          overall        5   0.444156  0.00580797
     selective      full_coverage_risk         shift_test          overall        5   0.491324   0.0265469
         shift              shift_aupr id_test+shift_test          overall        5   0.790648   0.0131454
         shift             shift_auroc id_test+shift_test              ASD        5   0.567115   0.0033001
         shift             shift_auroc id_test+shift_test               TD        5   0.583843   0.0186812
         shift             shift_auroc id_test+shift_test          overall        5   0.578201  0.00925524
```

## Limitations

The study measures robustness of functional-connectivity classification under a predeclared
population or site shift. It does not establish an ASD diagnostic biomarker, clinical
uncertainty, or a neural mechanism. Results can be driven by sample size, class imbalance,
age/diagnosis confounding, site and scanner differences, motion, preprocessing, and imperfect
classifier accuracy. Weak or unstable results remain valid findings; no seed, participant, shift,
or score definition was changed to improve the reported numbers.
