# Final results interpretation (v1)

**Scope:** production

This report answers four computational questions: known-population classification reliability,
whether MSP ranks model errors, whether the same score separates the accepted shifted population,
and whether calibration changes after temperature scaling. It makes no medical or mechanistic
claim. Undefined metrics are retained as `NA` with reasons in `metrics_per_seed_v1.csv`.

## Classification

Per-seed classification metrics were computed separately on `id_test` and `shift_test`, with ASD
as the positive diagnostic class. Use the complete per-seed table below; aggregate values are the
mean and sample SD of per-seed point estimates, not a pooled participant sample.

```text
 seed                                     checkpoint_id      split   n  n_td  n_asd  balanced_accuracy  roc_auc  macro_f1  sensitivity  specificity  undefined_reason
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333    id_test  79    43     36           0.566537 0.642119  0.559405     0.388889     0.744186                NA
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333 shift_test 222   116    106           0.558312 0.596617  0.555478      0.45283     0.663793                NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b    id_test  79    43     36           0.677326 0.728682  0.670833         0.75     0.604651                NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b shift_test 222   116    106           0.538061 0.592469  0.502805     0.783019     0.293103                NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991    id_test  79    43     36           0.686693 0.687984  0.683341     0.722222     0.651163                NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991 shift_test 222   116    106            0.55636 0.595397  0.542268     0.707547     0.405172                NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff    id_test  79    43     36           0.622093 0.655039  0.621009          0.5     0.744186                NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff shift_test 222   116    106           0.566932 0.621666  0.563562      0.45283     0.681034                NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1    id_test  79    43     36           0.629199 0.656977   0.62381     0.444444     0.813953                NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1 shift_test 222   116    106           0.547251 0.612069  0.539853     0.396226     0.698276                NA
```

```text
      analysis            metric      split  n_seeds  n_defined_seeds  seed_mean  seed_std undefined_reason
classification balanced_accuracy    id_test        5                5    0.63637 0.0483259
classification balanced_accuracy shift_test        5                5   0.553383 0.0110578
classification          macro_f1    id_test        5                5    0.63168 0.0489932
classification          macro_f1 shift_test        5                5   0.540793 0.0233464
classification           roc_auc    id_test        5                5    0.67416 0.0348257
classification           roc_auc shift_test        5                5   0.603643 0.0126297
classification       sensitivity    id_test        5                5   0.561111  0.164804
classification       sensitivity shift_test        5                5   0.558491  0.174133
classification       specificity    id_test        5                5   0.711628 0.0832025
classification       specificity shift_test        5                5   0.548276  0.186454
```

## Error detection and selective classification

Positive cases are incorrect predictions and the ranking score is `1 - MSP`. Error detection on
`id_test` is primary; `shift_test` is a separate secondary diagnostic. Risk-coverage curves rank
raw MSP at T=1 and do not select an operating point.

```text
 seed                                     checkpoint_id      split   n  n_incorrect  error_rate  error_auroc  error_aupr  correct_msp_mean  incorrect_msp_mean  undefined_reason
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333    id_test  79           33    0.417722     0.615283    0.548607           0.65229            0.609062                NA
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333 shift_test 222           97    0.436937     0.564289    0.479154          0.603446            0.584967                NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b    id_test  79           26    0.329114     0.616836    0.518918          0.594066             0.57175                NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b shift_test 222          105    0.472973     0.574929    0.509799          0.579159            0.565983                NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991    id_test  79           25    0.316456     0.504444      0.3279          0.672833            0.672053                NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991 shift_test 222          100     0.45045     0.581721    0.531603           0.64296            0.619796                NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff    id_test  79           29    0.367089     0.584828    0.498095          0.781926            0.740618                NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff shift_test 222           95    0.427928     0.601492    0.506756          0.761052            0.716345                NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1    id_test  79           28     0.35443     0.520308    0.385611          0.738737             0.72756                NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1 shift_test 222           99    0.445946     0.598752    0.527584          0.699422            0.659726                NA
```

```text
 seed                                     checkpoint_id      split   n  n_incorrect  full_coverage_risk  aurc_discrete
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333    id_test  79           33            0.417722       0.323805
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333 shift_test 222           97            0.436937        0.38429
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b    id_test  79           26            0.329114       0.262863
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b shift_test 222          105            0.472973       0.406904
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991    id_test  79           25            0.316456       0.316428
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991 shift_test 222          100             0.45045       0.393804
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff    id_test  79           29            0.367089       0.339728
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff shift_test 222           95            0.427928       0.378089
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1    id_test  79           28             0.35443       0.339523
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1 shift_test 222           99            0.445946       0.378187
```

```text
analysis      metric      split  n_seeds  n_defined_seeds  seed_mean  seed_std undefined_reason
   error  error_aupr    id_test        5                5   0.455826 0.0944338
   error  error_aupr shift_test        5                5   0.510979 0.0208157
   error error_auroc    id_test        5                5    0.56834 0.0529553
   error error_auroc shift_test        5                5   0.584236  0.015806
```

## Shifted-population detection

`id_test` is negative and the accepted `shift_test` population is positive; score is `1 - MSP`.
The shifted participants keep the same two diagnostic classes. The TD-only and ASD-only rows
expose class-composition effects rather than defining a new detector.

```text
 seed                                     checkpoint_id diagnostic_group  n_id  n_shift  shift_prevalence  shift_auroc  shift_aupr  id_msp_mean  shift_msp_mean  undefined_reason
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333          overall    79      222          0.737542     0.613867    0.800822     0.634232        0.595372                NA
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333               TD    43      116           0.72956     0.627105    0.796358     0.656094        0.607708                NA
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333              ASD    36      106          0.746479     0.603512    0.812076      0.60812        0.581872                NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b          overall    79      222          0.737542     0.538944    0.737661     0.586721        0.572927                NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b               TD    43      116           0.72956     0.561147    0.756151     0.591005        0.568543                NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b              ASD    36      106          0.746479     0.512317    0.733895     0.581605        0.577724                NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991          overall    79      222          0.737542     0.620196    0.803127     0.672586        0.632526                NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991               TD    43      116           0.72956     0.570369    0.768726     0.659829        0.635113                NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991              ASD    36      106          0.746479     0.682128    0.852676     0.687824        0.629695                NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff          overall    79      222          0.737542     0.555936    0.781177     0.766762        0.741921                NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff               TD    43      116           0.72956      0.51263    0.746765     0.753458        0.749488                NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff              ASD    36      106          0.746479     0.613208    0.836467     0.782654        0.733639                NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1          overall    79      222          0.737542     0.608963    0.792182     0.734775         0.68172                NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1               TD    43      116           0.72956     0.613673    0.768045     0.759132        0.704735                NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1              ASD    36      106          0.746479     0.615304    0.837325     0.705683        0.656534                NA
```

```text
analysis      metric              split subgroup  n_seeds  n_defined_seeds  seed_mean  seed_std undefined_reason
   shift  shift_aupr id_test+shift_test      ASD        5                5   0.814488  0.047339
   shift  shift_aupr id_test+shift_test       TD        5                5   0.767209 0.0186607
   shift  shift_aupr id_test+shift_test  overall        5                5   0.782994 0.0267675
   shift shift_auroc id_test+shift_test      ASD        5                5   0.605294 0.0606512
   shift shift_auroc id_test+shift_test       TD        5                5   0.576985 0.0455362
   shift shift_auroc id_test+shift_test  overall        5                5   0.587581  0.037346
```

## Calibration and temperature scaling

One positive scalar T was fitted per model seed on calibration logits only. NLL, binary Brier,
and five-bin confidence ECE were then evaluated before and after scaling on `id_test` and
`shift_test` separately. Calibration-fit NLL is an optimization diagnostic, not held-out evidence.

```text
 seed                                     checkpoint_id  temperature  calibration_nll_before  calibration_nll_after  fit_warning
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333     0.924981                0.618099               0.617753           NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b     0.562469                0.635038               0.623612           NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991     0.969992                0.603282               0.603217           NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff      1.74481                0.621617               0.582239           NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1      1.56536                0.616808               0.597192           NA
```

```text
 seed                                     checkpoint_id      split   n  temperature  nll_before  nll_after  brier_binary_before  brier_binary_after  ece_before  ece_after  fit_warning
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333    id_test  79     0.924981    0.662271   0.664928             0.235015            0.236012    0.051954  0.0609556           NA
   42 BrainNetCNN_small_v1_seed42_epoch006_15ccc130d333 shift_test 222     0.924981    0.682433   0.684371             0.244315             0.24501   0.0455751  0.0508492           NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b    id_test  79     0.562469    0.637071   0.625586             0.222668            0.216558   0.0931086  0.0957758           NA
   43 BrainNetCNN_small_v1_seed43_epoch006_5e80a8e0da9b shift_test 222     0.562469    0.687932   0.705015             0.247352            0.254548   0.0689188  0.0974638           NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991    id_test  79     0.969992    0.646516   0.647714             0.225582            0.225889   0.0871614   0.087277           NA
   44 BrainNetCNN_small_v1_seed44_epoch008_a5cb0aa05991 shift_test 222     0.969992    0.694881   0.696548             0.249824            0.250479   0.0862079  0.0883335           NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff    id_test  79      1.74481    0.753668    0.66895              0.24884            0.233677    0.133851   0.106214           NA
   45 BrainNetCNN_small_v1_seed45_epoch011_65bd2aa58dff shift_test 222      1.74481    0.771699   0.690407             0.268746             0.24623    0.169849  0.0865128           NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1    id_test  79      1.56536    0.740947   0.678667             0.251661            0.238711    0.145525   0.105816           NA
   46 BrainNetCNN_small_v1_seed46_epoch009_35e38d1240e1 shift_test 222      1.56536    0.723641   0.686826             0.257929             0.24582    0.127666  0.0714365           NA
```

```text
   analysis       metric      split        stage  n_seeds  n_defined_seeds  seed_mean   seed_std undefined_reason
calibration brier_binary    id_test   calibrated        5                5   0.230169 0.00898618
calibration brier_binary    id_test uncalibrated        5                5   0.236753  0.0131773
calibration brier_binary shift_test   calibrated        5                5   0.248418  0.0040305
calibration brier_binary shift_test uncalibrated        5                5   0.253633 0.00984436
calibration          ece    id_test   calibrated        5                5  0.0912076   0.018642
calibration          ece    id_test uncalibrated        5                5    0.10232  0.0377895
calibration          ece shift_test   calibrated        5                5  0.0789192  0.0182627
calibration          ece shift_test uncalibrated        5                5  0.0996432  0.0494012
calibration          nll    id_test   calibrated        5                5   0.657169  0.0209047
calibration          nll    id_test uncalibrated        5                5   0.688095  0.0549823
calibration          nll shift_test   calibrated        5                5   0.692634 0.00830025
calibration          nll shift_test uncalibrated        5                5   0.712117  0.0368984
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
      analysis                  metric              split diagnostic_group  n_seeds  seed_mean   seed_std  undefined_reason
   calibration            brier_binary            id_test          overall        5   0.236753  0.0131773                NA
   calibration            brier_binary         shift_test          overall        5   0.253633 0.00984436                NA
   calibration calibrated_brier_binary            id_test          overall        5   0.230169 0.00898618                NA
   calibration calibrated_brier_binary         shift_test          overall        5   0.248418  0.0040305                NA
   calibration          calibrated_ece            id_test          overall        5  0.0912076   0.018642                NA
   calibration          calibrated_ece         shift_test          overall        5  0.0789192  0.0182627                NA
   calibration          calibrated_nll            id_test          overall        5   0.657169  0.0209047                NA
   calibration          calibrated_nll         shift_test          overall        5   0.692634 0.00830025                NA
   calibration                     ece            id_test          overall        5    0.10232  0.0377895                NA
   calibration                     ece         shift_test          overall        5  0.0996432  0.0494012                NA
   calibration                     nll            id_test          overall        5   0.688095  0.0549823                NA
   calibration                     nll         shift_test          overall        5   0.712117  0.0368984                NA
classification       balanced_accuracy            id_test          overall        5    0.63637  0.0483259                NA
classification       balanced_accuracy         shift_test          overall        5   0.553383  0.0110578                NA
classification                 roc_auc            id_test          overall        5    0.67416  0.0348257                NA
classification                 roc_auc         shift_test          overall        5   0.603643  0.0126297                NA
         error              error_aupr            id_test          overall        5   0.455826  0.0944338                NA
         error              error_aupr         shift_test          overall        5   0.510979  0.0208157                NA
         error             error_auroc            id_test          overall        5    0.56834  0.0529553                NA
         error             error_auroc         shift_test          overall        5   0.584236   0.015806                NA
     selective           aurc_discrete            id_test          overall        5   0.316469  0.0316221                NA
     selective           aurc_discrete         shift_test          overall        5   0.388255  0.0122375                NA
     selective      full_coverage_risk            id_test          overall        5   0.356962  0.0394238                NA
     selective      full_coverage_risk         shift_test          overall        5   0.446847  0.0169743                NA
         shift              shift_aupr id_test+shift_test          overall        5   0.782994  0.0267675                NA
         shift             shift_auroc id_test+shift_test              ASD        5   0.605294  0.0606512                NA
         shift             shift_auroc id_test+shift_test               TD        5   0.576985  0.0455362                NA
         shift             shift_auroc id_test+shift_test          overall        5   0.587581   0.037346                NA
```

## Limitations

The study measures robustness of functional-connectivity classification under a predeclared
population or site shift. It does not establish an ASD diagnostic biomarker, clinical
uncertainty, or a neural mechanism. Results can be driven by sample size, class imbalance,
age/diagnosis confounding, site and scanner differences, motion, preprocessing, and imperfect
classifier accuracy. Weak or unstable results remain valid findings; no seed, participant, shift,
or score definition was changed to improve the reported numbers.
