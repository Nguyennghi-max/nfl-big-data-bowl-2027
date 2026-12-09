# Model Evaluation Report

## 1. Cross-Validation and Held-Out Test Summary

```text
feature_set     tier               model  transformed_features  Train_AUC  Val_AUC  Val_AUC_std  Val_F1  Threshold  Test_AUC  Test_PR_AUC  Test_F1  Test_Prec  Test_Rec  Test_Acc                                         best_params
   baseline    Basic       decision_tree                    21     0.8468   0.8028       0.0399  0.6192       0.44    0.8155       0.6172   0.6118     0.4727    0.8667    0.6765 criterion=entropy, max_depth=3, min_samples_leaf=25
   baseline    Basic         gaussian_nb                    21     0.8095   0.7767       0.0382  0.5753       0.45    0.8060       0.6941   0.6154     0.7273    0.5333    0.8039                                   var_smoothing=0.5
   baseline    Basic             svm_rbf                    21     0.8526   0.8001       0.0430  0.6061       0.32    0.8431       0.7380   0.6885     0.6774    0.7000    0.8137                                   C=1.0, gamma=0.01
   baseline Extended logistic_regression                    21     0.8254   0.8208       0.0316  0.6250       0.41    0.8398       0.7420   0.6118     0.4727    0.8667    0.6765                                C=0.05, l1_ratio=1.0
   baseline Extended       random_forest                    21     0.9606   0.8126       0.0475  0.6169       0.44    0.8431       0.7272   0.6234     0.5106    0.8000    0.7157                     max_depth=6, min_samples_leaf=5
 engineered    Basic       decision_tree                    10     0.8472   0.7953       0.0463  0.6122       0.40    0.8294       0.6484   0.6118     0.4727    0.8667    0.6765 criterion=entropy, max_depth=3, min_samples_leaf=15
 engineered    Basic         gaussian_nb                    10     0.8486   0.8156       0.0513  0.6376       0.20    0.8454       0.7671   0.6389     0.5476    0.7667    0.7451                                   var_smoothing=0.5
 engineered    Basic             svm_rbf                    10     0.8547   0.8130       0.0579  0.6348       0.43    0.8403       0.7737   0.7241     0.7500    0.7000    0.8431                                   C=0.3, gamma=0.01
 engineered Extended logistic_regression                    10     0.8410   0.8281       0.0343  0.6265       0.41    0.8477       0.7745   0.6265     0.4906    0.8667    0.6961                                C=0.03, l1_ratio=0.5
 engineered Extended       random_forest                    10     0.8872   0.8240       0.0437  0.6496       0.52    0.8463       0.7725   0.6571     0.5750    0.7667    0.7647                    max_depth=3, min_samples_leaf=15
```

## 2. Best Model Selected Strictly by Validation ROC-AUC

- Target Definition: `starts_per_season = career_games_started / (2026 - draft_year) >= 6.0`
- Feature Set: `engineered` (Selected Features: `10`)
- Model: `logistic_regression` (Extended)
- Best Hyperparameters: `C=0.03, l1_ratio=0.5`
- OOF Optimal Threshold: `0.41`
- Train AUC: `0.8410` | Val AUC: `0.8281 +/- 0.0343` | Overfit Gap: `0.0129`
- Test AUC: `0.8477` | Test PR-AUC: `0.7745` | Test F1: `0.6265`
- Test Precision: `0.4906` | Test Recall: `0.8667` | Test Accuracy: `0.6961`
- Test Confusion Matrix: `TN=45, FP=27, FN=4, TP=26`

## 3. Baseline vs Engineered (+ L1 Selection) Comparison

```text
              model  Base_Val_AUC  Eng_Val_AUC  Delta_Val_AUC  Base_Test_AUC  Eng_Test_AUC  Delta_Test_AUC  Base_Test_F1  Eng_Test_F1  Delta_Test_F1
      decision_tree        0.8028       0.7953        -0.0075         0.8155        0.8294          0.0139        0.6118       0.6118         0.0000
        gaussian_nb        0.7767       0.8156         0.0389         0.8060        0.8454          0.0394        0.6154       0.6389         0.0235
            svm_rbf        0.8001       0.8130         0.0129         0.8431        0.8403         -0.0028        0.6885       0.7241         0.0356
logistic_regression        0.8208       0.8281         0.0073         0.8398        0.8477          0.0079        0.6118       0.6265         0.0147
      random_forest        0.8126       0.8240         0.0114         0.8431        0.8463          0.0032        0.6234       0.6571         0.0337
```

## 4. Pure Physical / No-NGS Ablation Audit (Removing Pre-Draft NGS Scores)

```text
     ablation_set  selected_features  Val_AUC  Test_AUC          best_params
  baseline_no_ngs                 18   0.5753    0.6875  C=0.3, l1_ratio=1.0
engineered_no_ngs                 14   0.6829    0.7169 C=0.03, l1_ratio=1.0
```

## 5. Best Model Non-Zero Coefficients (Interpretability)

```text
                     feature  coefficient  abs_coefficient    direction
             ngs_final_score       0.6192           0.6192 Positive (+)
ngs_college_production_score       0.3647           0.3647 Positive (+)
              age_at_combine      -0.1542           0.1542 Negative (-)
            z_combine_weight       0.1266           0.1266 Positive (+)
    z_forty_explosive_acc_1s       0.0438           0.0438 Positive (+)
```

## 6. Per-Position Held-Out Test Breakdown (Best Model)

```text
position  n_test  n_starters  Test_AUC  Test_Rec  Test_Acc
      DB      25           7    0.8016    0.7143    0.7200
      DL      24           4    0.9500    1.0000    0.7083
      OL      24          10    0.7929    0.8000    0.7083
      TE       8           3    0.8667    1.0000    0.7500
      WR      21           6    0.8889    1.0000    0.6190
```

## 7. Automated Error Analysis (FN=4 Missed Starters, FP=27 Overestimated Reserves)

### Top False Negatives (Actual Starters Predicted as Reserve)

```text
 nfl_id    display_name combine_position  draft_year  career_games_started  starts_per_season  ngs_final_score  y_true  y_prob  y_pred outcome  error_margin
  58303    Caleb Rogers               OL        2025                     6               6.00             63.0       1  0.1762       0      FN        0.8238
  55930     Tyler Steen               OL        2023                    20               6.67             68.0       1  0.2818       0      FN        0.7182
  58311   Craig Woodson               DB        2025                    15              15.00             68.0       1  0.2954       0      FN        0.7046
  55984 Chamarri Conner               DB        2023                    33              11.00             66.0       1  0.3261       0      FN        0.6739
```

### Top False Positives (Actual Reserves Predicted as Starter)

```text
 nfl_id        display_name combine_position  draft_year  career_games_started  starts_per_season  ngs_final_score  y_true  y_prob  y_pred outcome  error_margin
  55971      Blake Freeland               OL        2023                     9               3.00             81.0       0  0.7985       1      FP        0.7985
  55916           Cam Smith               DB        2023                     0               0.00             81.0       0  0.7472       1      FP        0.7472
  55877      Lukas Van Ness               DL        2023                     2               0.67             80.0       0  0.7362       1      FP        0.7362
  58284         Jaylin Noel               WR        2025                     3               3.00             80.0       0  0.6683       1      FP        0.6683
  58282 Princely Umanmielen               DL        2025                     0               0.00             76.0       0  0.6599       1      FP        0.6599
  58290       Nohl Williams               DB        2025                     5               5.00             74.0       0  0.6502       1      FP        0.6502
  58270    Darius Alexander               DL        2025                     2               2.00             79.0       0  0.6433       1      FP        0.6433
  58898           Clay Webb               OL        2025                     0               0.00             75.0       0  0.6306       1      FP        0.6306
  58968     Xavier Restrepo               WR        2025                     0               0.00             72.0       0  0.5837       1      FP        0.5837
  55931        Sydney Brown               DB        2023                     9               3.00             74.0       0  0.5704       1      FP        0.5704
```
