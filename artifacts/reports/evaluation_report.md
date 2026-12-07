# Model Evaluation Report

## 1. Cross-Validation and Held-Out Test Summary

```text
feature_set     tier               model  transformed_features  Train_AUC  Val_AUC  Val_AUC_std  Val_F1  Threshold  Test_AUC  Test_PR_AUC  Test_F1  Test_Prec  Test_Rec  Test_Acc                      best_params
   baseline    Basic logistic_regression                    21     0.8509   0.8350       0.0378  0.6568       0.49    0.8347       0.7263   0.6462     0.6000    0.7000    0.7745             C=0.05, l1_ratio=1.0
   baseline    Basic       decision_tree                    21     0.8478   0.7732       0.0211  0.6218       0.42    0.8238       0.6341   0.6667     0.5897    0.7667    0.7745 max_depth=3, min_samples_leaf=25
   baseline Extended             svm_rbf                    21     0.9367   0.8172       0.0303  0.6447       0.30    0.8319       0.5942   0.6667     0.5714    0.8000    0.7647                C=3.0, gamma=0.03
   baseline Extended       random_forest                    21     0.9400   0.8212       0.0375  0.6337       0.53    0.8347       0.7279   0.6349     0.6061    0.6667    0.7745 max_depth=6, min_samples_leaf=10
 engineered    Basic logistic_regression                    50     0.8565   0.8374       0.0383  0.6515       0.49    0.8477       0.6954   0.6286     0.5500    0.7333    0.7451             C=0.05, l1_ratio=1.0
 engineered    Basic       decision_tree                    50     0.8676   0.7657       0.0200  0.5917       0.58    0.7551       0.6095   0.6557     0.6452    0.6667    0.7941 max_depth=3, min_samples_leaf=15
 engineered Extended             svm_rbf                    50     0.9421   0.8004       0.0627  0.6008       0.30    0.8218       0.6045   0.6389     0.5476    0.7667    0.7451                C=1.0, gamma=0.01
 engineered Extended       random_forest                    50     0.9713   0.8110       0.0707  0.6553       0.53    0.8032       0.6457   0.6230     0.6129    0.6333    0.7745 max_depth=6, min_samples_leaf=10
```

## 2. Best Model Selected Strictly by Validation ROC-AUC

- Feature Set: `engineered`
- Model: `logistic_regression` (Basic)
- Best Hyperparameters: `C=0.05, l1_ratio=1.0`
- OOF Optimal Threshold: `0.49`
- Train AUC: `0.8565` | Val AUC: `0.8374 +/- 0.0383` | Overfit Gap: `0.0192`
- Test AUC: `0.8477` | Test PR-AUC: `0.6954` | Test F1: `0.6286`
- Test Precision: `0.5500` | Test Recall: `0.7333` | Test Accuracy: `0.7451`
- Test Confusion Matrix: `TN=54, FP=18, FN=8, TP=22`

## 3. Baseline vs Engineered Feature Set Comparison

```text
              model  Base_Val_AUC  Eng_Val_AUC  Delta_Val_AUC  Base_Test_AUC  Eng_Test_AUC  Delta_Test_AUC  Base_Test_F1  Eng_Test_F1  Delta_Test_F1
logistic_regression        0.8350       0.8374         0.0024         0.8347        0.8477          0.0130        0.6462       0.6286        -0.0176
      decision_tree        0.7732       0.7657        -0.0075         0.8238        0.7551         -0.0687        0.6667       0.6557        -0.0110
            svm_rbf        0.8172       0.8004        -0.0168         0.8319        0.8218         -0.0101        0.6667       0.6389        -0.0278
      random_forest        0.8212       0.8110        -0.0102         0.8347        0.8032         -0.0315        0.6349       0.6230        -0.0119
```

## 4. Per-Position Held-Out Test Breakdown (Best Model)

```text
position  n_test  n_starters  Test_AUC  Test_Rec  Test_Acc
      DB      24           6    0.7778    0.5000    0.6667
      DL      24           5    0.7895    0.6000    0.6667
      OL      24          10    0.9286    0.9000    0.9167
      TE       9           3    0.6667    0.6667    0.4444
      WR      21           6    0.9222    0.8333    0.8571
```
