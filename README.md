# NFL Starter Potential Prediction (10Hz Combine Tracking + Tabular ML)

Dự án Machine Learning dự đoán tiềm năng trở thành cầu thủ đá chính NFL (`career_games_started >= 10`) dựa trên dữ liệu NFL Combine và đặc trưng vật lý sinh cơ học trích xuất từ cảm biến theo dõi 10Hz (`combine_tracking.csv`), sử dụng chuẩn hóa Z-Score theo từng vị trí (`PositionZScoreTransformer`) hoàn toàn chống rò rỉ dữ liệu (Zero Data Leakage).

---

## Kết quả mô hình chính (5-Fold Stratified CV + Held-Out Test)

| Feature Set | Tier | Model | Val_AUC | Val_F1 | Thr | Test_AUC | Test_PR_AUC | Test_F1 | Test_Acc |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | Basic | logistic_regression | 0.8350 | 0.6568 | 0.49 | 0.8347 | 0.7263 | 0.6462 | 0.7745 |
| baseline | Basic | decision_tree | 0.7732 | 0.6218 | 0.42 | 0.8238 | 0.6341 | 0.6667 | 0.7745 |
| baseline | Extended | svm_rbf | 0.8172 | 0.6447 | 0.30 | 0.8319 | 0.5942 | 0.6667 | 0.7647 |
| baseline | Extended | random_forest | 0.8212 | 0.6337 | 0.53 | 0.8347 | 0.7279 | 0.6349 | 0.7745 |
| **engineered** | **Basic** | **logistic_regression** | **0.8374** | **0.6515** | **0.49** | **0.8477** | **0.6954** | **0.6286** | **0.7451** |
| engineered | Basic | decision_tree | 0.7657 | 0.5917 | 0.58 | 0.7551 | 0.6095 | 0.6557 | 0.7941 |
| engineered | Extended | svm_rbf | 0.8004 | 0.6008 | 0.30 | 0.8218 | 0.6045 | 0.6389 | 0.7451 |
| engineered | Extended | random_forest | 0.8110 | 0.6553 | 0.53 | 0.8032 | 0.6457 | 0.6230 | 0.7745 |

- **Best Model (chọn theo `Val_AUC`)**: `engineered / logistic_regression` (`C=0.05, l1_ratio=1.0`, `Overfit_Gap = 0.0192`, `Test_AUC = 0.8477`).
- Toàn bộ bảng điểm và báo cáo chi tiết được tự động xuất tại `artifacts/reports/` và 9 biểu đồ phân tích/đánh giá tại `artifacts/figures/`.

---

## Phân tích chuyên sâu các thuật toán & Phương pháp học máy

Phần này trình bày cơ sở toán học, cơ chế hoạt động, cách cài đặt trong mã nguồn và phân tích thực nghiệm (Bias–Variance Tradeoff) của toàn bộ hệ thống thuật toán sử dụng trong dự án.

### 1. Phát biểu bài toán & Đặc thù dữ liệu

- **Bài toán:** Phân loại nhị phân có giám sát (*Supervised Binary Classification*). Nhãn mục tiêu `is_starter` $\in \{0, 1\}$ được tạo từ thống kê sự nghiệp trong `data/raw/player_career_successes.csv` tại `src/data_pipeline.py`:
  $$y_i = \mathbb{I}(\text{career\_games\_started}_i \ge 10)$$
- **Bối cảnh thống kê của tập dữ liệu ($N = 510$):**
  - **Mất cân bằng lớp vừa phải:** Lớp dương (`Starter = 1`) chiếm `147/510 = 28.8%` (`Train`: `117/408 = 28.7%`, `Test`: `30/102 = 29.4%`).
  - **Tỷ lệ mẫu trên số chiều thấp ($N/p$ nhỏ):** Tập huấn luyện có $N_{\text{train}} = 408$ mẫu nhưng không gian đặc trưng `engineered` sau biến đổi lên tới $p = 50$ chiều ($N/p \approx 8.16$), khiến các mô hình độ phức tạp cao rất dễ bị quá khớp (*overfitting*).
  - **Nhiễu đồng biến theo vị trí (*Positional Confounding*):** Thể hình và tốc độ chuẩn của các vị trí thi đấu khác nhau hoàn toàn (ví dụ: cầu thủ `OL` nặng và chạy chậm hơn `WR` rất nhiều), nên so sánh trực tiếp giá trị thô giữa các vị trí sẽ làm sai lệch tín hiệu.
  - **Đa cộng tuyến cao (*Multicollinearity*):** Nhiều đại lượng vật lý liên hệ chặt với nhau theo định luật cơ học (ví dụ `cut_decel_max_mps2` ↔ `braking_force_cut_n` có $r = 0.93$; `v_max_mps` ↔ `kinetic_energy_max_j` có $r = 0.88$).

---

### 2. Các thuật toán Trích xuất đặc trưng & Tiền xử lý chống rò rỉ dữ liệu

#### 2.1. Trích xuất động học & cơ sinh học từ chuỗi thời gian 10Hz (`src/tracking_extractor.py`)
Từ dữ liệu cảm biến tần số 10Hz ($\Delta t = 0.1\text{ s}$), thuật toán lọc bỏ thực thể không phải cầu thủ (`entity_type == "PLAYER"`), sắp xếp ổn định theo `(nfl_id, event_id, ts)` và tính các đại lượng vật lý hệ SI:
- **Gia tốc dọc có dấu và phanh:** $a_{\text{long}}(t) = \frac{v(t) - v(t-\Delta t)}{\Delta t}$ (đặt bằng $0$ tại khung đầu mỗi sự kiện để tránh sai phân xuyên bài test); độ giảm tốc $a_{\text{decel}}(t) = \max(0, -a_{\text{long}}(t))$.
- **Động học góc đổi hướng (xử lý vòng tròn $360^\circ$):**
  $$\Delta\theta(t) = \min\big(|\theta_t - \theta_{t-1}|,\; 360^\circ - |\theta_t - \theta_{t-1}|\big), \quad \omega(t) = \frac{\Delta\theta_{\text{rad}}(t)}{\Delta t}$$
  Khung hình đổi hướng gắt (*cut*) được xác định khi $\Delta\theta \ge 8^\circ$ và $v \ge 1.0\text{ m/s}$, từ đó tính phanh đổi hướng (`cut_decel_mps2`) và gia tốc hướng tâm $a_c = v \cdot \omega$.
- **Cửa sổ bứt tốc 1 giây đầu (`frame_idx < 10`):** Đo khả năng tăng tốc xuất phát cực đại/trung bình và riêng trong bài `FORTY_YARD_DASH`.
- **7 đặc trưng cơ sinh học kết hợp khối lượng $m$ (kg):** Động năng $E_k = \frac{1}{2}mv^2$, lực phanh $F_{\text{brake}} = m \cdot a_{\text{decel}}$, lực bứt tốc 1s $F_{1\text{s}} = m \cdot a_{1\text{s},\max}$, công suất đỉnh $P_{\text{peak}} = m \cdot a_{\max} \cdot v_{95}$ và động lượng $p_{\max} = m \cdot v_{\max}$.

#### 2.2. Chuẩn hóa Z-Score nội vị trí chống rò rỉ (`PositionZScoreTransformer` — `src/data_pipeline.py`)
Để khử nhiễu đồng biến theo vị trí mà **không rò rỉ thống kê từ tập validation/test**, dự án tự xây dựng một bộ biến đổi chuẩn `scikit-learn` (`BaseEstimator, TransformerMixin`) đặt bên trong `Pipeline`:
1. **`fit(X_train_fold)`:** Tính trung vị nội vị trí $\text{med}_{g,j}$ (kèm dự phòng trung vị toàn cục $\text{med}_j$), điền khuyết tạm trên fold train, sau đó tính trung bình $\mu_{g,j}$ và độ lệch chuẩn $\sigma_{g,j}$ riêng cho từng vị trí $g \in \{\text{DB, DL, OL, TE, WR}\}$.
2. **`transform(X)`:** Điền khuyết bằng $\text{med}_{g,j}$ đã học và biến đổi:
   $$z_{i,j} = \frac{x_{i,j} - \mu_{g(i), j}}{\max(\sigma_{g(i), j},\; \varepsilon)}, \quad \varepsilon = 10^{-6}$$
3. **Hai không gian đầu vào đối chứng:**
   - **`baseline` (21 đặc trưng):** 15 cột `RAW_COMBINE_COLS` + `draft_year` qua `SimpleImputer(median)` + `StandardScaler`, kết hợp One-Hot `combine_position` (5 cột).
   - **`engineered` (50 đặc trưng):** 37 đặc trưng (`15 RAW_COMBINE + 3 DERIVED_BIO + 19 PHYSICS`) qua `PositionZScoreTransformer`, cộng 8 đặc trưng ngữ cảnh & cờ thiếu dữ liệu (`CONTEXT_COLS`: tuổi, số bài test hoàn thành, giải đại học mạnh, 4 cờ `miss_*`) qua `SimpleImputer` + `StandardScaler`, cộng One-Hot `combine_position` (5 cột).

#### 2.3. Phân tập phân tầng kép (`split_dataset` — `src/data_pipeline.py`)
Tập dữ liệu được chia 80/20 bằng khóa phân tầng ghép `strat_key = combine_position + "_" + is_starter`, đảm bảo bảo toàn đồng thời phân bố vị trí thi đấu và tỷ lệ `Starter/Reserve` ở cả Train và Held-Out Test.

---

### 3. Chi tiết 4 Thuật toán Học máy cốt lõi (`src/model_trainer.py`)

Cả 4 thuật toán đều được cấu hình `class_weight="balanced"` (gán trọng số $\alpha_k = \frac{N}{2 N_k}$ nhằm phạt nặng hơn lỗi phân loại nhầm lớp thiểu số `Starter`) và cố định `random_state=42`.

#### 3.1. Logistic Regression có điều chuẩn ElasticNet / L1 / L2 (`Basic`)
- **Cơ sở toán học:** Mô hình tuyến tính dự đoán xác suất hậu nghiệm thông qua hàm Sigmoid $\hat{p}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x}_i + b)}}$ bằng cách cực tiểu hóa hàm mất mát Log-Loss có trọng số lớp kết hợp phạt ElasticNet:
  $$\min_{\mathbf{w}, b} \; \sum_{i=1}^{N} \alpha_{y_i} \log\big(1 + \exp(-y_i'(\mathbf{w}^\top \mathbf{x}_i + b))\big) + \frac{1}{C}\left[\rho \|\mathbf{w}\|_1 + \frac{1 - \rho}{2}\|\mathbf{w}\|_2^2\right]$$
  trong đó $y_i' \in \{-1, +1\}$, $C > 0$ là nghịch đảo cường độ điều chuẩn, và $\rho = \texttt{l1\_ratio} \in [0, 1]$ điều chỉnh tỷ lệ giữa phạt $L_1$ (Lasso) và $L_2$ (Ridge).
- **Thuật toán tối ưu (`solver="saga"`, `max_iter=3000`):** SAGA là biến thể gradient ngẫu nhiên giảm phương sai hỗ trợ toán tử cận (*proximal operator*), cho phép tối ưu chính xác thành phần không khả vi $\|\mathbf{w}\|_1$ để đẩy trọng số của các đặc trưng nhiễu về đúng $0$.
- **Không gian tinh chỉnh:** `C` $\in \{0.03, 0.05, 0.1, 0.3, 1.0\}$, `l1_ratio` $\in \{0.0, 0.5, 1.0\}$.
- **Kết quả tối ưu & Phân tích chuyên sâu:**
  - Bộ siêu tham số tốt nhất trên cả `baseline` và `engineered` đều là **`C=0.05, l1_ratio=1.0`** (điều chuẩn **L1 thuần / Lasso** với mức phạt mạnh).
  - Đây là **mô hình tốt nhất toàn dự án** (`engineered`: `Val_AUC = 0.8374 ± 0.0383`, `Test_AUC = 0.8477`, `Overfit_Gap = 0.0192` — thấp nhất trong cả 4 thuật toán).
  - **Cơ chế chọn lọc đặc trưng nội tại của L1:** Từ 50 đặc trưng đầu vào ở bộ `engineered`, phạt L1 tự động nén **44/50 trọng số về đúng 0** (triệt tiêu hoàn toàn đa cộng tuyến và nhiễu), chỉ giữ lại đúng **6 đặc trưng giàu tín hiệu nhất**:
    1. `z_ngs_final_score` (`+0.9394`): Điểm đánh giá tổng hợp chuẩn hóa theo vị trí.
    2. `draft_year` (`-0.4419`): Hiệu chỉnh hiệu ứng cắt cụt thời gian (*cohort right-censoring* — cầu thủ draft gần hơn có ít mùa để tích lũy $\ge 10$ trận đá chính).
    3. `age_at_combine` (`-0.1619`): Cầu thủ trẻ hơn tại Combine có tỷ lệ trở thành Starter cao hơn.
    4. `z_ngs_college_production_score` (`+0.0460`): Hiệu suất đại học nội vị trí.
    5. `z_braking_force_cut_n` (`+0.0303`) và `z_braking_force_total_n` (`+0.0172`): Hai đặc trưng **lực phanh từ cảm biến 10Hz** gần như trực giao với `ngs_final_score` ($r \approx 0.05$), giúp nâng `Test_AUC` thêm `+0.0130` so với `baseline` (`0.8347 → 0.8477`).

#### 3.2. Decision Tree Classifier — Cây quyết định CART (`Basic`)
- **Cơ sở toán học:** Phân hoạch đệ quy không gian đặc trưng bằng các lát cắt trực giao $x_j \le \tau$ nhằm cực tiểu hóa độ bất thuần Gini có trọng số tại mỗi nút $t$:
  $$G(t) = 1 - \sum_{k \in \{0, 1\}} p_{t,k}^2, \qquad \Delta G = G(t) - \frac{W_L}{W_t}G(t_L) - \frac{W_R}{W_t}G(t_R)$$
- **Kiểm soát quá khớp (Pre-pruning):** Giới hạn chiều sâu cây và số mẫu tối thiểu mỗi lá để ngăn cây ghi nhớ nhiễu.
- **Không gian tinh chỉnh:** `max_depth` $\in \{2, 3, 4\}$, `min_samples_leaf` $\in \{10, 15, 25\}$.
- **Kết quả tối ưu & Phân tích chuyên sâu:**
  - `baseline`: `max_depth=3, min_samples_leaf=25` (`Val_AUC = 0.7732`, `Test_AUC = 0.8238`).
  - `engineered`: `max_depth=3, min_samples_leaf=15` (`Val_AUC = 0.7657`, `Test_AUC = 0.7551`, `Overfit_Gap = 0.1019`).
  - **Nhận xét chuyên gia:** Do ranh giới quyết định của cây chỉ là hàm bậc thang rời rạc (tối đa $2^3 = 8$ lá ở `max_depth=3`), mô hình cho **xác suất thô**, khó xếp hạng mịn nên `Val_AUC` thấp nhất trong 4 mô hình. Khi tăng lên 50 đặc trưng tương quan cao, thuật toán tham lam chọn điểm chia dễ bị dao động mạnh (*high variance*), làm `Test_AUC` tụt giảm `-0.0687`.

#### 3.3. Support Vector Machine nhân RBF + Hiệu chỉnh xác suất (`Extended`)
- **Cơ sở toán học (Soft-Margin Kernel SVM):** Tìm siêu phẳng có lề cực đại trong không gian đặc trưng ẩn (Reproducing Kernel Hilbert Space) bằng hàm nhân Gaussian RBF:
  $$K(\mathbf{x}, \mathbf{x}') = \exp\big(-\gamma \|\mathbf{x} - \mathbf{x}'\|_2^2\big)$$
  với bài toán tối ưu lồi bậc hai:
  $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \; \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{N} \alpha_{y_i} \xi_i \quad \text{s.t.} \quad y_i'\big(\mathbf{w}^\top \phi(\mathbf{x}_i) + b\big) \ge 1 - \xi_i,\; \xi_i \ge 0$$
  Trong đó `C` kiểm soát độ phạt các điểm vi phạm lề và `gamma` quyết định độ cong cục bộ của biên quyết định phi tuyến.
- **Tại sao phải bọc trong `CalibratedClassifierCV(cv=3, ensemble=False)`?** Đầu ra nguyên bản của `SVC` là khoảng cách có dấu tới siêu phẳng $f(\mathbf{x})$, **không phải xác suất hiệu chuẩn**. Lớp bọc `CalibratedClassifierCV` áp dụng **Platt Scaling (Sigmoid Calibration)** qua kiểm định chéo 3-fold nội bộ để khớp đường cong logistic $P(y=1 \mid f) = \frac{1}{1 + \exp(Af + B)}$ giúp sinh `predict_proba` tin cậy cho ROC-AUC, PR-AUC và tối ưu ngưỡng F1.
- **Không gian tinh chỉnh:** `C` $\in \{0.3, 1.0, 3.0\}$, `gamma` $\in \{\text{"scale"}, 0.01, 0.03\}$.
- **Kết quả tối ưu & Phân tích chuyên sâu:**
  - `baseline`: `C=3.0, gamma=0.03` (`Val_AUC = 0.8172`, `Test_AUC = 0.8319`, `Overfit_Gap = 0.1195`).
  - `engineered`: `C=1.0, gamma=0.01` (`Val_AUC = 0.8004`, `Test_AUC = 0.8218`, `Overfit_Gap = 0.1416`).
  - **Nhận xét chuyên gia:** Nhân RBF dựa trực tiếp vào khoảng cách Euclid $\|\mathbf{x} - \mathbf{x}'\|_2^2$ đồng đều trên mọi chiều. Khi mở rộng từ 21 → 50 chiều mà không có cơ chế loại bỏ biến nhiễu như phạt L1, khoảng cách Euclid bị loãng (*curse of dimensionality*), dẫn đến `Overfit_Gap` tăng và hiệu năng kém hơn Logistic Regression.

#### 3.4. Random Forest Classifier (`Extended`)
- **Cơ sở toán học (Ensemble Learning = Bagging + Random Feature Subspace):** Huấn luyện `n_estimators = 200` cây CART độc lập trên 200 tập mẫu lấy lại có hoàn lại (*bootstrap*). Tại mỗi nút chia, cây chỉ xét một tập con ngẫu nhiên gồm $\lfloor\sqrt{p}\rfloor$ đặc trưng để giảm tương quan giữa các cây con. Xác suất dự đoán cuối cùng là trung bình cộng trên toàn bộ rừng:
  $$\hat{p}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} \hat{p}_b(\mathbf{x}), \quad B = 200$$
- **Không gian tinh chỉnh:** `max_depth` $\in \{3, 4, 6\}$, `min_samples_leaf` $\in \{5, 10, 15\}$.
- **Kết quả tối ưu & Phân tích chuyên sâu:**
  - Cả hai bộ đặc trưng đều chọn `max_depth=6, min_samples_leaf=10`.
  - `baseline`: `Train_AUC = 0.9400`, `Val_AUC = 0.8212`, `Test_AUC = 0.8347`, `Overfit_Gap = 0.1188`.
  - `engineered`: `Train_AUC = 0.9713`, `Val_AUC = 0.8110 ± 0.0707`, `Test_AUC = 0.8032`, `Overfit_Gap = 0.1603`.
  - **Nhận xét chuyên gia:** Nhờ Bagging, Random Forest cải thiện rõ rệt so với cây đơn lẻ (`Decision Tree`), đạt `Test_PR_AUC = 0.7279` cao nhất ở tập `baseline`. Tuy nhiên trên tập `engineered` (50 đặc trưng, $N_{\text{train}} = 408$), độ sâu `max_depth=6` cho phép rừng ghi nhớ sâu dữ liệu huấn luyện (`Train_AUC = 0.9713`), gây **quá khớp mạnh nhất** (`Overfit_Gap = 0.1603`) và dao động giữa các fold cao nhất (`Val_AUC_std = 0.0707`).

---

### 4. Thuật toán Tinh chỉnh, Tối ưu ngưỡng & Đánh giá mô hình

1. **5-Fold Stratified Cross-Validation kết hợp `GridSearchCV` (`src/model_trainer.py`):**
   - Toàn bộ chuỗi `Pipeline(preprocessor → classifier)` được đặt bên trong `GridSearchCV` với `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
   - Tối ưu theo **`scoring="roc_auc"`** vì ROC-AUC đánh giá chất lượng xếp hạng trên mọi ngưỡng cắt và ổn định hơn Accuracy trước dữ liệu lệch lớp. Sau khi chọn xong siêu tham số tốt nhất, `refit=True` tự động huấn luyện lại mô hình trên toàn bộ 408 mẫu Train.
2. **Tối ưu ngưỡng quyết định trên xác suất Out-of-Fold (`find_optimal_f1_threshold`):**
   - Dự đoán xác suất ngoài mẫu (*Out-of-Fold*) $\hat{p}_{\text{OOF}}$ bằng `cross_val_predict(..., method="predict_proba")[:, 1]` để tránh độ lạc quan giả tạo của tập Train và tuyệt đối không chạm tới tập Test.
   - Quét lưới 56 ngưỡng đều nhau $t \in [0.20, 0.75]$ (bước nhảy $0.01$) để chọn:
     $$t^* = \arg\max_{t \in [0.20, 0.75]} F_1\big(y_{\text{train}},\; \mathbb{I}(\hat{p}_{\text{OOF}} \ge t)\big)$$
   - Với `engineered / logistic_regression`, ngưỡng tối ưu đạt $t^* = 0.49$ (đạt `Test_Recall = 0.7333`, `Test_Precision = 0.5500`, `Test_F1 = 0.6286`, `TN=54, FP=18, FN=8, TP=22`).
3. **Quy tắc chọn mô hình chống rò rỉ (`select_best_model_row` — `src/evaluator.py`):**
   - Mô hình thắng cuộc được tuyển chọn **nghiêm ngặt theo `Val_AUC`** (phá hòa bằng `Val_F1`), hoàn toàn không dùng `Test_AUC` để chọn mô hình.
4. **Kiểm định giải thích mô hình (`permutation_importance` & phân rã theo vị trí):**
   - Đo mức sụt giảm `ROC-AUC` trung bình trên tập Test khi xáo trộn ngẫu nhiên từng đặc trưng lặp lại `n_repeats = 20` lần.
   - Kiểm tra hiệu năng riêng trên từng vị trí (`OL`: AUC `0.9286`, `WR`: AUC `0.9222`, `DL`: AUC `0.7895`, `DB`: AUC `0.7778`, `TE`: AUC `0.6667` với $n_{\text{test}}=9$).

---

### 5. Tổng hợp so sánh 4 thuật toán (Góc nhìn Bias–Variance)

| Thuật toán | Bản chất biên quyết định | Khả năng chống đa cộng tuyến & nhiễu chiều cao | Overfit Gap (Base / Eng) | Khả năng diễn giải | Phù hợp với bài toán ($N_{\text{train}}=408$) |
|---|---|---|---|---|---|
| **Logistic Regression (L1)** | Tuyến tính (log-odds) | **Rất tốt** (L1 tự loại 44/50 biến thừa) | **0.0159 / 0.0192** (Thấp nhất) | **Rất cao** (trọng số trực tiếp) | **Tốt nhất** (`Test_AUC = 0.8477`) |
| **Decision Tree (CART)** | Bậc thang trực giao | Kém (nhạy cảm khi tăng chiều) | 0.0746 / 0.1019 | Cao (luật if-else) | Hạn chế (phương sai cao, xác suất thô) |
| **SVM (RBF + Platt)** | Phi tuyến mượt (Euclid) | Trung bình (loãng khoảng cách ở 50 chiều) | 0.1195 / 0.1416 | Thấp (hộp đen) | Khá tốt ở `baseline`, giảm ở `engineered` |
| **Random Forest** | Tập hợp 200 cây phi tuyến | Trung bình (dễ học nhiễu khi $N$ nhỏ) | 0.1188 / 0.1603 (Cao nhất) | Trung bình | Khá tốt ở `baseline`, quá khớp ở `engineered` |

**Kết luận khoa học:** Trong bài toán dữ liệu bảng cỡ nhỏ có nhiều đặc trưng tương quan ($N_{\text{train}}=408, p=50$), việc kết hợp **kỹ thuật đặc trưng miền bài toán** (chuẩn hóa Z-Score nội vị trí + lực phanh 10Hz) với **mô hình tuyến tính có điều chuẩn thưa L1 (`LogisticRegression`)** đạt cân bằng Bias–Variance tối ưu nhất, vượt trội cả về khả năng tổng quát hóa lẫn tính minh bạch giải thích so với các mô hình phi tuyến phức tạp hơn.

---

## Hướng dẫn tải về và chạy ngay (2 cách)

```bash
git clone <URL_REPO_CUA_BAN>
cd MachineLearning_Project
```

### Cách 1: Chạy trực tiếp bằng Python (Không cần Docker — Khuyên dùng khi chấm bài nhanh)

Yêu cầu: **Python 3.11+** (khuyên dùng **Python 3.13**).

**Windows (PowerShell) — 1 lệnh tự cài môi trường và chạy:**
```powershell
.\packaging\run_local.ps1
```
Chạy kèm sinh toàn bộ 9 biểu đồ:
```powershell
.\packaging\run_local.ps1 --plots
```

**macOS / Linux (Bash) — 1 lệnh tự cài môi trường và chạy:**
```bash
bash packaging/run_local.sh
```
Chạy kèm sinh toàn bộ 9 biểu đồ:
```bash
bash packaging/run_local.sh --plots
```

**Hoặc chạy thủ công từng bước:**
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

---

### Cách 2: Chạy bằng Docker (Đảm bảo 100% đúng môi trường Python 3.13 trên mọi máy)

Yêu cầu: **Docker Desktop** (Windows/macOS) hoặc **Docker Engine** (Linux).

Chạy huấn luyện và in bảng điểm ra Terminal (tự đồng bộ kết quả về thư mục `artifacts/`):
```bash
docker compose -f packaging/docker-compose.yml run --rm --build train
```

Chạy huấn luyện + sinh toàn bộ 9 biểu đồ (`--plots`):
```bash
docker compose -f packaging/docker-compose.yml run --rm --build train --plots
```

Chạy tính toán lại từ đầu dữ liệu cảm biến 10Hz (`--recompute --plots`):
```bash
docker compose -f packaging/docker-compose.yml run --rm --build train --recompute --plots
```

---

## Cấu trúc thư mục dự án

```text
MachineLearning_Project/
├── main.py                      # Điểm chạy chính: huấn luyện, đánh giá CV/Test, xuất báo cáo
├── requirements.txt             # Danh sách thư viện Python 3.13 cố định phiên bản
├── README.md                    # Hướng dẫn sử dụng
├── .gitignore                   # Bỏ qua .venv, cache, file tạm khi đẩy lên GitHub
├── src/                         # Mã nguồn cốt lõi của mô hình (không phụ thuộc packaging/)
│   ├── tracking_extractor.py    # Trích xuất đặc trưng vật lý từ dữ liệu 10Hz
│   ├── data_pipeline.py         # Xây dựng dataset, PositionZScoreTransformer, tách Train/Test
│   ├── model_trainer.py         # GridSearchCV 5-fold, tối ưu ngưỡng OOF, chấm điểm Test
│   └── evaluator.py             # Xuất báo cáo CSV/Markdown và 9 biểu đồ đánh giá
├── data/
│   ├── raw/                     # Dữ liệu gốc (4 file CSV)
│   └── processed/               # Dữ liệu đã xử lý & cache tracking features
├── artifacts/
│   ├── models/                  # 8 pipeline mô hình đã huấn luyện (.joblib)
│   ├── reports/                 # Bảng điểm CSV, dự đoán Test và evaluation_report.md
│   └── figures/                 # 9 biểu đồ EDA, kiến trúc & đánh giá mô hình (fig1 - fig9)
└── packaging/                   # Thư mục đóng gói tách biệt (Docker & script chạy 1 lệnh)
    ├── Dockerfile
    ├── Dockerfile.dockerignore
    ├── docker-compose.yml
    ├── run_local.ps1
    ├── run_local.sh
    ├── requirements-portable.txt
    └── verify_env.py
```

---

## Tùy chọn dòng lệnh của `main.py`

- `python main.py`: Chạy huấn luyện + 5-Fold Stratified CV + đánh giá Test + in bảng điểm lên Terminal + lưu `artifacts/reports/`.
- `python main.py --plots`: Chạy đầy đủ như trên và xuất thêm 9 biểu đồ vào `artifacts/figures/`.
- `python main.py --recompute`: Bỏ qua cache `data/processed/tracking_features.csv` và tính lại toàn bộ đặc trưng vật lý từ 463.189 dòng cảm biến 10Hz trong `data/raw/combine_tracking.csv`.
