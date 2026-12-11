# NFL Starter Potential Prediction (10Hz Combine Tracking + Tabular ML)

Dự án Machine Learning dự đoán tiềm năng trở thành cầu thủ đá chính NFL (`starts_per_season = career_games_started / (2026 - draft_year) >= 6.0`) dựa trên dữ liệu NFL Combine và 19 đặc trưng vật lý sinh cơ học trích xuất từ 463.189 dòng cảm biến 10Hz (`combine_tracking.csv`), kết hợp chuẩn hóa Z-Score theo từng vị trí (`PositionZScoreTransformer`) và chọn lọc đặc trưng L1 (`SelectFromModel`) hoàn toàn chống rò rỉ dữ liệu (Zero Data Leakage).

---

## Kết quả mô hình chính (5-Fold Stratified CV + Held-Out Test)

| Feature Set | Tier | Model | Feats | Val_AUC | Val_F1 | Thr | Test_AUC | Test_PR_AUC | Test_F1 | Test_Acc |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | Basic | decision_tree | 21 | 0.8028 | 0.6192 | 0.44 | 0.8155 | 0.6172 | 0.6118 | 0.6765 |
| baseline | Basic | gaussian_nb | 21 | 0.7767 | 0.5753 | 0.45 | 0.8060 | 0.6941 | 0.6154 | 0.8039 |
| baseline | Basic | svm_rbf | 21 | 0.8001 | 0.6061 | 0.32 | 0.8431 | 0.7380 | 0.6885 | 0.8137 |
| baseline | Extended | logistic_regression | 21 | 0.8208 | 0.6250 | 0.41 | 0.8398 | 0.7420 | 0.6118 | 0.6765 |
| baseline | Extended | random_forest | 21 | 0.8126 | 0.6169 | 0.44 | 0.8431 | 0.7272 | 0.6234 | 0.7157 |
| engineered | Basic | decision_tree | 10 | 0.7953 | 0.6122 | 0.40 | 0.8294 | 0.6484 | 0.6118 | 0.6765 |
| engineered | Basic | gaussian_nb | 10 | 0.8156 | 0.6376 | 0.20 | 0.8454 | 0.7671 | 0.6389 | 0.7451 |
| engineered | Basic | svm_rbf | 10 | 0.8130 | 0.6348 | 0.43 | 0.8403 | 0.7737 | **0.7241** | **0.8431** |
| **engineered** | **Extended** | **logistic_regression** | **10** | **0.8281** | **0.6265** | **0.41** | **0.8477** | **0.7745** | **0.6265** | **0.6961** |
| engineered | Extended | random_forest | 10 | 0.8240 | 0.6496 | 0.52 | 0.8463 | 0.7725 | 0.6571 | 0.7647 |

- **Best Model (chọn nghiêm ngặt theo `Val_AUC`):** `engineered / logistic_regression` (`C=0.03, l1_ratio=0.5`, `Overfit_Gap = 0.0129`, `Test_AUC = 0.8477`, `Test_PR_AUC = 0.7745`, `Test_Recall = 0.8667` — phát hiện 26/30 trụ cột, chỉ bỏ sót `FN = 4`).
- **Tác động của Feature Engineering + Chọn lọc đặc trưng L1 (`50 → 10` cột):**
  - Cải thiện **`Val_AUC` trên 4/5 mô hình** (`GaussianNB +0.0389`, `SVM-RBF +0.0129`, `Random Forest +0.0114`, `Logistic Regression +0.0073`).
  - Cải thiện **`Test_PR_AUC` trên toàn bộ 5/5 mô hình** (`+0.0312` đến `+0.0730`), và cải thiện/giữ vững **`Test_F1` trên toàn bộ 5/5 mô hình** (`SVM-RBF` đạt `F1 = 0.7241`, `Acc = 84.3%`).
- **Kiểm toán tách riêng điểm NGS (`No-NGS Pure Physical Ablation`):** Khi loại hoàn toàn 3 cột `ngs_*` để đo sức mạnh thuần túy của thể trạng & cảm biến 10Hz, nhánh `engineered_no_ngs` tăng **`Val_AUC` từ `0.5753 → 0.6829` (`+0.1076`)** và `Test_AUC` từ `0.6875 → 0.7169` (`+0.0294`).
- Toàn bộ bảng điểm, trọng số đặc trưng, phân tích lỗi FN/FP và báo cáo tổng hợp được xuất tự động tại `artifacts/reports/`, cùng 9 biểu đồ phân tích tại `artifacts/figures/`.

---

## Lộ trình trình bày trước Giảng viên (5 phần mạch lạc)

Cấu trúc mã nguồn và báo cáo được thiết kế đúng theo tiêu chí chấm điểm (*phân tích dữ liệu → xử lý đặc trưng → thuật toán Học máy cơ bản → thuật toán mở rộng → diễn giải & phân tích lỗi*) để sinh viên trình bày nhanh gọn trong 10–15 phút:

1. **Bước 1 — Kiểm toán dữ liệu & Chống rò rỉ (`src/data_pipeline.py`, Hình 1 & Hình 2):**
   - Khẳng định loại bỏ 100% biến tương lai (`FORBIDDEN_LEAKAGE_COLS`: `draft_round`, `draft_overall_pick`, toàn bộ `career_*`, `ap_all_pro_*`, `pro_bowl_*`).
   - Giải thích chuẩn hóa biến mục tiêu `starts_per_season = career_games_started / (2026 - draft_year) >= 6.0` (Hình 1B chứng minh tỷ lệ khóa 2023–2025 đã cân bằng từ `39.4% → 15.0%` thành `31.9% → 25.4%`, loại bỏ thiên lệch thời gian tích lũy).
   - Giải thích lọc nhiễu `32.095` dòng bóng (`BALL`) khỏi 463.189 dòng tracking và xử lý dữ liệu thiếu mang tính cấu trúc (Hình 2).
2. **Bước 2 — Đóng góp kỹ thuật đặc trưng 10Hz & Khử nhiễu vị trí (`src/tracking_extractor.py`, Hình 3, 4 & 5):**
   - Trích xuất 19 đại lượng vật lý hệ SI từ cảm biến 10Hz (bứt tốc 1s đầu, phanh khi đổi hướng góc $\ge 8^\circ$, gia tốc hướng tâm, lực phanh, động năng, công suất đỉnh).
   - Dùng `PositionZScoreTransformer` đặt bên trong `Pipeline` cho **34 đặc trưng thể chất/vật lý** (Hình 4 chứng minh khử *positional confounding* giữa `OL` và `WR` mà không rò rỉ dữ liệu).
   - Minh chứng kiểm toán `No-NGS Ablation`: riêng nhóm thể chất + 10Hz đã đẩy `Val_AUC` tăng **`+0.1076`**.
3. **Bước 3 — Xử lý "Lời nguyền số chiều" bằng Chọn lọc đặc trưng L1 (`src/model_trainer.py`, Hình 6):**
   - Vì $N_{\text{train}} = 408$ khá nhỏ so với 50 đặc trưng, tầng `SelectFromModel(LogisticRegression(l1_ratio=1.0, C=0.1), max_features=18)` tự động nén từ `50 → 10` đặc trưng cốt lõi bên trong từng fold CV.
4. **Bước 4 — So sánh 3 thuật toán Học máy cơ bản vs 2 thuật toán Mở rộng (Hình 7 & Hình 8):**
   - **Tầng Basic (Giáo trình):** `Decision Tree` (chọn `criterion="entropy"` gắn với Information Gain), `Gaussian Naïve Bayes`, `SVM (RBF + Platt Calibration)`.
   - **Tầng Extended (Mở rộng):** `Logistic Regression (ElasticNet / L1)`, `Random Forest`.
   - Đánh giá trên 5-Fold Stratified CV (`scoring="roc_auc"`), tối ưu ngưỡng F1 trên xác suất Out-of-Fold (`cross_val_predict`), rồi mới kiểm tra 1 lần trên Held-Out Test (102 cầu thủ).
5. **Bước 5 — Diễn giải mô hình & Phân tích lỗi tự động (`src/evaluator.py`, Hình 9 & `artifacts/reports/`):**
   - Mở `artifacts/reports/feature_coefficients.csv` chỉ rõ 5 đặc trưng giữ lại (`ngs_final_score`, `ngs_college_production_score`, `age_at_combine`, `z_combine_weight`, `z_forty_explosive_acc_1s`) và xác nhận `draft_year` đã về trọng số `0`.
   - Mở `artifacts/reports/error_analysis.csv` phân tích trực tiếp 4 ca `FN` (bị bỏ sót) và các ca `FP` điển hình theo vị trí thi đấu (`DL: 0.950`, `WR: 0.889`, `TE: 0.867`, `DB: 0.802`, `OL: 0.793`).

---

## Phân tích chuyên sâu các thuật toán & Phương pháp học máy

### 1. Phát biểu bài toán & Đặc thù dữ liệu

- **Bài toán:** Phân loại nhị phân có giám sát (*Supervised Binary Classification*). Nhãn mục tiêu `is_starter` $\in \{0, 1\}$ được chuẩn hóa theo số mùa thi đấu thực tế tại `src/data_pipeline.py`:
  $$\text{starts\_per\_season}_i = \frac{\text{career\_games\_started}_i}{\max(2026 - \text{draft\_year}_i,\; 1)}, \qquad y_i = \mathbb{I}(\text{starts\_per\_season}_i \ge 6.0)$$
- **Bối cảnh thống kê của tập dữ liệu ($N = 510$):**
  - **Cân bằng lớp và cân bằng khóa draft:** Lớp dương (`Starter = 1`) chiếm `149/510 = 29.2%` (`Train`: `119/408 = 29.2%`, `Test`: `30/102 = 29.4%`); tỷ lệ Starter ổn định qua cả 3 khóa (`2023: 31.9%`, `2024: 30.5%`, `2025: 25.4%`).
  - **Phân tách vai trò biến đầu vào hợp lệ:** 15 cột `RAW_COMBINE_COLS` gồm 12 đo đạc thể chất (`RAW_PHYSICAL_COMBINE_COLS`) và 3 điểm đánh giá tiền-draft (`NGS_SCORE_COLS`); tuyệt đối không chứa biến hậu-draft hay biến sự nghiệp (`FORBIDDEN_LEAKAGE_COLS` được kiểm tra cưỡng bức bằng `ValueError` trong `split_dataset`).
  - **Tỷ lệ mẫu/chiều thấp & đa cộng tuyến:** Tập huấn luyện có $N_{\text{train}} = 408$ mẫu với 50 đặc trưng sau biến đổi trước chọn lọc, nhiều cặp đặc trưng vật lý có tương quan $r = 0.85\text{–}0.93$ (Hình 5B).

---

### 2. Các thuật toán Trích xuất đặc trưng, Tiền xử lý & Chọn lọc đặc trưng

#### 2.1. Trích xuất động học & cơ sinh học từ chuỗi thời gian 10Hz (`src/tracking_extractor.py`)
Từ dữ liệu cảm biến tần số 10Hz ($\Delta t = 0.1\text{ s}$), thuật toán lọc bỏ thực thể `BALL`, sắp xếp ổn định theo `(nfl_id, event_id, ts)` và tính các đại lượng hệ SI:
- **Gia tốc dọc có dấu và phanh:** $a_{\text{long}}(t) = \frac{v(t) - v(t-\Delta t)}{\Delta t}$ (đặt bằng $0$ tại khung đầu mỗi sự kiện); độ giảm tốc $a_{\text{decel}}(t) = \max(0, -a_{\text{long}}(t))$.
- **Động học góc đổi hướng (xử lý vòng tròn $360^\circ$):**
  $$\Delta\theta(t) = \min\big(|\theta_t - \theta_{t-1}|,\; 360^\circ - |\theta_t - \theta_{t-1}|\big), \quad \omega(t) = \frac{\Delta\theta_{\text{rad}}(t)}{\Delta t}$$
  Khung hình đổi hướng gắt (*cut*) thỏa $\Delta\theta \ge 8^\circ$ và $v \ge 1.0\text{ m/s}$, cho ra `cut_decel_mps2` và gia tốc hướng tâm $a_c = v \cdot \omega$.
- **Cửa sổ bứt tốc 1 giây đầu (`frame_idx < 10`):** Đo gia tốc bứt tốc xuất phát chung và riêng trong bài `FORTY_YARD_DASH` (`forty_explosive_acc_1s`).
- **7 đặc trưng cơ sinh học kết hợp khối lượng $m$ (kg):** Động năng $E_k = \frac{1}{2}mv^2$, lực phanh $F_{\text{brake}} = m \cdot a_{\text{decel}}$, lực bứt tốc 1s $F_{1\text{s}} = m \cdot a_{1\text{s},\max}$, công suất đỉnh $P_{\text{peak}} = m \cdot a_{\max} \cdot v_{95}$ và động lượng $p_{\max} = m \cdot v_{\max}$.

#### 2.2. Chuẩn hóa Z-Score nội vị trí & Chọn lọc đặc trưng L1 chống rò rỉ (`src/data_pipeline.py`, `src/model_trainer.py`)
- **`PositionZScoreTransformer` (chỉ áp dụng cho 34 đặc trưng thể chất & vật lý):**
  1. `fit(X_train_fold)`: Học trung vị $\text{med}_{g,j}$, trung bình $\mu_{g,j}$ và độ lệch chuẩn $\sigma_{g,j}$ riêng theo từng vị trí $g \in \{\text{DB, DL, OL, TE, WR}\}$.
  2. `transform(X)`: Điền khuyết nội vị trí và tính $z_{i,j} = \frac{x_{i,j} - \mu_{g(i),j}}{\max(\sigma_{g(i),j},\; 10^{-6})}$.
  3. 3 cột `NGS_SCORE_COLS` (vốn đã được NFL chấm trên thang 50–99 theo vị trí) cùng 8 cột `CONTEXT_COLS` đi qua `SimpleImputer(median) + StandardScaler()` để tránh chuẩn hóa chồng chéo.
- **Tầng Chọn lọc đặc trưng L1 (`SelectFromModel` trong nhánh `engineered`):**
  - Đặt ngay sau `preprocessor` và trước `classifier` bên trong `Pipeline`:
    `SelectFromModel(LogisticRegression(solver="saga", C=0.1, l1_ratio=1.0, class_weight="balanced"), max_features=18)`.
  - Tự động rút gọn `50 → 10` đặc trưng có độ phân tách cao nhất bên trong từng fold CV, giải quyết triệt để lời nguyền số chiều và giúp cả các mô hình cơ bản (`GaussianNB`, `SVM-RBF`, `DecisionTree`) cải thiện rõ rệt so với `baseline`.
- **Phân tập phân tầng kép (`split_dataset`):** Chia 80/20 (408 Train / 102 Test) theo khóa ghép `combine_position + "_" + is_starter`.

---

### 3. Chi tiết 5 Thuật toán Học máy (3 Cơ bản + 2 Mở rộng — `src/model_trainer.py`)

#### Tầng Basic — 3 Thuật toán cốt lõi trong học phần Học máy cơ bản

##### 3.1. Decision Tree Classifier — Cây quyết định (`criterion ∈ {entropy, gini}`)
- **Cơ sở toán học:** Phân hoạch đệ quy không gian đặc trưng $x_j \le \tau$ theo **Information Gain (Entropy)** (nền tảng của ID3/C4.5) hoặc **Gini Impurity** (CART) có trọng số lớp `balanced`:
  $$H(t) = -\sum_{k \in \{0, 1\}} p_{t,k}\log_2 p_{t,k}, \qquad IG = H(t) - \frac{W_L}{W_t}H(t_L) - \frac{W_R}{W_t}H(t_R)$$
- **Không gian tinh chỉnh:** `criterion` $\in \{\text{"entropy"}, \text{"gini"}\}$, `max_depth` $\in \{2, 3, 4\}$, `min_samples_leaf` $\in \{10, 15, 25\}$.
- **Kết quả & Nhận xét:** `GridSearchCV` tự động chọn **`criterion="entropy"`, `max_depth=3`** trên cả hai bộ đặc trưng; nhánh `engineered` tăng `Test_AUC` từ `0.8155 → 0.8294` (`+0.0139`) và `Test_PR_AUC` từ `0.6172 → 0.6484`.

##### 3.2. Gaussian Naïve Bayes — Phân loại Xác suất
- **Cơ sở toán học:** Áp dụng định lý Bayes với giả định độc lập có điều kiện và phân phối chuẩn trên từng đặc trưng liên tục $x_j$:
  $$P(y = k \mid \mathbf{x}) \propto P(y = k)\prod_{j=1}^{p} \mathcal{N}\big(x_j \mid \mu_{k,j},\; \sigma_{k,j}^2 + \epsilon_{\text{smooth}}\big)$$
- **Không gian tinh chỉnh:** `var_smoothing` $\in \{10^{-9}, 10^{-6}, 10^{-4}, 10^{-2}, 10^{-1}, 0.5\}$ giúp ổn định phương sai của các cột nhị phân (One-Hot / cờ thiếu dữ liệu).
- **Kết quả & Nhận xét:** Là mô hình hưởng lợi **mạnh nhất** từ tầng chọn lọc đặc trưng L1 (do loại bỏ bớt biến đa cộng tuyến vi phạm giả định độc lập): `Val_AUC` tăng `+0.0389` (`0.7767 → 0.8156`), `Test_AUC` tăng `+0.0394` (`0.8060 → 0.8454`), `Test_PR_AUC` tăng `+0.0730` (`0.6941 → 0.7671`).

##### 3.3. Support Vector Machine nhân RBF + Hiệu chỉnh xác suất (`SVC` + `CalibratedClassifierCV`)
- **Cơ sở toán học:** Tìm siêu phẳng lề cực đại mềm trong không gian nhân Gaussian RBF $K(\mathbf{x}, \mathbf{x}') = \exp(-\gamma\|\mathbf{x} - \mathbf{x}'\|_2^2)$:
  $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \; \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{i=1}^{N} \alpha_{y_i}\xi_i \quad \text{s.t.} \quad y_i'(\mathbf{w}^\top \phi(\mathbf{x}_i) + b) \ge 1 - \xi_i,\; \xi_i \ge 0$$
  Đầu ra margin được hiệu chỉnh sang xác suất bằng **Platt Scaling** (`CalibratedClassifierCV(cv=3, ensemble=False)`).
- **Không gian tinh chỉnh:** `C` $\in \{0.3, 1.0, 3.0\}$, `gamma` $\in \{\text{"scale"}, 0.01, 0.03\}$.
- **Kết quả & Nhận xét:** Trên nhánh `engineered`, SVM-RBF đạt `Val_AUC = 0.8130` (`+0.0129`), `Test_AUC = 0.8403`, đồng thời dẫn đầu toàn bộ 10 pipeline về **`Test_F1 = 0.7241`** (`Precision = 0.7500`, `Recall = 0.7000`, `Accuracy = 84.31%`).

#### Tầng Extended — 2 Thuật toán mở rộng cho dữ liệu bảng

##### 3.4. Logistic Regression điều chuẩn ElasticNet / L1 (`solver="saga"`) — Mô hình Vô địch
- **Cơ sở toán học:** Cực tiểu hóa Log-Loss có trọng số lớp kết hợp phạt $L_1 / L_2$:
  $$\min_{\mathbf{w}, b} \; \sum_{i=1}^{N} \alpha_{y_i}\log\big(1 + \exp(-y_i'(\mathbf{w}^\top \mathbf{x}_i + b))\big) + \frac{1}{C}\left[\rho \|\mathbf{w}\|_1 + \frac{1 - \rho}{2}\|\mathbf{w}\|_2^2\right]$$
- **Không gian tinh chỉnh:** `C` $\in \{0.03, 0.05, 0.1, 0.3, 1.0\}$, `l1_ratio` $\in \{0.0, 0.5, 1.0\}$.
- **Kết quả tối ưu & Diễn giải:** Đạt `Val_AUC = 0.8281 ± 0.0343` (#1), `Test_AUC = 0.8477` (#1), `Test_PR_AUC = 0.7745` (#1), `Overfit_Gap = 0.0129` (thấp nhất). Sau chọn lọc L1 và ElasticNet (`C=0.03, l1_ratio=0.5`), mô hình chỉ sử dụng đúng **5 đặc trưng có trọng số khác 0**:
  - `ngs_final_score` (`+0.6192`) và `ngs_college_production_score` (`+0.3647`)
  - `age_at_combine` (`-0.1542` — cầu thủ trẻ hơn có biên độ phát triển tốt hơn)
  - `z_combine_weight` (`+0.1266` — thể hình chuẩn hóa nội vị trí)
  - `z_forty_explosive_acc_1s` (`+0.0438` — gia tốc bứt tốc 1 giây đầu từ cảm biến 10Hz)
  - *(Cột `draft_year` bị nén về đúng `0.0000`, chứng minh biến mục tiêu `starts_per_season` đã triệt tiêu thiên lệch khóa draft).*

##### 3.5. Random Forest Classifier (`n_estimators=200`)
- **Cơ sở toán học:** Tập hợp 200 cây CART huấn luyện trên mẫu bootstrap kèm chọn ngẫu nhiên tập con đặc trưng tại mỗi nút chia, đầu ra là trung bình xác suất lá $\hat{p}(\mathbf{x}) = \frac{1}{200}\sum_{b=1}^{200}\hat{p}_b(\mathbf{x})$.
- **Không gian tinh chỉnh:** `max_depth` $\in \{3, 4, 6\}$, `min_samples_leaf` $\in \{5, 10, 15\}$.
- **Kết quả & Nhận xét:** Khi kết hợp chọn lọc L1, `Random Forest` giảm mạnh độ quá khớp (`Train_AUC` từ `0.9606` xuống `0.8872`, chọn cây nông `max_depth=3, min_samples_leaf=15`), đạt **`Val_AUC = 0.8240`** (`+0.0114`), **`Val_F1 = 0.6496`** (#1) và **`Test_AUC = 0.8463`** (#2).

---

### 4. Tinh chỉnh ngưỡng OOF, Kiểm định giải thích & Phân tích lỗi

1. **OOF Threshold Tuning (`find_optimal_f1_threshold`):** Dự đoán xác suất ngoài mẫu bằng `cross_val_predict(..., cv=5, method="predict_proba")` và quét 56 ngưỡng $t \in [0.20, 0.75]$ để tối đa hóa $F_1$ mà không chạm tập Test.
2. **Tuyển chọn mô hình (`select_best_model_row`):** Chọn nghiêm ngặt theo `Val_AUC` (phá hòa bằng `Val_F1`).
3. **Diễn giải & Phân tích lỗi tự động (`src/evaluator.py`):**
   - `feature_coefficients.csv`: Xuất danh sách trọng số khác 0 của mô hình vô địch.
   - `permutation_importance` (`n_repeats=20`, Hình 9B): Xác nhận tác động của từng đặc trưng theo mức sụt giảm ROC-AUC.
   - `error_analysis.csv`: Liệt kê chi tiết `FN = 4` cầu thủ đá chính bị bỏ sót (`Caleb Rogers`, `Tyler Steen`, `Craig Woodson`, `Chamarri Conner` — đều có điểm NGS thấp `63–68` nhưng vượt kỳ vọng) và nhóm `FP` (điểm NGS cao `76–81` nhưng ít đá chính do chấn thương/cạnh tranh vị trí).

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
python main.py --plots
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
├── main.py                      # Điểm chạy chính: huấn luyện 10 pipeline, kiểm toán ablation, báo cáo
├── requirements.txt             # Danh sách thư viện Python 3.13 cố định phiên bản
├── README.md                    # Tài liệu kỹ thuật, phân tích thuật toán & lộ trình thuyết trình
├── .gitignore                   # Bỏ qua .venv, cache, file tạm khi đẩy lên GitHub
├── src/                         # Mã nguồn backend cốt lõi (tên hàm tiếng Việt dễ đọc, 0 comment)
│   ├── tracking_extractor.py    # Trích xuất 19 đặc trưng vật lý từ 463.189 dòng cảm biến 10Hz
│   ├── data_pipeline.py         # Chống rò rỉ, chuẩn hóa target starts/season, PositionZScoreTransformer
│   ├── model_trainer.py         # 3 Basic + 2 Extended, lọc L1 SelectFromModel, GridSearchCV 5-fold, OOF
│   ├── evaluator.py             # Chọn mô hình tốt nhất, trọng số L1, phân tích lỗi FN/FP & xuất báo cáo
│   └── visualizer.py            # Vẽ toàn bộ 9 biểu đồ phân tích và sơ đồ kiến trúc bằng tiếng Việt
├── data/
│   ├── raw/                     # Dữ liệu gốc (4 file CSV)
│   └── processed/               # Dữ liệu đã xử lý & cache tracking features
├── artifacts/
│   ├── models/                  # 10 pipeline mô hình đã huấn luyện (.joblib)
│   ├── reports/                 # Bảng điểm, dự đoán Test, trọng số L1, phân tích lỗi FN/FP & evaluation_report.md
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

- `python main.py`: Chạy toàn bộ pipeline huấn luyện 10 mô hình + kiểm toán No-NGS + in bảng điểm, trọng số và lưu 5 file báo cáo tại `artifacts/reports/`.
- `python main.py --plots`: Chạy đầy đủ như trên và xuất thêm 9 biểu đồ vào `artifacts/figures/`.
- `python main.py --recompute`: Bỏ qua cache `data/processed/tracking_features.csv` và tính lại toàn bộ đặc trưng vật lý từ 463.189 dòng cảm biến 10Hz trong `data/raw/combine_tracking.csv`.
