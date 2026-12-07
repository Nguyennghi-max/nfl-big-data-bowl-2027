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
