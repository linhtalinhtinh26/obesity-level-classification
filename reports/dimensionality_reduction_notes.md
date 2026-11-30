# Ngày 4 — PCA và TruncatedSVD

## Phạm vi và nền triển khai

Nhánh `feat/pca-svd-reduction` được tạo từ `feat/issue-6-split-validation`, commit
`512784b`, sau khi xác nhận working tree sạch và nhánh mới chưa tồn tại.
Không chuyển sang main, không sửa API Issue #2–#6, không commit/push hoặc thao tác PR.
Chỉ triển khai giảm chiều, chưa huấn luyện classifier, K-Means hay hồi quy score.

Đã đọc kiến trúc, kế hoạch, loader, preprocessing, split validation, ghi chú Issue #6
và các tests liên quan. Dùng đúng API `load_features_target()`,
`load_saved_positions()`, `transform_split()`; không tạo lại phép chia ngẫu nhiên.

## File và cách chạy

- `src/dimensionality_reduction.py`: API tạo reducer, giảm chiều train/validation,
  chạy ba split, xuất bảng/hình và CLI.
- `tests/test_dimensionality_reduction.py`: 13 tests dùng fixture, không cần Kaggle.
- `notebooks/02_preprocessing_reduction.ipynb`: trình bày tiếng Việt và tái tạo kết quả;
  lưu không có output nhúng lớn. Chọn kernel `.venv` Python 3.11 rồi Run All.
- `outputs/tables/reduction_summary.csv`: 6 dòng = 3 split × 2 phương pháp.
- `outputs/tables/reduction_variance.csv`: 60 dòng = 6 cấu hình × 10 thành phần.
- `outputs/figures/reduction_*.png`: 10 hình, không có ma trận từng mẫu.

Chạy từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -B -m src.dimensionality_reduction
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

CLI cho phép chỉ định `--input`, `--positions-dir`, `--tables-dir`, `--figures-dir`.
Thiếu `data/train.csv` sẽ báo hướng dẫn tải Kaggle và xem `data/README.md`.
Sai checksum sẽ dừng, không tự chuyển newline, đổi metadata hoặc chia lại.

## Luồng xử lý và thiết kế API

1. Nạp `train.csv`, tách X gồm đúng 16 đặc trưng và y; không đưa id hoặc nhãn vào X.
2. Đọc ba file vị trí cùng metadata Issue #6; xác minh checksum và partition bằng API hiện có.
3. Lấy dữ liệu bằng `.iloc`, giữ nguyên thứ tự mẫu.
4. Mỗi split gọi `transform_split()` mới: imputer/encoder/scaler chỉ fit train.
5. Dùng cùng đầu vào đã preprocessing cho PCA và SVD, không thêm scaler thứ hai.
6. Mỗi reducer chỉ fit train, rồi transform cả train và validation; y không phải đầu vào API fit.
7. Xuất bảng nhỏ và hình, kiểm tra lại checksum nguồn/split; ma trận chỉ ở RAM.

`build_reducer(method, n_components, random_state=42)` trả reducer chưa fit.
`reduce_split(X_train, X_validation, method, n_components, random_state=42)` trả
`(reducer, train_reduced, validation_reduced, variance_table)`. Hai DataFrame trả
về giữ nguyên index, có cột `pca_1...` hoặc `svd_1...`; ndarray/sparse trả ndarray.
Các tên/thứ tự cột DataFrame train/validation phải khớp trước khi fit.

API từ chối ma trận rỗng/sai chiều/phi số, NaN/Inf, ID/nhãn trong DataFrame, số
thành phần sai kiểu/không dương/quá lớn và train không có phương sai hữu hạn dương.
PCA hiện yêu cầu dense; SVD hỗ trợ dense hoặc sparse. Không tự densify sparse PCA.

Ví dụ sau preprocessing (không đưa y vào lời gọi):

```python
from src.dimensionality_reduction import reduce_split
reducer, train_reduced, validation_reduced, variance = reduce_split(
    train_processed, validation_processed, "pca", n_components=10
)
# Dữ liệu mới dùng lại đúng preprocessor rồi reducer.transform; không fit lại.
```

`run_experiments()` trả `summary`, `variance`, `artifacts`. Artifact tại khóa
`(split, method)` có preprocessor/reducer đã fit cùng hai ma trận và y căn chỉnh
để mô hình sau dùng trong RAM. Không lưu model hoặc toàn bộ ma trận lên Git.
Notebook có thêm minh họa 80/20 trước khi chạy chung; các fit này đều chỉ dùng train.

## Số chiều và sự khác nhau giữa PCA/SVD

Chọn `ceil(d/3)`, với d là số chiều sau preprocessing; chặn bằng giới hạn hợp lệ.
PCA dùng giới hạn bảo thủ `min(n_train - 1, d)` do centering; SVD dùng
`min(n_train, d)` và cần ít nhất hai cột. Không hứa mọi thành phần có phương sai
dương nếu ma trận thiếu rank. Với dữ liệu này d=30, cả hai chọn 10 thành phần.

- PCA dùng `svd_solver="full"`, không whiten; có trừ mean train.
- TruncatedSVD dùng `algorithm="randomized"`, `random_state=42`, không centering.
- Seed không có tác động ngẫu nhiên lên PCA full hiện tại nhưng vẫn giữ API thống nhất.
- Sáu thành phần đầu nằm trong biểu diễn 10 chiều. Nếu mục tiêu 1/3 nhỏ hơn 6
  nhưng train cho phép 6, mã chỉ fit thêm biểu diễn 6 chiều để vẽ 80/20; không đổi
  mục tiêu 1/3 trong bảng. Nếu giới hạn nhỏ hơn 6 thì không vẽ cặp không tồn tại.

PCA tìm hướng có phương sai quanh mean lớn nhất. SVD tối ưu xấp xỉ ma trận chưa
center nên hướng đầu có thể chịu ảnh hưởng của mean, nhất là one-hot 0/1 chưa scale.
Explained variance ratio của SVD là phương sai của phép chiếu so với tổng phương
sai đầu vào; không phải trực tiếp tỷ lệ bình phương singular value/năng lượng.
Vì thứ tự singular value không đồng nghĩa thứ tự phương sai sau bỏ mean, tỷ lệ
riêng của các thành phần SVD không bắt buộc giảm đều. Cộng dồn phải không giảm.
Không coi hai đại lượng PCA/SVD hoàn toàn tương đương hoặc chọn mô hình chỉ vì EVR cao.

## Kết quả dữ liệu thực

Nguồn có 20.758 dòng, 16 đặc trưng; checksum trước/sau:
`fec835cc642ffbc3274a026abfe465d0aaceedfe2f7b35d987029f676d7dae6d`.
Phiên bản chạy: Python 3.11.9, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1.

| Split | Train | Validation | Trước/sau giảm chiều | PCA EVR 10 chiều | SVD EVR 10 chiều |
|---|---:|---:|---|---:|---:|
| 80/20 | 16.606 | 4.152 | 30 → 10 | 91,8175% | 90,3210% |
| 70/30 | 14.530 | 6.228 | 30 → 10 | 91,8276% | 90,3387% |
| 60/40 | 12.454 | 8.304 | 30 → 10 | 91,8288% | 90,3324% |

Trong split 80/20, sáu thành phần đầu PCA giải thích 75,8995% phương sai train,
SVD 68,9049%. Bổ sung lên 10 thành phần tăng mức phương sai được giải thích.
Các split có kết quả tổng gần nhau trong thí nghiệm này, không phải bằng chứng
thống kê về sự ổn định trên mọi dữ liệu hoặc hiệu quả mô hình.

Giảm 2/3 số chiều không nghĩa là mất 2/3 thông tin, còn EVR 91,8% không có nghĩa
Accuracy 91,8%. Tín hiệu phân biệt lớp có thể nằm ở hướng phương sai nhỏ; chưa có
kết quả mô hình để kết luận full/PCA/SVD tốt nhất.

## Cách đọc bảng và hình

`reduction_summary.csv` ghi phương pháp, split, seed, kích thước hai tập, 16 cột
thô/30 cột preprocessing/10 thành phần, tỷ lệ chiều, EVR tổng và sáu chiều đầu,
solver, checksum nguồn/vị trí/code preprocessing và phiên bản thư viện.
Các cột timing bổ sung ghi riêng fit và transform, theo phương pháp đo bên dưới.
`reduction_variance.csv` ghi từng thành phần, EVR riêng và EVR cộng dồn trên train.
Không dùng phương sai hoặc nhãn validation để chọn số thành phần.

Mỗi phương pháp có 5 hình:

- Ba scatter train 80/20: cặp 1–2, 3–4 và 5–6; toàn bộ mẫu train được vẽ.
- Một đường EVR từng thành phần cho cả ba split.
- Một đường EVR cộng dồn cho cả ba split.

Các hình có tiêu đề, nhãn trục, chú giải, 150 dpi. Bảy nhãn chỉ dùng để tô màu sau
fit; trục thành phần không còn đơn vị kg/m. Hình minh họa có nhiều màu chồng lấn,
không tạo bảy cụm tách biệt hoàn toàn. Không suy diễn quan hệ nhân quả hoặc độ chính xác.
Đường ba split có thể gần như trùng nhau; bảng số cung cấp độ chính xác chi tiết hơn.

## Kiểm thử và giới hạn

13 tests giảm chiều kiểm tra số chiều, index, hữu hạn, tái lập, giới hạn, schema, dữ liệu
hằng, sparse SVD, centering, tham số chỉ học từ train, công thức EVR và luồng
preprocessing/split/export bằng fixture 70 dòng. Đổi validation cực trị không đổi
components hoặc tham số PCA/SVD; đầu vào được bảo toàn. Sửa file split tạm gây
lỗi checksum, không có fallback chia lại. Không cần Kaggle khi chạy tests.

Toàn bộ tests sau bổ sung timing: **53 PASS / 0 FAIL / 0 ERROR** (40 tests nền + 13 tests giảm chiều).
CLI dữ liệu thực đã chạy thành công cho cả ba split, tạo đúng hai bảng và 10 hình.
Notebook được chạy bằng kernel .venv; kết quả Run All và kiểm tra file được báo
trong bàn giao, notebook lưu không nhúng output lớn.

Giới hạn: chưa kiểm thử máy/phiên bản khác; seed không bảo đảm kết quả bitwise
trên mọi môi trường. PCA/SVD là tuyến tính; ảnh 2D có thể che cấu trúc ở chiều
khác. Centring và trọng số tương đối của numeric/one-hot ảnh hưởng kết quả; không
thay đổi pipeline đồng đội. Checksum chỉ nhận diện dữ liệu local, không xác thực
độc lập nguồn Kaggle. PR #10/#11 chưa merge không thuộc phạm vi nhiệm vụ này.

## Bổ sung Issue #12 / PR #22 — Unicode và thời gian xử lý

Notebook đã được khôi phục tiếng Việt đúng Unicode, lưu UTF-8 và giữ nguyên
16 cell/8 code cell, không có ký tự `?` thay dấu hoặc ký tự replacement U+FFFD.
Cả Markdown, chú thích và thông báo lỗi/print đều được khôi phục; notebook không
lưu output dài. Phương sai, split và thuật toán không thay đổi.

### Phương pháp đo timing

Dùng `time.perf_counter()` ngay trước/sau ba lời gọi độc lập:

- `fit_seconds`: thời gian `reducer.fit(train_values)`.
- `transform_train_seconds`: thời gian `reducer.transform(train_values)`.
- `transform_validation_seconds`: thời gian `reducer.transform(valid_values)`.
- `reduction_total_seconds`: tổng ba khoảng trên, không phải wall time toàn chương trình.

Đơn vị là giây. `timing_clock=perf_counter`, `timing_repeats=1`: mỗi cấu hình được
đo một lượt trong một lần `run_experiments()`. Không dùng số giả định hoặc số từ
mock tests cho báo cáo. CLI và Run All đều chạy dữ liệu thật; CSV cuối cùng là
kết quả lượt Run All. Phần minh họa PCA 80/20 trong notebook không cộng vào bảng.

Không tính đọc CSV, kiểm tra checksum/đầu vào, preprocessing, chuyển DataFrame,
kiểm tra phương sai, vẽ hình hoặc ghi file. Fit của sklearn có thể tự thực hiện
phép chiếu nội bộ; chi phí đó vẫn thuộc lời gọi fit, không cố tách khỏi thuật toán.
Không thay đổi cấu hình solver hoặc kiểm soát lại số luồng BLAS.

Tuple API vẫn có bốn phần tử. Timing được gắn ở `reducer.reduction_timing_`,
không thêm cột vào bảng variance hay thay đổi ma trận reduced. `run_experiments()`
chỉ thêm bốn cột thời gian và hai cột mô tả phép đo vào summary.

Timing phụ thuộc tải máy, cache, lập lịch hệ điều hành và thư viện tính toán.
Đây không phải benchmark nhiều lượt có warm-up; không dùng một lượt để kết luận
PCA/SVD luôn nhanh hơn. Lần chạy lại sẽ thay số timing, còn seed và phương sai
vẫn được kiểm chứng như trước.

Hai tests mới kiểm tra số đo thực hữu hạn/không âm và ba khoảng đo bằng đồng hồ
giả có kiểm soát. Test tích hợp kiểm tra đủ sáu cặp split/phương pháp, đúng schema
summary và các cột timing xuất CSV; đồng hồ giả chỉ dùng trong unit test.

### Số đo thực tế của lượt Run All bàn giao

| Split | Phương pháp | Fit (s) | Transform train (s) | Transform validation (s) | Tổng (s) |
|---|---|---:|---:|---:|---:|
| 80/20 | PCA | 0,021256200 | 0,007540500 | 0,001268800 | 0,030065500 |
| 80/20 | TruncatedSVD | 0,064285700 | 0,001183800 | 0,000616400 | 0,066085900 |
| 70/30 | PCA | 0,022899400 | 0,002452400 | 0,001721100 | 0,027072900 |
| 70/30 | TruncatedSVD | 0,077646300 | 0,001574700 | 0,001039900 | 0,080260900 |
| 60/40 | PCA | 0,015187100 | 0,001326200 | 0,000945900 | 0,017459200 |
| 60/40 | TruncatedSVD | 0,037279500 | 0,001084900 | 0,001264300 | 0,039628700 |

Trong lượt này tổng thời gian nằm trong khoảng 0,0174592–0,0802609 giây;
PCA 60/40 thấp nhất và SVD 70/30 cao nhất. Đây chỉ là quan sát một lượt đo,
không phải bằng chứng ưu thế tốc độ trên mọi môi trường hoặc kích thước dữ liệu.
Các cấu hình vẫn giảm 30 xuống 10 chiều; PCA giữ khoảng 91,82% phương sai train,
SVD khoảng 90,32–90,34%, không có thay đổi kết luận về phương sai.

Run All: PASS cho 8 code cell, đủ 10 hình và timing cả sáu cấu hình; kiểm tra
thiếu CSV cũng PASS. Tệp notebook lưu không output lớn, không còn dấu hỏi hỏng
tiếng Việt; các kiểm tra checksum và phạm vi file nằm trong báo cáo bàn giao.
