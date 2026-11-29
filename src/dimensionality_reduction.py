"""PCA/TruncatedSVD học từ train, dùng lại split và preprocessing Issue #5–#6."""

import argparse
import math
import platform
from numbers import Integral
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD

from .data_loader import LABELS, TARGET
from .preprocessing import load_features_target, transform_split
from .split_validation import SEED, SPLITS, file_sha256, load_saved_positions

METHODS = ("pca", "svd")


def build_reducer(method, n_components, random_state=SEED):
    """Tạo reducer chưa fit; PCA trừ trung bình, SVD giữ nguyên gốc tọa độ.

    PCA dùng full SVD để ổn định; TruncatedSVD dùng randomized với seed cố định.
    Giới hạn theo kích thước train được kiểm tra ở reduce_split trước fit.
    """
    if method not in METHODS:
        raise ValueError("method must be 'pca' or 'svd'")
    if isinstance(n_components, bool) or not isinstance(n_components, Integral) or n_components < 1:
        raise ValueError("n_components must be a positive integer")
    if method == "pca":
        return PCA(n_components=int(n_components), svd_solver="full", random_state=random_state)
    return TruncatedSVD(n_components=int(n_components), algorithm="randomized", random_state=random_state)


def _validate_matrix(matrix, name):
    """Kiểm tra ma trận số thực hai chiều hữu hạn, không nhận ID/nhãn trong DataFrame."""
    if isinstance(matrix, pd.DataFrame):
        if not matrix.columns.is_unique or any(c in matrix.columns for c in ("id", TARGET)):
            raise ValueError(f"{name} contains duplicate columns, id or target")
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in matrix.dtypes):
            raise ValueError(f"{name} must contain numeric features only")
    values = matrix if sparse.issparse(matrix) else np.asarray(matrix)
    if values.ndim != 2 or not all(values.shape):
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    data = values.data if sparse.issparse(values) else values
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains NaN or Infinity")
    return values


def component_limit(method, n_samples, n_features):
    """Trả giới hạn bảo thủ: PCA theo rank sau centering, SVD theo kích thước ma trận."""
    if method not in METHODS:
        raise ValueError("Unknown reduction method")
    if n_samples < 2 or n_features < 1 or (method == "svd" and n_features < 2):
        raise ValueError("Insufficient samples or features for reduction")
    return min(n_samples - 1 if method == "pca" else n_samples, n_features)


def reduce_split(X_train, X_validation, method, n_components, random_state=SEED):
    """Fit chỉ X_train, trả (reducer, train_reduced, validation_reduced, variance_table).

    Không nhận y, không scale thêm. DataFrame đầu ra giữ index của từng tập;
    đầu vào ndarray/sparse trả ndarray. Hai DataFrame phải có cùng thứ tự cột.
    Phương sai train bằng 0 bị từ chối vì explained variance ratio không xác định.
    reducer.reduction_timing_ ghi giây thực đo fit/transform bằng perf_counter;
    không tính preprocessing, kiểm tra đầu vào hoặc đóng gói DataFrame.
    """
    reducer = build_reducer(method, n_components, random_state)
    train_values = _validate_matrix(X_train, "X_train")
    valid_values = _validate_matrix(X_validation, "X_validation")
    if isinstance(X_train, pd.DataFrame) != isinstance(X_validation, pd.DataFrame):
        raise ValueError("Train and validation must use the same container type")
    if isinstance(X_train, pd.DataFrame) and not X_train.columns.equals(X_validation.columns):
        raise ValueError("Train/validation feature names and order must match")
    if train_values.shape[1] != valid_values.shape[1]:
        raise ValueError("Train/validation feature dimensions must match")
    limit = component_limit(method, *train_values.shape)
    if n_components > limit:
        raise ValueError(f"n_components exceeds {method} limit {limit}")
    if method == "pca" and (sparse.issparse(train_values) or sparse.issparse(valid_values)):
        raise ValueError("This PCA API requires dense input; use SVD for sparse matrices")
    if sparse.issparse(train_values):
        total_variance = float(np.sum(np.asarray(train_values.multiply(train_values).mean(axis=0))
                                      - np.asarray(train_values.mean(axis=0)) ** 2))
    else:
        total_variance = float(np.var(train_values, axis=0).sum())
    if not np.isfinite(total_variance) or total_variance <= 0:
        raise ValueError("Train must have positive finite total variance")
    # Dùng cùng API transform cho hai tập; validation không tham gia fit.
    fit_start = perf_counter()
    reducer.fit(train_values)
    fit_seconds = perf_counter() - fit_start
    train_start = perf_counter()
    train_reduced = reducer.transform(train_values)
    transform_train_seconds = perf_counter() - train_start
    validation_start = perf_counter()
    valid_reduced = reducer.transform(valid_values)
    transform_validation_seconds = perf_counter() - validation_start
    # Giữ nguyên tuple API; timing chỉ gắn vào reducer, không lẫn vào bảng phương sai.
    reducer.reduction_timing_ = {
        "fit_seconds": fit_seconds,
        "transform_train_seconds": transform_train_seconds,
        "transform_validation_seconds": transform_validation_seconds,
        "reduction_total_seconds": fit_seconds + transform_train_seconds + transform_validation_seconds,
    }
    ratio = np.asarray(reducer.explained_variance_ratio_)
    cumulative = np.cumsum(ratio)
    if (not np.isfinite(train_reduced).all() or not np.isfinite(valid_reduced).all()
            or not np.isfinite(ratio).all() or np.any(ratio < -1e-10)
            or np.any(ratio > 1 + 1e-10) or cumulative[-1] > 1 + 1e-8):
        raise ValueError("Invalid reduced values or explained variance")
    if train_reduced.shape[1] != n_components or valid_reduced.shape[1] != n_components:
        raise ValueError("Reducer did not produce the requested number of components")
    if isinstance(X_train, pd.DataFrame):
        names = [f"{method}_{i}" for i in range(1, n_components + 1)]
        train_reduced = pd.DataFrame(train_reduced, index=X_train.index, columns=names)
        valid_reduced = pd.DataFrame(valid_reduced, index=X_validation.index, columns=names)
    variance = pd.DataFrame({"component": np.arange(1, n_components + 1),
                             "explained_variance_ratio": ratio,
                             "cumulative_explained_variance_ratio": cumulative})
    return reducer, train_reduced, valid_reduced, variance


def _save_figure(figure, path):
    """Lưu hình PNG rõ nhãn ở 150 dpi và đóng figure để không giữ bộ nhớ."""
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_reduction(result, figures_dir):
    """Vẽ cặp thành phần train 80/20 và phương sai train ba split; y chỉ dùng tô màu."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for method in METHODS:
        example = result["artifacts"][("80_20", method)]
        coordinates = example.get("visual_train", example["train_reduced"])
        labels = example["y_train"]
        if not coordinates.index.equals(labels.index):
            raise ValueError("Plot labels must align with reduced sample indexes")
        for first in (0, 2, 4):
            if first + 1 >= coordinates.shape[1]:
                continue
            figure, axis = plt.subplots(figsize=(10, 6))
            for label, color in zip(LABELS, plt.get_cmap("tab10").colors):
                selected = labels == label
                axis.scatter(coordinates.loc[selected].iloc[:, first],
                             coordinates.loc[selected].iloc[:, first + 1],
                             s=7, alpha=0.45, color=color, label=label, rasterized=True)
            axis.set(title=f"{method.upper()} — Train 80/20 (nhãn chỉ dùng tô màu)",
                     xlabel=f"Thành phần {first + 1}", ylabel=f"Thành phần {first + 2}")
            axis.legend(fontsize=8, markerscale=2)
            path = figures_dir / f"reduction_{method}_components_{first + 1}_{first + 2}_80_20.png"
            _save_figure(figure, path)
            paths.append(path)
        for column, suffix, ylabel in (
            ("explained_variance_ratio", "variance_ratio", "Tỷ lệ phương sai giải thích (train)"),
            ("cumulative_explained_variance_ratio", "cumulative_variance", "Tỷ lệ phương sai cộng dồn (train)"),
        ):
            figure, axis = plt.subplots(figsize=(9, 5))
            for split in SPLITS:
                table = result["variance"].query("method == @method and split == @split")
                axis.plot(table["component"], table[column], marker="o", label=split.replace("_", "/"))
            axis.set(title=f"{method.upper()} — {ylabel}", xlabel="Số thứ tự thành phần", ylabel=ylabel)
            axis.set_ylim(bottom=0)
            axis.legend(title="Train/Validation")
            axis.grid(alpha=0.25)
            path = figures_dir / f"reduction_{method}_{suffix}.png"
            _save_figure(figure, path)
            paths.append(path)
    return paths


def run_experiments(source_path=Path("data/train.csv"), positions_dir=Path("outputs/tables")):
    """Dùng ba split đã lưu, trả bảng nhỏ và artifact trong RAM; không tự chia/tuning.

    Mỗi split gọi transform_split mới, không dùng nhãn để fit reducer. Mục tiêu
    ceil(d/3) được chặn bởi giới hạn train; số chiều không giả định cố định 30.
    Artifact gồm preprocessor/reducer để các bước sau tái sử dụng trong phiên chạy.
    """
    source_path, positions_dir = Path(source_path), Path(positions_dir)
    if not source_path.is_file():
        raise FileNotFoundError("Thiếu data/train.csv: tải Kaggle S4E2, đặt file theo data/README.md.")
    protected = [source_path, positions_dir / "issue_6_metadata.csv"]
    protected += [positions_dir / f"issue_6_positions_{split}.csv" for split in SPLITS]
    before = {path: file_sha256(path) for path in protected}
    X, y = load_features_target(source_path)
    summaries, variances, artifacts = [], [], {}
    for split in SPLITS:
        positions_path = positions_dir / f"issue_6_positions_{split}.csv"
        train_pos, valid_pos = load_saved_positions(
            source_path, positions_path, positions_dir / "issue_6_metadata.csv", split,
        )
        preprocessor, train, valid = transform_split(X.iloc[train_pos], X.iloc[valid_pos])
        for method in METHODS:
            limit = component_limit(method, *train.shape)
            requested = max(1, math.ceil(train.shape[1] / 3))
            components = min(requested, limit)
            reducer, reduced_train, reduced_valid, variance = reduce_split(train, valid, method, components)
            summaries.append({
                "split": split, "method": method, "seed": SEED,
                "train_rows": len(train), "validation_rows": len(valid),
                "raw_features": X.shape[1], "preprocessed_features": train.shape[1],
                "requested_components": requested, "component_limit": limit,
                "n_components": components, "dimension_fraction": components / train.shape[1],
                "explained_variance_ratio_sum": variance["explained_variance_ratio"].sum(),
                "first_six_variance_ratio_sum": variance["explained_variance_ratio"].iloc[:6].sum(),
                "solver": reducer.svd_solver if method == "pca" else reducer.algorithm,
                "source_sha256": before[source_path], "positions_sha256": before[positions_path],
                "preprocessing_sha256": file_sha256(Path(__file__).with_name("preprocessing.py")),
                "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                **reducer.reduction_timing_, "timing_repeats": 1, "timing_clock": "perf_counter",
            })
            variances.append(variance.assign(split=split, method=method, seed=SEED))
            artifacts[(split, method)] = {
                "preprocessor": preprocessor, "reducer": reducer,
                "train_reduced": reduced_train, "validation_reduced": reduced_valid,
                "y_train": y.iloc[train_pos], "y_validation": y.iloc[valid_pos],
            }
            # Chỉ cần một phép fit bổ sung khi mục tiêu 1/3 nhỏ hơn sáu chiều.
            if split == "80_20" and components < 6 <= limit:
                _, visual_train, _, _ = reduce_split(train, valid, method, 6)
                artifacts[(split, method)]["visual_train"] = visual_train
    if any(file_sha256(path) != checksum for path, checksum in before.items()):
        raise RuntimeError("Source or saved split files changed during reduction")
    return {"summary": pd.DataFrame(summaries), "variance": pd.concat(variances, ignore_index=True),
            "artifacts": artifacts}


def export_results(result, tables_dir=Path("outputs/tables"), figures_dir=Path("outputs/figures")):
    """Xuất đúng hai bảng reduction_ và hình, không ghi ma trận hay dữ liệu thô."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "variance"):
        result[name].to_csv(tables_dir / f"reduction_{name}.csv", index=False, lineterminator="\n")
    return plot_reduction(result, figures_dir)


def main():
    """Chạy thực nghiệm và xuất bảng/hình; dừng rõ ràng khi thiếu dữ liệu hoặc checksum sai."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--positions-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--tables-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    try:
        result = run_experiments(args.input, args.positions_dir)
        paths = export_results(result, args.tables_dir, args.figures_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(result["summary"][["split", "method", "preprocessed_features", "n_components",
                               "explained_variance_ratio_sum"]].to_string(index=False))
    print(f"Đã xuất 2 bảng và {len(paths)} hình; không xuất ma trận mẫu.")


if __name__ == "__main__":
    main()
