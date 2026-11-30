"""Kiểm thử reducer bằng fixture nhỏ, không cần dữ liệu Kaggle."""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from src.data_loader import CATEGORIES, LABELS, NUMERIC_LIMITS
from src.dimensionality_reduction import (
    build_reducer, component_limit, export_results, reduce_split, run_experiments,
)
from src.preprocessing import load_features_target, transform_split
from src.split_validation import SPLITS, file_sha256, make_split


class ReductionTest(unittest.TestCase):
    """Kiểm tra hình dạng, train-only fit, tính tái lập và luồng dùng split đã lưu."""

    def setUp(self):
        """Tạo ma trận đã xử lý có index không liên tiếp và validation khác phân bố."""
        rng = np.random.default_rng(12)
        self.train = pd.DataFrame(rng.normal(size=(40, 12)), index=np.arange(100, 140),
                                  columns=[f"feature_{i}" for i in range(12)])
        self.valid = pd.DataFrame(rng.normal(size=(10, 12)), index=np.arange(900, 910),
                                  columns=self.train.columns)

    def test_dimensions_indexes_finite_and_no_mutation(self):
        """Giữ số dòng/thứ tự index, không sửa đầu vào, đầu ra hữu hạn đúng bốn chiều."""
        original = self.train.copy(deep=True)
        for method in ("pca", "svd"):
            reducer, train, valid, variance = reduce_split(self.train, self.valid, method, 4)
            self.assertEqual(train.shape, (40, 4))
            self.assertEqual(valid.shape, (10, 4))
            self.assertTrue(train.index.equals(self.train.index))
            self.assertTrue(valid.index.equals(self.valid.index))
            self.assertTrue(train.columns.equals(valid.columns))
            self.assertTrue(np.isfinite(train.to_numpy()).all())
            self.assertTrue(np.isfinite(valid.to_numpy()).all())
            np.testing.assert_allclose(variance.explained_variance_ratio, reducer.explained_variance_ratio_)
        pd.testing.assert_frame_equal(self.train, original)

    def test_ndarray_and_sparse_svd_support(self):
        """Array trả array; SVD xử lý ma trận thưa mà không scale/center bổ sung."""
        for method in ("pca", "svd"):
            _, train, valid, _ = reduce_split(self.train.to_numpy(), self.valid.to_numpy(), method, 3)
            self.assertIsInstance(train, np.ndarray)
            self.assertEqual(valid.shape, (10, 3))
        _, train, _, _ = reduce_split(sparse.csr_matrix(self.train), sparse.csr_matrix(self.valid), "svd", 3)
        self.assertEqual(train.shape, (40, 3))
        with self.assertRaisesRegex(ValueError, "dense"):
            reduce_split(sparse.csr_matrix(self.train), sparse.csr_matrix(self.valid), "pca", 3)

    def test_reproducibility(self):
        """Cùng dữ liệu và seed cho cùng thành phần và phép chiếu trong môi trường hiện tại."""
        for method in ("pca", "svd"):
            first = reduce_split(self.train, self.valid, method, 6)
            second = reduce_split(self.train, self.valid, method, 6)
            np.testing.assert_allclose(first[0].components_, second[0].components_)
            pd.testing.assert_frame_equal(first[1], second[1])
            pd.testing.assert_frame_equal(first[2], second[2])
            self.assertIsNot(first[0], second[0])

    def test_invalid_components_and_method(self):
        """Từ chối số chiều sai kiểu, không dương và vượt giới hạn trước khi fit."""
        for method in ("pca", "svd"):
            for count in (0, -1, True, 1.5, "3", 13):
                with self.subTest(method=method, count=count), self.assertRaises(ValueError):
                    reduce_split(self.train, self.valid, method, count)
        with self.assertRaises(ValueError):
            build_reducer("other", 3)
        self.assertEqual(component_limit("pca", 3, 12), 2)
        self.assertEqual(component_limit("svd", 3, 12), 3)
        with self.assertRaises(ValueError):
            reduce_split(self.train.iloc[:3], self.valid, "pca", 3)

    def test_invalid_shapes_schema_and_nonfinite(self):
        """Phát hiện cột đảo, chiều lệch, ID/nhãn, ma trận rỗng và giá trị NaN/Inf."""
        bad_values = [self.valid.iloc[:, ::-1], self.valid.iloc[:, :-1],
                      self.valid.assign(id=1), self.valid.assign(NObeyesdad=1),
                      self.valid.assign(feature_0="text"), self.valid.iloc[:0],
                      self.valid.assign(feature_0=np.nan), self.valid.assign(feature_0=np.inf)]
        for method in ("pca", "svd"):
            for bad in bad_values:
                with self.subTest(method=method, shape=bad.shape), self.assertRaises(ValueError):
                    reduce_split(self.train, bad, method, 3)
            with self.assertRaises(ValueError):
                reduce_split(np.ones(12), self.valid.to_numpy(), method, 3)
            with self.assertRaises(ValueError):
                reduce_split(self.train, self.valid.to_numpy(), method, 3)
            with self.assertRaises(ValueError):
                reduce_split(self.train.astype(complex), self.valid, method, 3)

    def test_no_validation_fit_and_no_label_argument(self):
        """Đổi validation cực mạnh không thay components, mean hoặc explained variance train."""
        self.assertNotIn("y", inspect.signature(reduce_split).parameters)
        for method in ("pca", "svd"):
            first = reduce_split(self.train, self.valid, method, 4)
            second = reduce_split(self.train, self.valid * 1000 + 9999, method, 4)
            np.testing.assert_allclose(first[0].components_, second[0].components_)
            pd.testing.assert_frame_equal(first[1], second[1])
            pd.testing.assert_frame_equal(first[3], second[3])
            snapshot = first[0].components_.copy()
            first[0].transform(self.valid.to_numpy() * 1e6)
            np.testing.assert_array_equal(snapshot, first[0].components_)
            if method == "pca":
                np.testing.assert_allclose(first[0].mean_, self.train.mean().to_numpy())

    def test_pca_centers_svd_does_not_center(self):
        """Dữ liệu lệch gốc cho thấy PCA có mean_ và phép chiếu SVD giữ thành phần mean."""
        train = self.train + 100
        pca, a, _, _ = reduce_split(train, self.valid, "pca", 3)
        svd, b, _, _ = reduce_split(train, self.valid, "svd", 3)
        np.testing.assert_allclose(a.mean().to_numpy(), 0, atol=1e-12)
        self.assertGreater(abs(b.mean().iloc[0]), 100)
        self.assertFalse(hasattr(svd, "mean_"))
        np.testing.assert_allclose(pca.mean_, train.mean().to_numpy())

    def test_variance_ratio_and_cumulative(self):
        """Tỷ lệ hữu hạn trong [0,1], cộng dồn không giảm và dùng đúng tổng train."""
        for method in ("pca", "svd"):
            reducer, train, _, table = reduce_split(self.train, self.valid, method, 6)
            ratio = table.explained_variance_ratio.to_numpy()
            cumulative = table.cumulative_explained_variance_ratio.to_numpy()
            self.assertTrue(((ratio >= 0) & (ratio <= 1)).all())
            np.testing.assert_allclose(cumulative, np.cumsum(ratio))
            self.assertTrue((np.diff(cumulative) >= 0).all())
            self.assertLessEqual(cumulative[-1], 1 + 1e-10)
            if method == "pca":
                np.testing.assert_allclose(reducer.explained_variance_, train.var(ddof=1).to_numpy())
            else:
                np.testing.assert_allclose(ratio, train.var(ddof=0).to_numpy() / self.train.var(ddof=0).sum())

    def test_zero_variance_rejected(self):
        """Không báo phương sai giải thích giả khi tất cả đặc trưng train là hằng."""
        for method in ("pca", "svd"):
            with self.assertRaisesRegex(ValueError, "variance"):
                reduce_split(self.train * 0 + 1, self.valid, method, 3)

    def test_timing_is_finite_nonnegative_and_separate(self):
        """Đo thật cho hai phương pháp; tổng là fit cộng transform của hai tập."""
        for method in ("pca", "svd"):
            reducer, _, _, variance = reduce_split(self.train, self.valid, method, 3)
            timing = reducer.reduction_timing_
            self.assertEqual(set(timing), {"fit_seconds", "transform_train_seconds",
                                          "transform_validation_seconds", "reduction_total_seconds"})
            self.assertTrue(all(np.isfinite(value) and value >= 0 for value in timing.values()))
            self.assertAlmostEqual(timing["reduction_total_seconds"], timing["fit_seconds"]
                                   + timing["transform_train_seconds"] + timing["transform_validation_seconds"])
            self.assertEqual(list(variance), ["component", "explained_variance_ratio",
                                              "cumulative_explained_variance_ratio"])

    def test_timing_boundaries_use_perf_counter(self):
        """Đồng hồ giả chỉ dùng trong test để xác minh ba khoảng đo độc lập đúng thứ tự."""
        with patch("src.dimensionality_reduction.perf_counter", side_effect=[0, 1, 2, 4, 5, 8]) as clock:
            reducer, _, _, _ = reduce_split(self.train, self.valid, "pca", 3)
        self.assertEqual(clock.call_count, 6)
        self.assertEqual(reducer.reduction_timing_, {
            "fit_seconds": 1, "transform_train_seconds": 2,
            "transform_validation_seconds": 3, "reduction_total_seconds": 6,
        })

    def _write_fixture(self, root):
        """Tạo nguồn/split/metadata tạm theo API Issue #6, hoàn toàn độc lập Kaggle."""
        rows = []
        for i in range(70):
            row = {name: low + (high - low) * (i % 17) / 17 for name, (low, high) in NUMERIC_LIMITS.items()}
            row.update({name: values[i % len(values)] for name, values in CATEGORIES.items()})
            row.update(id=i, NObeyesdad=LABELS[i % 7])
            rows.append(row)
        source = root / "train.csv"
        pd.DataFrame(rows).to_csv(source, index=False)
        X, y = load_features_target(source)
        metadata = []
        for split, fraction in SPLITS.items():
            train, valid = make_split(X, y, fraction)
            path = root / f"issue_6_positions_{split}.csv"
            pd.DataFrame({"subset": ["train"] * len(train) + ["validation"] * len(valid),
                          "order_in_subset": list(range(len(train))) + list(range(len(valid))),
                          "row_position": np.concatenate([train, valid])}).to_csv(path, index=False)
            metadata.append({"split": split, "source_rows": len(X), "source_sha256": file_sha256(source),
                             "positions_sha256": file_sha256(path)})
        pd.DataFrame(metadata).to_csv(root / "issue_6_metadata.csv", index=False)
        return source, X, y

    def test_saved_splits_preprocessing_and_exports(self):
        """Luồng thật dùng đúng split đã lưu và giá trị đã xử lý; chỉ xuất thống kê/hình."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, X, y = self._write_fixture(root)
            before = {path: file_sha256(path) for path in root.glob("*.csv")}
            with patch("src.dimensionality_reduction.transform_split", wraps=transform_split) as preprocessing:
                result = run_experiments(source, root)
            self.assertEqual(preprocessing.call_count, 3)
            self.assertEqual(len(result["summary"]), 6)
            summary = result["summary"]
            self.assertEqual(set(zip(summary["split"], summary["method"])),
                             {(split, method) for split in SPLITS for method in ("pca", "svd")})
            self.assertEqual(list(summary), [
                "split", "method", "seed", "train_rows", "validation_rows", "raw_features",
                "preprocessed_features", "requested_components", "component_limit", "n_components",
                "dimension_fraction", "explained_variance_ratio_sum", "first_six_variance_ratio_sum",
                "solver", "source_sha256", "positions_sha256", "preprocessing_sha256", "python",
                "numpy", "pandas", "scikit_learn", "fit_seconds", "transform_train_seconds",
                "transform_validation_seconds", "reduction_total_seconds", "timing_repeats", "timing_clock",
            ])
            timing_columns = ["fit_seconds", "transform_train_seconds", "transform_validation_seconds",
                              "reduction_total_seconds"]
            self.assertTrue(np.isfinite(summary[timing_columns].to_numpy()).all())
            self.assertTrue((summary[timing_columns] >= 0).all().all())
            self.assertTrue((summary["timing_repeats"] == 1).all())
            self.assertTrue((summary["timing_clock"] == "perf_counter").all())
            for split, fraction in SPLITS.items():
                train_pos, valid_pos = make_split(X, y, fraction)
                _, train, valid = transform_split(X.iloc[train_pos], X.iloc[valid_pos])
                for method in ("pca", "svd"):
                    actual = result["artifacts"][(split, method)]
                    expected = reduce_split(train, valid, method, actual["reducer"].n_components)
                    pd.testing.assert_frame_equal(actual["train_reduced"], expected[1])
                    pd.testing.assert_frame_equal(actual["validation_reduced"], expected[2])
                    self.assertTrue(actual["train_reduced"].index.equals(actual["y_train"].index))
            images = export_results(result, root / "tables", root / "figures")
            self.assertEqual(len(images), 10)
            self.assertTrue(all(path.read_bytes().startswith(b"\x89PNG") for path in images))
            self.assertEqual(len(list((root / "tables").glob("*.csv"))), 2)
            exported = pd.read_csv(root / "tables" / "reduction_summary.csv")
            self.assertEqual(list(exported), list(summary))
            np.testing.assert_allclose(exported[timing_columns], summary[timing_columns], atol=1e-15)
            self.assertEqual(before, {path: file_sha256(path) for path in before})
            broken = root / "issue_6_positions_80_20.csv"
            broken.write_bytes(broken.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                run_experiments(source, root)

    def test_missing_source_fails_early(self):
        """Thiếu CSV phải báo cách đặt dữ liệu trước khi đọc metadata hoặc fit."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "data/README.md"):
                run_experiments(Path(directory) / "absent.csv", directory)


if __name__ == "__main__":
    unittest.main()
