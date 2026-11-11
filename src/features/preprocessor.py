"""
Feature Preprocessor for EMBER 2,381-Dimensional Vectors (G11 Open-Set Malware Classification).

Đảm bảo nguyên tắc Zero Data Leakage:
- StandardScaler CHỈ được fit trên tập K-U Train.
- Các tập Test/Open-Set chỉ được transform qua scaler đã fit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# Cấu hình 8 nhóm đặc trưng chuẩn theo vector EMBER (Tổng: 2.381 chiều)
EMBER_FEATURE_GROUPS: Dict[str, Tuple[int, int]] = {
    "byte_histogram": (0, 256),              # 256 chiều
    "byte_entropy_histogram": (256, 512),     # 256 chiều
    "strings": (512, 1552),                  # 1.040 chiều (96 thống kê + 1024 hashing)
    "general_info": (1552, 1562),            # 10 chiều
    "header_info": (1562, 1624),             # 62 chiều
    "section_info": (1624, 1879),            # 255 chiều
    "imports_info": (1879, 2135),            # 256 chiều
    "exports_info": (2135, 2381),            # 246 chiều (exports + data dirs)
}

TOTAL_FEATURES_EMBER: int = 2381


class EmberFeaturePreprocessor:
    """Bộ tiền xử lý và chuẩn hóa dành riêng cho không gian vector 2.381 chiều EMBER."""

    def __init__(self) -> None:
        self.scaler = StandardScaler(copy=False)
        self.is_fitted: bool = False

    @staticmethod
    def clean_features(X: np.ndarray) -> np.ndarray:
        """
        Làm sạch vector đặc trưng:
        - Ép kiểu về float32 để tối ưu bộ nhớ RAM.
        - Thay thế NaN bằng 0.0, Inf bằng giá trị chặn (+/-1e6).
        """
        X_clean = np.asarray(X, dtype=np.float32)
        return np.nan_to_num(X_clean, nan=0.0, posinf=1e6, neginf=-1e6)

    def fit(self, X_train_ku: np.ndarray) -> EmberFeaturePreprocessor:
        """
        Fit StandardScaler nghiêm ngặt CHỈ trên tập K-U Train (Zero Data Leakage).
        """
        if X_train_ku.ndim != 2 or X_train_ku.shape[1] != TOTAL_FEATURES_EMBER:
            raise ValueError(
                f"Kích thước vector không hợp lệ! Yêu cầu (N, {TOTAL_FEATURES_EMBER}), "
                f"nhưng nhận được shape {X_train_ku.shape}."
            )

        X_clean = self.clean_features(X_train_ku)
        self.scaler.fit(X_clean)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hóa dữ liệu bằng Mean và Variance đã học từ K-U Train."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor chưa được fit! Vui lòng gọi .fit(X_train_ku) trước.")

        X_clean = self.clean_features(X)
        return self.scaler.transform(X_clean)

    def fit_transform(self, X_train_ku: np.ndarray) -> np.ndarray:
        """Fit và transform trên tập K-U Train trong một bước."""
        return self.fit(X_train_ku).transform(X_train_ku)

    @staticmethod
    def split_into_groups(X: np.ndarray) -> Dict[str, np.ndarray]:
        """Tách vector 2.381 chiều thành 8 nhóm đặc trưng (phục vụ mô hình PAW-KNN)."""
        return {
            group: X[:, start:end]
            for group, (start, end) in EMBER_FEATURE_GROUPS.items()
        }

    def save(self, filepath: Union[str, Path]) -> None:
        """Lưu trạng thái preprocessor ra file (.joblib / .pkl)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "is_fitted": self.is_fitted}, path)
        print(f"[EmberPreprocessor] Đã lưu preprocessor tại: {path}")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> EmberFeaturePreprocessor:
        """
        Khởi tạo và tải preprocessor trực tiếp từ file đã lưu.
        
        Cách dùng:
            preprocessor = EmberFeaturePreprocessor.load('scaler.joblib')
        """
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")

        data = joblib.load(path)
        instance = cls()
        instance.scaler = data["scaler"]
        instance.is_fitted = data["is_fitted"]
        print(f"[EmberPreprocessor] Đã tải preprocessor từ: {path}")
        return instance
