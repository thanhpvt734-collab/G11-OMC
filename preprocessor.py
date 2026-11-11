"""
Feature Preprocessor for EMBER 2,381-Dimensional Vectors (G11 Open-Set Malware Classification)
Strict zero-leakage StandardScaler fit ONLY on K-U Train samples.
"""

from pathlib import Path
from typing import Dict, Tuple, Union
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# Cấu hình 8 nhóm chuẩn theo EMBER 2.381 chiều
EMBER_FEATURE_GROUPS: Dict[str, Tuple[int, int]] = {
    "byte_histogram": (0, 256),              # 256 chiều
    "byte_entropy_histogram": (256, 512),     # 256 chiều
    "strings": (512, 1552),                  # 1.040 chiều (96 stats + 1024 hashing)
    "general_info": (1552, 1562),            # 10 chiều
    "header_info": (1562, 1624),             # 62 chiều
    "section_info": (1624, 1879),            # 255 chiều
    "imports_info": (1879, 2135),            # 256 chiều
    "exports_info": (2135, 2381),            # 246 chiều (exports + data dirs)
}
TOTAL_FEATURES_EMBER = 2381


class EmberFeaturePreprocessor:
    """Bộ tiền xử lý và chuẩn hóa dành riêng cho không gian vector 2.381 chiều EMBER."""

    def __init__(self):
        self.scaler = StandardScaler(copy=False)
        self.is_fitted = False

    @staticmethod
    def clean_features(X: np.ndarray) -> np.ndarray:
        """
        Làm sạch vector 2.381 chiều:
        - Xử lý các giá trị NaN/Inf (thường xuất hiện khi hàm băm hash chuỗi rỗng)
        - Ép kiểu về float32 để tiết kiệm bộ nhớ RAM
        """
        X_clean = np.asarray(X, dtype=np.float32)
        X_clean = np.nan_to_num(X_clean, nan=0.0, posinf=1e6, neginf=-1e6)
        return X_clean

    def fit(self, X_train_ku: np.ndarray):
        """Fit StandardScaler NGHIÊM NGẶT CHỈ TRÊN K-U TRAIN (Zero Data Leakage)."""
        assert X_train_ku.shape[1] == TOTAL_FEATURES_EMBER, (
            f"Kích thước vector không khớp: Yêu cầu {TOTAL_FEATURES_EMBER}, nhận được {X_train_ku.shape[1]}"
        )
        X_clean = self.clean_features(X_train_ku)
        self.scaler.fit(X_clean)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hóa vector bằng Mean và Variance đã học từ K-U Train."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor chưa được fit! Gọi fit(X_train_ku) trước.")
        X_clean = self.clean_features(X)
        return self.scaler.transform(X_clean)

    def fit_transform(self, X_train_ku: np.ndarray) -> np.ndarray:
        self.fit(X_train_ku)
        return self.transform(X_train_ku)

    @staticmethod
    def split_into_groups(X: np.ndarray) -> Dict[str, np.ndarray]:
        """Tách vector 2.381 chiều thành 8 nhóm đặc trưng cho PAW-KNN."""
        groups = {}
        for group_name, (start, end) in EMBER_FEATURE_GROUPS.items():
            groups[group_name] = X[:, start:end]
        return groups

    def save(self, filepath: Union[str, Path]):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "is_fitted": self.is_fitted}, filepath)
        print(f"[EmberPreprocessor] Đã lưu preprocessor tại: {filepath}")

    def load(self, filepath: Union[str, Path]):
        data = joblib.load(filepath)
        self.scaler = data["scaler"]
        self.is_fitted = data["is_fitted"]
        print(f"[EmberPreprocessor] Đã tải preprocessor từ: {filepath}")
        return self
