"""
Feature Preprocessor for G11 Open-Set Malware Classification
Handles data cleaning, NaN/Inf imputation, and strict zero-leakage StandardScaler
fit ONLY on K-U Train samples (Methodology Section 5).
"""

from pathlib import Path
from typing import Dict, List, Tuple, Union
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# 8 nhóm đặc trưng tĩnh chuẩn theo Methodology G11 (Tổng cộng 628 chiều)
FEATURE_GROUPS: Dict[str, Tuple[int, int]] = {
    "pe_header": (0, 30),               # 30 chiều
    "sections": (30, 46),               # 16 chiều
    "imports_exports": (46, 64),        # 18 chiều
    "data_directories": (64, 96),       # 32 chiều
    "general_info": (96, 106),          # 10 chiều
    "byte_histogram": (106, 362),       # 256 chiều
    "byte_entropy_histogram": (362, 618),# 256 chiều
    "strings_stat": (618, 628),         # 10 chiều
}
TOTAL_FEATURES = 628


class FeaturePreprocessor:
    """Bộ tiền xử lý và chuẩn hóa vector đặc trưng PE theo chuẩn G11."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False

    @staticmethod
    def clean_features(X: np.ndarray) -> np.ndarray:
        """Xử lý các giá trị thiếu (NaN), vô hạn (Inf) theo quy tắc của Methodology.

        - NaN được thay thế bằng 0.0
        - +Inf và -Inf được thay thế bằng các giá trị hữu hạn lớn nhất tương ứng.
        """
        X_clean = np.asarray(X, dtype=np.float32)
        X_clean = np.nan_to_num(X_clean, nan=0.0, posinf=1e6, neginf=-1e6)
        return X_clean

    def fit(self, X_train_ku: np.ndarray):
        """Fit StandardScaler NGHIÊM NGẶT CHỈ TRÊN K-U TRAIN (Mẫu Known chưa đóng gói).

        Tuyệt đối không fit trên Dev hay Test để tránh hiện tượng data leakage.
        """
        X_clean = self.clean_features(X_train_ku)
        self.scaler.fit(X_clean)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hóa vector đặc trưng bằng scaler đã học từ K-U Train."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor chưa được fit! Hãy gọi preprocessor.fit(X_train_ku) trước.")
        X_clean = self.clean_features(X)
        return self.scaler.transform(X_clean)

    def fit_transform(self, X_train_ku: np.ndarray) -> np.ndarray:
        """Vừa fit vừa transform trên K-U Train."""
        self.fit(X_train_ku)
        return self.transform(X_train_ku)

    @staticmethod
    def split_into_groups(X: np.ndarray) -> Dict[str, np.ndarray]:
        """Tách vector 628 chiều thành từ điển 8 nhóm đặc trưng riêng biệt."""
        groups = {}
        for group_name, (start, end) in FEATURE_GROUPS.items():
            groups[group_name] = X[:, start:end]
        return groups

    def save(self, filepath: Union[str, Path]):
        """Lưu scaler đã fit ra file để dùng trong demo suy luận."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "is_fitted": self.is_fitted}, filepath)
        print(f"[Preprocessor] Đã lưu preprocessor tại: {filepath}")

    def load(self, filepath: Union[str, Path]):
        """Tải scaler đã lưu từ đĩa."""
        data = joblib.load(filepath)
        self.scaler = data["scaler"]
        self.is_fitted = data["is_fitted"]
        print(f"[Preprocessor] Đã tải preprocessor từ: {filepath}")
        return self
