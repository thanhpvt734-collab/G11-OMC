"""
Bo tien xu ly vector EMBER 2.381 chieu cho phan loai ma doc tap mo G11.

Nguyen tac tranh ro ri du lieu:
- StandardScaler CHI duoc fit tren tap K-U Train.
- Cac tap Test/Open-Set chi duoc transform qua scaler da fit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# Dong bo ten, thu tu va vi tri nhom voi FEATURE_GROUP_SLICES cua emberupdated.py.
# Chi so cot bat dau tu 0; khoang [start, end) khong bao gom cot end.
EMBER_FEATURE_GROUPS: Dict[str, Tuple[int, int]] = {
    "byte_histogram": (0, 256),             # 256 chieu
    "byte_entropy_histogram": (256, 512),   # 256 chieu
    "strings": (512, 616),                  # 104 chieu
    "general_file_info": (616, 626),        # 10 chieu
    "pe_header": (626, 688),                # 62 chieu
    "sections": (688, 943),                 # 255 chieu
    "imports_exports": (943, 2351),         # 1408 chieu
    "data_directories": (2351, 2381),        # 30 chieu
}

TOTAL_FEATURES_EMBER: int = 2381


class EmberFeaturePreprocessor:
    """Bo tien xu ly va chuan hoa danh rieng cho khong gian vector 2.381 chieu EMBER."""

    def __init__(self) -> None:
        self.scaler = StandardScaler(copy=False)
        self.is_fitted: bool = False

    @staticmethod
    def clean_features(X: np.ndarray) -> np.ndarray:
        """
        Lam sach vector dac trung:
        - Ep kieu ve float32 de toi uu bo nho RAM.
        - Thay the NaN bang 0.0, Inf bang gia tri chan (+/-1e6).
        """
        X_clean = np.asarray(X, dtype=np.float32)
        return np.nan_to_num(X_clean, nan=0.0, posinf=1e6, neginf=-1e6)

    def fit(self, X_train_ku: np.ndarray) -> EmberFeaturePreprocessor:
        """
        Fit StandardScaler nghiem ngat CHI tren tap K-U Train (tranh ro ri du lieu).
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
        """Chuan hoa du lieu bang Mean va Variance da hoc tu K-U Train."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor chưa được fit! Vui lòng gọi .fit(X_train_ku) trước.")

        X_clean = self.clean_features(X)
        return self.scaler.transform(X_clean)

    def fit_transform(self, X_train_ku: np.ndarray) -> np.ndarray:
        """Fit va transform tren tap K-U Train trong mot buoc."""
        return self.fit(X_train_ku).transform(X_train_ku)

    @staticmethod
    def split_into_groups(X: np.ndarray) -> Dict[str, np.ndarray]:
        """Tach (2381,) hoac (N, 2381) thanh 8 nhom dung theo bo trich xuat."""
        matrix = np.asarray(X)
        if matrix.ndim not in (1, 2) or matrix.shape[-1] != TOTAL_FEATURES_EMBER:
            raise ValueError(
                f"Yeu cau vector ({TOTAL_FEATURES_EMBER},) hoac ma tran "
                f"(N, {TOTAL_FEATURES_EMBER}), nhan duoc shape {matrix.shape}."
            )

        # Dung ... de giu nguyen cac hang khi dau vao la ma tran.
        return {
            group: matrix[..., start:end]
            for group, (start, end) in EMBER_FEATURE_GROUPS.items()
        }

    def save(self, filepath: Union[str, Path]) -> None:
        """Luu trang thai preprocessor ra file (.joblib / .pkl)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "is_fitted": self.is_fitted}, path)
        print(f"[EmberPreprocessor] Đã lưu preprocessor tại: {path}")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> EmberFeaturePreprocessor:
        """
        Khoi tao va tai preprocessor truc tiep tu file da luu.
        
        Cach dung:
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
