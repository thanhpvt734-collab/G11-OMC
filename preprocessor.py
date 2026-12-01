"""Lam sach va StandardScaler chi fit K-U Train.
Cung schema cho moi phuong phap; luu/nap ca scaler, schema va chinh sach."""

from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from ..config import KNOWN, FEATURE_GROUP_SLICES, TOTAL_DIM, PREPROCESSOR_VERSION, CLEANING_POLICY

EMBER_FEATURE_GROUPS = FEATURE_GROUP_SLICES
TOTAL_FEATURES_EMBER = TOTAL_DIM


def _numeric(X):
    """Tao ban sao so thuc; khong sua ma tran dau vao cua nguoi goi."""
    array = np.asarray(X)
    if array.dtype.kind not in 'fiu':
        raise ValueError('Feature data must be real numeric values')
    return array.astype(np.float64, copy=True)


def cleaning_counts(X):
    """Dem gia tri can thay truoc khi lam sach de ghi vao bao cao."""
    a = _numeric(X)
    bad = ~np.isfinite(a)
    return {
        'nan': int(np.isnan(a).sum()),
        'posinf': int(np.isposinf(a).sum()),
        'neginf': int(np.isneginf(a).sum()),
        'total_replaced': int(bad.sum()),
        'rows_affected': int(bad.any(axis=1).sum()) if a.ndim == 2 else int(bad.any()),
    }


def _groups(groups):
    """Chuan hoa mo ta nhom ve danh sach cac khoang cot [start, stop)."""
    if groups is None:
        groups = EMBER_FEATURE_GROUPS
    if isinstance(groups, dict):
        groups = [dict(name=name, start=span[0], stop=span[1])
                  for name, span in groups.items()]
    result, names, offset = [], set(), 0
    for g in groups:
        name, start, stop = g['name'], g['start'], g['stop']
        if (not isinstance(name, str) or not name or name in names or
                not isinstance(start, (int, np.integer)) or
                not isinstance(stop, (int, np.integer)) or
                start != offset or stop <= start):
            raise ValueError('Feature groups must be unique, ordered and contiguous')
        result.append(dict(name=name, start=int(start), stop=int(stop)))
        names.add(name)
        offset = int(stop)
    if not result:
        raise ValueError('At least one feature group is required')
    return result, offset


class EmberFeaturePreprocessor:
    """Tien xu ly vector EMBER va luu scaler de su dung lai khi du doan.

    Mac dinh dung dung tam nhom, 2381 cot cua bo trich xuat.
    Tham so groups cho phep schema nho trong kiem thu du lieu gia lap.
    Neu vector co 2381 cot, ten va vi tri nhom phai khop extractor.
    """

    def __init__(self, groups=None):
        self.groups, self.n_features = _groups(groups)
        canonical, _ = _groups(EMBER_FEATURE_GROUPS)
        if self.n_features == TOTAL_FEATURES_EMBER and self.groups != canonical:
            raise ValueError('2381-column groups must match the extractor exactly')
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.cleaning_policy = dict(CLEANING_POLICY)
        self.version = PREPROCESSOR_VERSION

    @staticmethod
    def clean_features(X):
        """Thay NaN/Inf theo quy tac co dinh; khong hoc gi tu du lieu."""
        return np.nan_to_num(_numeric(X), **CLEANING_POLICY)

    cleaning_counts = staticmethod(cleaning_counts)

    @property
    def mean_(self):
        """Trung binh tung cot da hoc tren K-U Train."""
        return self.scaler.mean_

    @property
    def scale_(self):
        """Thang chuan hoa tung cot da hoc tren K-U Train."""
        return self.scaler.scale_

    @property
    def n_features_in_(self):
        """So cot ma scaler da duoc huan luyen."""
        return self.scaler.n_features_in_

    def _validate(self, X, allow_vector=False):
        """Chan ma tran sai so chieu truoc khi chia nhom hay chuan hoa."""
        a = _numeric(X)
        if allow_vector and a.ndim == 1:
            if a.shape[0] != self.n_features:
                raise ValueError(f'Expected {self.n_features} features, got {a.shape[0]}')
        elif a.ndim != 2 or a.shape[1] != self.n_features:
            raise ValueError(f'Expected a matrix with {self.n_features} columns')
        return a

    def fit(self, X_train_ku, metadata=None):
        """Hoc trung binh va do lech chuan chi tu mau known unpacked Train.

        Luong chay chinh luon truyen metadata de kiem tra dieu kien nay.
        Khi goi truc tiep khong co metadata, nguoi goi phai bao dam tap dau vao.
        """
        X = self._validate(X_train_ku)
        if not len(X):
            raise ValueError('K-U Train must not be empty')
        if metadata is not None:
            rows = list(metadata)
            if len(rows) != len(X):
                raise ValueError('Training metadata length mismatch')
            for r in rows:
                if (r.get('family') not in KNOWN or r.get('family_role') != 'known' or
                        r.get('packing_status') != 'unpacked' or r.get('split') != 'train'):
                    raise ValueError('Preprocessor fit accepts only verified K-U Train metadata')
        self.fit_cleaning_counts_ = cleaning_counts(X)
        self.scaler.fit(self.clean_features(X))
        if (not np.isfinite(self.scaler.mean_).all() or
                not np.isfinite(self.scaler.scale_).all()):
            self.is_fitted = False
            raise ValueError('Input magnitudes overflowed scaler statistics')
        self.is_fitted = True
        return self

    def transform(self, X):
        """Ap dung scaler da khoa; tuyet doi khong fit lai tren Dev/Test."""
        if not self.is_fitted:
            raise RuntimeError('Preprocessor is not fitted; fit on K-U Train first')
        result = self.scaler.transform(self.clean_features(self._validate(X)))
        if not np.isfinite(result).all():
            raise ValueError('Non-finite values after scaling; inspect feature magnitudes')
        return result

    def fit_transform(self, X_train_ku, metadata=None):
        """Viet gon cho fit roi transform tren chinh tap K-U Train."""
        return self.fit(X_train_ku, metadata).transform(X_train_ku)

    def split_into_groups(self, X):
        """Tach vector hoac ma tran theo cac nhom dac trung da khai bao."""
        X = self._validate(X, allow_vector=True)
        return {g['name']: X[..., g['start']:g['stop']] for g in self.groups}

    def save(self, filepath):
        """Luu scaler cung schema va quy tac lam sach de tranh dung nham."""
        if not self.is_fitted:
            raise RuntimeError('Cannot save an unfitted preprocessor')
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(version=self.version, groups=self.groups,
                         n_features=self.n_features, cleaning_policy=self.cleaning_policy,
                         scaler=self.scaler, is_fitted=True,
                         fit_cleaning_counts=self.fit_cleaning_counts_), path)

    @classmethod
    def load(cls, filepath, groups=None):
        """Tao doi tuong tu file da luu; chi nap file do minh tao/nguon tin cay."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f'File not found: {path}')
        data = joblib.load(path)
        if not isinstance(data, dict) or data.get('version') != PREPROCESSOR_VERSION:
            raise ValueError('Unsupported preprocessor artifact; refit it with this file')
        if 'groups' not in data:
            raise ValueError('Saved preprocessor lacks a verified group schema')
        instance = cls(groups=data['groups'] if groups is None else groups)
        saved_groups, dimensions = _groups(data['groups'])
        if (saved_groups != instance.groups or dimensions != instance.n_features or
                data.get('n_features') != dimensions):
            raise ValueError('Saved preprocessor schema does not match')
        if data.get('cleaning_policy') != CLEANING_POLICY:
            raise ValueError('Saved preprocessor uses a different cleaning policy')
        scaler = data.get('scaler')
        if (not data.get('is_fitted') or not isinstance(scaler, StandardScaler) or
                getattr(scaler, 'n_features_in_', None) != dimensions):
            raise ValueError('Saved scaler is invalid or not fitted')
        instance.scaler = scaler
        instance.fit_cleaning_counts_ = data['fit_cleaning_counts']
        instance.is_fitted = True
        return instance


FeaturePreprocessor = EmberFeaturePreprocessor
