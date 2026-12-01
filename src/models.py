import copy
import random
import numpy as np
from scipy.special import expit, logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, pairwise_distances


def _matrix(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError('Expected a finite two-dimensional feature matrix')
    return X


def _labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError('Expected one integer known label per row')
    if np.any(y < 0) or len(np.unique(y)) < 2:
        raise ValueError('Training requires at least two nonnegative known classes')
    return y.astype(np.int64)


def cosine_scores(X, centroids):
    """Tinh cosine; tra NaN neu mot trong hai vector co chuan bang 0."""
    X, C = _matrix(X), _matrix(centroids)
    den = np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(C, axis=1)[None, :]
    out = np.full((len(X), len(C)), np.nan)
    np.divide(X @ C.T, den, out=out, where=den > 0)
    return np.clip(out, -1, 1)


def cosine_predict(X, centroids, classes=None):
    """Chon ho co cosine lon nhat; neu hoa thi chon ma nhan nho nhat.

    Neu moi cosine deu khong xac dinh, dung ma nhan nho nhat lam ung vien.
    RQ2 van ghi NaN cho vector chuan 0, khong tu gan cosine bang 1.
    """
    C = _matrix(centroids)
    classes = np.arange(len(C)) if classes is None else np.asarray(classes)
    if len(classes) != len(C):
        raise ValueError('Centroid/class length mismatch')
    order = np.argsort(classes, kind='stable')
    scores = np.nan_to_num(cosine_scores(X, C[order]), nan=-np.inf)
    return classes[order][np.argmax(scores, axis=1)]


def vote_labels(neighbor_labels, neighbor_distances, n_classes):
    """Bo phieu k lang gieng .

    Moi lang gieng bo mot phieu. Neu hoa phieu: uu tien lop co TONG khoang cach
    cua cac lang gieng bo phieu nho hon; neu van hoa: ma nhan nho hon.
    """
    labels = np.asarray(neighbor_labels)
    dist = np.asarray(neighbor_distances, dtype=float)
    out = np.empty(len(labels), dtype=np.int64)
    for i in range(len(labels)):
        counts = np.bincount(labels[i], minlength=n_classes)
        best = counts.max()
        tied = np.flatnonzero(counts == best)
        if len(tied) == 1:
            out[i] = tied[0]
            continue
        sums = np.array([dist[i][labels[i] == c].sum() for c in tied])
        # np.argmin tra phan tu dau tien khi bang nhau; tied da tang dan theo ma nhan.
        out[i] = tied[int(np.argmin(sums))]
    return out


class MahalanobisCosine:
    """B1: Mahalanobis tren mot phan phoi known chung, cosine de gan ho.

    Chi fit trung binh, hiep phuong sai Ledoit-Wolf va centroid tu K-U Train.
    Diem OOD = sqrt((x-mu).T @ precision @ (x-mu)). Diem lon hon la xa known.
    Nguong Unknown duoc hieu chinh rieng, khong nam trong class nay.
    """
    def fit(self, X, y):
        # X da qua scaler chi hoc tu K-U Train; y chi chua nam ho known.
        X = _matrix(X)
        y = _labels(y, len(X))
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.covariance_ = LedoitWolf().fit(X)
        self.centroids_ = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        return self

    def score_predict(self, X):
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature dimension mismatch')
        score = np.sqrt(np.maximum(self.covariance_.mahalanobis(X), 0))
        return score, cosine_predict(X, self.centroids_, self.classes_)


class MahalanobisNearestFamily:
    """Minimum distance to the training family centroids, with shared precision."""
    def __init__(self, fitted_global):
        self.reference = fitted_global

    def score_predict(self, X):
        X = _matrix(X)
        ref = self.reference
        if X.shape[1] != ref.n_features_in_:
            raise ValueError('Feature dimension mismatch')
        precision = ref.covariance_.get_precision()
        squared = np.empty((len(X), len(ref.classes_)))
        for i, center in enumerate(ref.centroids_):
            diff = X - center
            squared[:, i] = np.einsum('ij,ij->i', diff @ precision, diff)
        nearest = np.argmin(squared, axis=1)
        score = np.sqrt(np.maximum(squared[np.arange(len(X)), nearest], 0))
        return score, ref.classes_[nearest]


class KNNDetector:
    """A0-A4: KNN dung cung tap tham chieu K-U Train va cung gia tri k.

    Nhan tung cot nhom g voi sqrt(w_g)/a_g se tao dung khoang cach:
    sqrt(sum_g w_g * (||x_g-xi_g|| / a_g)**2).
    Moi lang gieng bo mot phieu. Hoa phieu: lop co tong khoang cach cac lang
    gieng bo phieu nho hon, roi ma nhan nho hon (xem vote_labels).
    Nhom co trong so 0 (nhom bi loai) khong dong gop vao khoang cach.
    """
    def fit(self, X, y, k=5, groups=None, scales=None, weights=None, active_columns=None):
        X = _matrix(X)
        y = _labels(y, len(X))
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(X):
            raise ValueError('k must be an integer between 1 and reference size')
        self.k = int(k)
        self.classes_ = np.unique(y)
        self.y_ = y.copy()
        self.n_features_in_ = X.shape[1]
        self.factor_ = np.ones(X.shape[1])
        if groups is not None:
            if scales is None or weights is None:
                raise ValueError('Group KNN requires scales and weights')
            scales, weights = np.asarray(scales, float), np.asarray(weights, float)
            if scales.shape != (len(groups),) or weights.shape != scales.shape:
                raise ValueError('One scale and weight per group required')
            if not np.isfinite(scales).all() or np.any(scales <= 0):
                raise ValueError('Group distance scales must be finite and positive '
                                 '(nhom bi loai: dat scale=1 va weight=0, khong duoc scale 0)')
            if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
                raise ValueError('Weights must be finite, nonnegative, nonzero in total')
            if not np.isclose(weights.sum(), 1.0):
                raise ValueError('Group weights must sum to one')
            coverage = np.zeros(X.shape[1], int)
            for g, a, w in zip(groups, scales, weights):
                start, stop = int(g['start']), int(g['stop'])
                if not 0 <= start < stop <= X.shape[1]:
                    raise ValueError('Invalid feature-group interval')
                coverage[start:stop] += 1
                self.factor_[start:stop] = np.sqrt(w) / a
            if not np.all(coverage == 1):
                raise ValueError('Groups must partition the entire feature vector')
        elif scales is not None or weights is not None:
            raise ValueError('Standard KNN does not take group scales/weights')
        # A0 dung factor=1; A1-A4 dung he so nhom da chot tren Dev-selection.
        if active_columns is not None:
            columns = np.asarray(active_columns, dtype=bool)
            if columns.shape != self.factor_.shape or not columns.any():
                raise ValueError('Invalid active column mask')
            self.factor_[~columns] = 0
        self.reference_ = X * self.factor_
        return self

    def kneighbors(self, X):
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature dimension mismatch')
        distances, indices = [], []
        # Chia lo 128 mau de khong tao ma tran khoang cach qua lon trong RAM.
        for start in range(0, len(X), 128):
            d = pairwise_distances(X[start:start+128] * self.factor_, self.reference_, metric='euclidean')
            idx = np.argsort(d, axis=1, kind='stable')[:, :self.k]
            indices.append(idx)
            distances.append(np.take_along_axis(d, idx, axis=1))
        if not len(X):
            return np.empty((0, self.k)), np.empty((0, self.k), dtype=int)
        return np.vstack(distances), np.vstack(indices)

    def score_predict(self, X):
        d, idx = self.kneighbors(X)
        # Diem OOD la trung binh k khoang cach; ho ung vien lay theo bo phieu.
        # [SUA] quy tac hoa phieu theo kich ban (tong khoang cach, roi ma nhan).
        local = np.searchsorted(self.classes_, self.y_[idx])
        return d.mean(axis=1), self.classes_[vote_labels(local, d, len(self.classes_))]


def _torch():
    """Nap PyTorch tre; bao loi ro rang neu may thieu torch (khong tu tao ket qua thay the)."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - phu thuoc moi truong
        raise ImportError('MLP-ViM can PyTorch (pip install torch). Khong co cach thay the.') from exc
    return torch, nn


try:
    import torch
    from torch import nn
    _ModuleBase = nn.Module
except ImportError:
    _ModuleBase = object


class _MLP(_ModuleBase):
    """Mang MLP: [Linear-ReLU-Dropout]* roi lop tuyen tinh nam dau ra known.

    Dropout tat khi eval nen bieu dien ViM
    va logits cua moi phan tap deu tinh o che do eval.
    """
    def __init__(self, input_dim, hidden, n_classes, dropout):
        super().__init__()
        torch, nn = _torch()
        layers, width_in = [], input_dim
        for width in hidden:
            layers.extend([nn.Linear(width_in, width), nn.ReLU(), nn.Dropout(dropout)])
            width_in = width
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(width_in, n_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


def _build_mlp(input_dim, hidden, n_classes, dropout):
    return _MLP(input_dim, hidden, n_classes, dropout)


class MLPViM:
    """B2: huan luyen MLP va hoc cac thanh phan ViM chi tu K-U Train.

    MLP cho ra bieu dien truoc lop cuoi va logits cua nam ho known.
    Diem = alpha*residual - logsumexp(logits); sigmoid(diem) bang cong thuc
    virtual-class trong methodology, nhung chua la xac suat unseen hieu chuan.
    Dung log-odds de tranh sigmoid bao hoa va giu thu tu so sanh nguong.

   
    """
    def fit(self, X, y, X_dev, y_dev, config=None):
        cfg = dict(hidden=[128, 64], d=32, dropout=0.2, epochs=200, patience=15,
                   batch_size=32, lr=1e-3, weight_decay=1e-4, seed=42, device='cpu')
        cfg.update(config or {})
        torch, nn = _torch()
        X, X_dev = _matrix(X), _matrix(X_dev)
        y = _labels(y, len(X)); y_dev = np.asarray(y_dev)
        if X_dev.shape[1] != X.shape[1] or not len(X_dev) or y_dev.shape != (len(X_dev),):
            raise ValueError('Nonempty matching Dev-selection required for early stopping')
        self.classes_ = np.unique(y)
        if not np.isin(y_dev, self.classes_).all():
            raise ValueError('Dev-selection contains non-known classes')
        hidden = list(cfg['hidden'])
        if not hidden or any(not isinstance(n, int) or n <= 0 for n in hidden):
            raise ValueError('hidden must contain positive integer layer sizes')
        d = int(cfg['d'])
        if not 1 <= d < hidden[-1]:
            raise ValueError('ViM d must leave a nonempty principal and residual subspace')
        for k in ('epochs', 'patience', 'batch_size'):
            if int(cfg[k]) <= 0: raise ValueError(k + ' must be positive')
        self.config_ = cfg
        self.n_features_in_ = X.shape[1]
        random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
        device = torch.device(cfg['device'])
        self.model_ = _build_mlp(X.shape[1], hidden, len(self.classes_), float(cfg['dropout'])).to(device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        loss_fn = nn.CrossEntropyLoss()
        xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(np.searchsorted(self.classes_, y), dtype=torch.long)
        xv = torch.tensor(X_dev, dtype=torch.float32, device=device)
        yv = torch.tensor(np.searchsorted(self.classes_, y_dev), dtype=torch.long, device=device)
        generator = torch.Generator().manual_seed(cfg['seed'])
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt, yt),
                    batch_size=int(cfg['batch_size']), shuffle=True, generator=generator)
        # Dev-selection chi dung chon checkpoint; Test va Dev-calibration khong tham gia.
        best_f1, best_loss, stale, best_state = -np.inf, np.inf, 0, None
        self.history_ = []
        for epoch in range(int(cfg['epochs'])):
            self.model_.train(); total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(); loss = loss_fn(self.model_(xb), yb)
                if not torch.isfinite(loss): raise ValueError('Non-finite MLP training loss')
                loss.backward(); optimizer.step()
                total_loss += float(loss.detach()) * len(xb)
            self.model_.eval()
            with torch.no_grad():
                lv = self.model_(xv); val_loss = float(loss_fn(lv, yv))
                prediction = self.classes_[lv.argmax(dim=1).cpu().numpy()]
            f1 = float(f1_score(y_dev, prediction, labels=self.classes_, average='macro', zero_division=0))
            self.history_.append(dict(epoch=epoch+1, train_loss=total_loss/len(X),
                                      dev_loss=val_loss, dev_macro_f1=f1))
            # [SUA] cai thien = macro-F1 tang; hoa macro-F1 thi dev loss giam.
            improved = f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and val_loss < best_loss - 1e-8)
            if improved:
                best_f1, best_loss, stale = f1, val_loss, 0
                best_state = copy.deepcopy(self.model_.state_dict())
                self.best_epoch_ = epoch+1
            else:
                stale += 1
                if stale >= int(cfg['patience']): break
        if best_state is None: raise ValueError('MLP failed to produce a valid checkpoint')
        self.model_.load_state_dict(best_state)
        self.model_.cpu().eval()  # Luu tren CPU de nap lai duoc ca khi may khong co GPU
        features, logits = self._features_logits(X)
        W = self.model_.classifier.weight.detach().numpy().astype(float)
        b = self.model_.classifier.bias.detach().numpy().astype(float)
        self.fit_vim(features, logits, W, b, d)
        return self

    def fit_vim(self, features, logits, W, b, d):
        """Hoc goc toa do, khong gian con va alpha chi tu bieu dien/logits K-U Train."""
        F, Z = _matrix(features), _matrix(logits)
        W, b = np.asarray(W, float), np.asarray(b, float)
        if W.shape != (Z.shape[1], F.shape[1]) or b.shape != (Z.shape[1],) or len(F) != len(Z):
            raise ValueError('Inconsistent classifier and feature shapes')
        if not 1 <= d < F.shape[1]: raise ValueError('Invalid ViM principal dimension')
        # Goc toa do ViM phu thuoc trong so va bias cua lop phan loai cuoi.
        self.u_ = -np.linalg.pinv(W) @ b
        centered = F-self.u_
        # Moment bac hai cua f-u; khong tru them trung binh cua tap da dich.
        moment = centered.T @ centered / len(centered)
        eigenvalues, eigenvectors = np.linalg.eigh(moment)
        # eigh tra tri rieng tang dan; giu cac huong it phuong sai lam phan du.
        self.residual_basis_ = eigenvectors[:, :F.shape[1]-d]
        self.eigenvalues_ = eigenvalues
        residual = np.linalg.norm(centered @ self.residual_basis_, axis=1)
        denominator, numerator = float(residual.mean()), float(Z.max(axis=1).mean())
        if denominator <= 1e-12 or numerator <= 0:
            raise ValueError('ViM needs positive mean maximum logit and nonzero mean residual; '
                             'inspect training and reduce d using Dev-selection, not Test')
        # Can bang thang do phan du va logit lon nhat tren Train.
        self.alpha_ = numerator / denominator
        return self

    def score_features(self, features, logits):
        F, Z = _matrix(features), _matrix(logits)
        residual = np.linalg.norm((F-self.u_) @ self.residual_basis_, axis=1)
        return self.alpha_ * residual - logsumexp(Z, axis=1)

    def _features_logits(self, X):
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_: raise ValueError('Feature dimension mismatch')
        torch, _ = _torch()
        self.model_.eval()  # dropout luon tat khi trich xuat bieu dien
        features, logits = [], []
        with torch.no_grad():
            for start in range(0, len(X), 1024):
                f = self.model_.features(torch.tensor(X[start:start+1024],dtype=torch.float32))
                features.append(f.numpy()); logits.append(self.model_.classifier(f).numpy())
        return np.vstack(features).astype(float), np.vstack(logits).astype(float)

    def score_predict(self, X):
        features, logits = self._features_logits(X)
        return self.score_features(features, logits), self.classes_[logits.argmax(axis=1)]

    @staticmethod
    def virtual_class_value(score):
        return expit(score)
