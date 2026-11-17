"""RQ2: cosine cap goc/packed, kha nang phan biet ho va trong so PAW.
Chi dung Train/Dev-selection; khong nhan Test de chon trong so."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, classification_report, f1_score
from .config import KNOWN


def _vote(labels):
    """Bo phieu da so; neu hoa thi chon ma nhan nho nhat."""
    return np.array([np.bincount(row, minlength=5).argmax() for row in labels])


def _neighbors(train, query, k):
    distance = cdist(query, train, metric='euclidean')
    # Thu tu on dinh giup ket qua lap lai duoc khi nhieu khoang cach bang nhau.
    index = np.argsort(distance, axis=1, kind='stable')[:, :k]
    return np.take_along_axis(distance, index, axis=1), index


def _cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm <= 1e-12:
        return None
    return float(np.clip(np.dot(a, b) / norm, -1., 1.))


def _centroid_predict(train, labels, query):
    centers = np.stack([train[labels == i].mean(axis=0) for i in range(5)])
    # Cosine khong xac dinh khong duoc thang cosine hop le, ke ca cosine am.
    # Neu tat ca khong xac dinh/hoa, chon ma nhan nho nhat nhu baseline B1.
    cn = np.linalg.norm(centers, axis=1, keepdims=True)
    qn = np.linalg.norm(query, axis=1, keepdims=True)
    scores = (query / np.maximum(qn, 1e-12)) @ (centers / np.maximum(cn, 1e-12)).T
    scores[(qn <= 1e-12).ravel(), :] = -np.inf
    scores[:, (cn <= 1e-12).ravel()] = -np.inf
    return scores.argmax(axis=1), int(np.sum(qn <= 1e-12)), int(np.sum(cn <= 1e-12))


def _class_report(y, pred):
    if len(y) == 0:
        return {'n': 0, 'accuracy': None, 'macro_f1_5': None, 'per_label': {}}
    return {'n': int(len(y)), 'accuracy': float(accuracy_score(y, pred)),
            'macro_f1_5': float(f1_score(y, pred, labels=range(5), average='macro', zero_division=0)),
            'per_label': classification_report(y, pred, labels=range(5), target_names=KNOWN,
                                               output_dict=True, zero_division=0)}


def _cosine_summary(records):
    valid = np.array([r['cosine'] for r in records if r['cosine'] is not None])
    n = len(records)
    return {'n_pairs': n, 'n_valid': len(valid), 'n_zero_norm_pairs': n - len(valid),
            'zero_norm_fraction': (n - len(valid)) / n if n else None,
            'mean': float(valid.mean()) if len(valid) else None,
            'std': float(valid.std(ddof=0)) if len(valid) else None,
            'q05': float(np.quantile(valid, .05)) if len(valid) else None,
            'median': float(np.median(valid)) if len(valid) else None,
            'q95': float(np.quantile(valid, .95)) if len(valid) else None}


def analyze_groups(Xtrain, ytrain, Xsel, rows_sel, groups, k):
    """Tinh RQ2 va trong so PAW chi bang K-U/K-P Dev-selection.

    a_g la trung vi cac khoang cach duong toi k lang gieng K-U Train
    cua moi mau K-U Dev-selection trong nhom g. Nhom khong bien thien
    tren Train hoac khong co khoang cach duong duoc gan weight=0, scale=1.
    Khong co cosine hop le thi stability=0; khong tu coi la on dinh hoan hao.
    """
    Xtrain, Xsel = np.asarray(Xtrain, float), np.asarray(Xsel, float)
    ytrain = np.asarray(ytrain, int)
    if Xtrain.ndim != 2 or Xsel.ndim != 2 or Xtrain.shape[1] != Xsel.shape[1]:
        raise ValueError('Train and selection feature dimensions differ')
    if len(Xsel) != len(rows_sel) or len(Xtrain) != len(ytrain):
        raise ValueError('Metadata and feature rows differ')
    if not np.isfinite(Xtrain).all() or not np.isfinite(Xsel).all():
        raise ValueError('Non-finite features in group analysis')
    if set(ytrain.tolist()) != set(range(5)) or not 1 <= k <= len(ytrain):
        raise ValueError('Need all five known train labels and a valid k')
    for r in rows_sel:
        if r['family'] not in KNOWN or r['packing_status'] not in ('unpacked', 'packed'):
            raise ValueError('Group analysis accepts verified known selection samples only')
        if r.get('split', 'dev_selection') != 'dev_selection':
            raise ValueError('RQ2 may only use dev_selection')
    ysel = np.array([KNOWN.index(r['family']) for r in rows_sel])
    ku = np.array([r['packing_status'] == 'unpacked' for r in rows_sel])
    if not ku.any():
        raise ValueError('No K-U Dev-selection rows')
    originals = {}
    for i, r in enumerate(rows_sel):
        if ku[i]:
            if r['original_id'] in originals:
                raise ValueError('Multiple unpacked records for one original_id')
            originals[r['original_id']] = i
    # Chi ghep cap cung original_id trong Dev-selection; khong doc Test.
    pair_indices = []
    for j, r in enumerate(rows_sel):
        if not ku[j]:
            if r['original_id'] not in originals:
                raise ValueError('Packed selection record lacks matching unpacked original')
            i = originals[r['original_id']]
            if rows_sel[i]['family'] != r['family']:
                raise ValueError('A packing pair has conflicting family labels')
            pair_indices.append((i, j))
    if not pair_indices:
        raise ValueError('PAW stability requires verified K-U/K-P Dev-selection pairs')
    names = [g['name'] for g in groups]
    if len(set(names)) != len(names) or 'full_vector' in names:
        raise ValueError('Feature groups must have unique names distinct from full_vector')
    slices = [slice(int(g['start']), int(g['stop'])) for g in groups]
    covered = [i for s in slices for i in range(s.start, s.stop)]
    if sorted(covered) != list(range(Xtrain.shape[1])):
        raise ValueError('Groups must partition all feature columns once')
    pairs = []
    for name, sl in [('full_vector', slice(None))] + list(zip(names, slices)):
        for i, j in pair_indices:
            r = rows_sel[j]
            pairs.append({'group': name, 'family': r['family'], 'packer': r.get('packer', ''),
                          'original_id': r['original_id'],
                          'unpacked_sha256': rows_sel[i].get('sha256', ''),
                          'packed_sha256': r.get('sha256', ''),
                          'cosine': _cosine(Xsel[i, sl], Xsel[j, sl])})
    statistics = []
    for name in ['full_vector'] + names:
        selected = [r for r in pairs if r['group'] == name]
        for dimension in ('all', 'family', 'packer'):
            values = ['all'] if dimension == 'all' else sorted({r[dimension] for r in selected})
            for value in values:
                subset = selected if dimension == 'all' else [r for r in selected if r[dimension] == value]
                statistics.append({'group': name, 'stratification': dimension, 'value': value,
                                   **_cosine_summary(subset)})
    # Voi moi nhom: tinh a_g, s_g, F_g va bao cao kha nang gan ho.
    scales, stability, discrimination, active, classification = [], [], [], [], []
    for name, sl in zip(names, slices):
        tr, se = Xtrain[:, sl], Xsel[:, sl]
        distances, nn = _neighbors(tr, se[ku], k)
        positive = distances[distances > 1e-12]
        use = bool(np.any(np.var(tr, axis=0) > 1e-12) and positive.size)
        scales.append(float(np.median(positive)) if use else 1.)
        active.append(use)
        cs = _cosine_summary([r for r in pairs if r['group'] == name])
        stability.append(float((cs['mean'] + 1) / 2) if cs['mean'] is not None and use else 0.)
        knn_ku = _class_report(ysel[ku], _vote(ytrain[nn]))
        # F_g chi lay Macro-F1 tren K-U Dev-selection; K-P chi de phan tich them.
        discrimination.append(knn_ku['macro_f1_5'] if use else 0.)
        per_group = {'group': name, 'active': use, 'scale': scales[-1], 'knn': {}, 'centroid': {}}
        for status, mask in [('KU', ku), ('KP', ~ku)]:
            _, idx = _neighbors(tr, se[mask], k)
            per_group['knn'][status] = _class_report(ysel[mask], _vote(ytrain[idx]))
            pred, zero_query, zero_center = _centroid_predict(tr, ytrain, se[mask])
            per_group['centroid'][status] = {**_class_report(ysel[mask], pred),
                                            'zero_norm_queries': zero_query, 'zero_norm_centroids': zero_center}
        for method in ('knn', 'centroid'):
            per_group[method]['macro_f1_drop_KU_to_KP'] = (
                per_group[method]['KU']['macro_f1_5'] - per_group[method]['KP']['macro_f1_5'])
        per_group['packed_by_packer'] = {}
        for packer in sorted({r.get('packer', '') for r, is_ku in zip(rows_sel, ku) if not is_ku}):
            pmask = np.array([not is_ku and r.get('packer', '') == packer
                              for r, is_ku in zip(rows_sel, ku)])
            _, idx = _neighbors(tr, se[pmask], k)
            pred, zero_query, zero_center = _centroid_predict(tr, ytrain, se[pmask])
            per_group['packed_by_packer'][packer] = {
                'knn': _class_report(ysel[pmask], _vote(ytrain[idx])),
                'centroid': {**_class_report(ysel[pmask], pred),
                             'zero_norm_queries': zero_query, 'zero_norm_centroids': zero_center}}
        classification.append(per_group)
    # Bon bo trong so tuong ung A1, A2, A3 va A4. A0 khong chia nhom.
    raw = {'equal': np.array(active, float), 'stability': np.array(stability),
           'discrimination': np.array(discrimination),
           'full': np.array(stability) * np.array(discrimination)}
    if raw['full'].sum() <= 0:
        raise ValueError('All PAW weights are zero; valid informative packing pairs are required')
    # Chuan hoa de tong trong so bang 1; PAW day du dung q_g=s_g*F_g.
    weights = {name: (v / v.sum()).tolist() for name, v in raw.items()}
    return {'scales': scales, 'stability': stability, 'discrimination': discrimination,
            'weights': weights, 'active_groups': active, 'pairs': pairs,
            'group_statistics': statistics, 'classification': classification, 'k': int(k),
            'scale_rule': 'median positive distances to k nearest train neighbors on K-U Dev-selection',
            'zero_norm_rule': 'cosine null; excluded from mean; no valid cosine gives stability zero',
            'vote_tie_rule': 'smallest integer label; equal distances use stable train row order'}
