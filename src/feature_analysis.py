"""RQ2: scale a_g, cosine/Euclidean cap goc-packed, kha nang phan biet ho, trong so PAW.
Chi dung Train/Dev-selection khi xay dung; khong nhan Test de chon trong so.

[SUA] so voi ban cu (doi chieu kich ban muc 8, muc 4, muc 6, muc 7):
  1. a_g dung k0 = 5 doc lap voi k du doan (ban cu dung chinh k da chon) va
     lay trung vi cua TAT CA khoang cach k0-NN (ban cu chi lay khoang cach duong).
     Chi khi a_g <= 1e-8 moi dung trung vi cac khoang cach duong K-U Dev-selection
     -> K-U Train (quy tac du phong, co ghi nhan). Khong co khoang cach duong thi
     nhom bi loai, khong dat scale gia.
  2. Stability S_g la trung binh PHAN CAP: phien ban -> original_id -> ho -> ccac ho
     (ban cu trung binh phang tren cac cap).
  3. Them stability Euclidean S^E_g = 1/(1+D_g), D_g = trung binh phan cap cua
     ||z_U - z_P|| / a_g (bien the V5); them bo trong so 'euclid' = S^E * F.
  4. Tap nhom hop le chung: nhom phai co a_g hop le va it nhat mot cap cosine hop le
     (chuan > 1e-8 o ca hai phia). Nhom bi loai dong nhat khoi moi bien the nhom.
  5. Chon k trong {1,3,5,7,11,15} bang Group-wise KNN (w=1/G) tren K-U Dev-selection
     SAU khi co a_g, roi moi tinh F_g bang k do (ban cu chon k bang Standard KNN).
  6. Bo phieu hoa -> tong khoang cach nho hon -> ma nhan nho hon.
  7. Them Retain_g, F_{g,U}, F_{g,P} (kich ban 5).
"""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from .config import KNOWN
from .models import vote_labels, KNNDetector

EPS = 1e-8
DEFAULT_K_CANDIDATES = (1, 3, 5, 7, 11, 15)


# ---------------------------------------------------------------- tien ich ----
def hierarchical_weights(families, originals):
    """Trong so phan cap, tong bang 1.

    Moi ho co mat chiem 1/F; trong ho moi original_id chiem 1/n_f; trong original
    moi phien ban chiem 1/m_i. Dung cho S_g, D_g, Retain va cac bang gop theo kich ban.
    """
    families, originals = list(families), list(originals)
    if len(families) != len(originals):
        raise ValueError('families/originals length mismatch')
    if not families:
        return np.array([])
    fam_set = sorted(set(families))
    n_orig = {f: len({o for fam, o in zip(families, originals) if fam == f}) for f in fam_set}
    m = {}
    for o in originals:
        m[o] = m.get(o, 0) + 1
    return np.array([1.0 / (len(fam_set) * n_orig[f] * m[o]) for f, o in zip(families, originals)])


def _hier_mean(values, families, originals):
    """Trung binh phan cap cua cac gia tri hop le (khong NaN)."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if not ok.any():
        return None
    fam = [f for f, k in zip(families, ok) if k]
    org = [o for o, k in zip(originals, ok) if k]
    w = hierarchical_weights(fam, org)
    return float(np.sum(w * v[ok]))


def _neighbors(train, query, k):
    distance = cdist(query, train, metric='euclidean')
    # Thu tu on dinh giup ket qua lap lai duoc khi nhieu khoang cach bang nhau.
    index = np.argsort(distance, axis=1, kind='stable')[:, :k]
    return np.take_along_axis(distance, index, axis=1), index


def _knn_predict(train, ytrain, query, k):
    d, idx = _neighbors(train, query, k)
    return vote_labels(ytrain[idx], d, 5)


def _cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= EPS or nb <= EPS:
        return None
    return float(np.clip(np.dot(a, b) / (na * nb), -1., 1.))


def _centroid_predict(train, labels, query):
    centers = np.stack([train[labels == i].mean(axis=0) for i in range(5)])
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


def _summary(values):
    valid = np.array([v for v in values if v is not None and np.isfinite(v)], float)
    n = len(values)
    if not len(valid):
        return {'n_pairs': n, 'n_valid': 0, 'n_invalid': n, 'mean': None, 'std': None,
                'q05': None, 'q25': None, 'median': None, 'q75': None, 'iqr': None, 'q95': None}
    q = np.quantile(valid, [.05, .25, .5, .75, .95])
    return {'n_pairs': n, 'n_valid': int(len(valid)), 'n_invalid': int(n - len(valid)),
            'mean': float(valid.mean()), 'std': float(valid.std(ddof=0)),
            'q05': float(q[0]), 'q25': float(q[1]), 'median': float(q[2]), 'q75': float(q[3]),
            'iqr': float(q[3] - q[1]), 'q95': float(q[4])}


# ------------------------------------------------------------ thang a_g (k0) --
def compute_group_scales(Xtrain, Xsel_ku, groups, k0=5):
    """a_g cho tung nhom (muc 8 cua kich ban).

    * Tap tham chieu: CHI K-U Train. Truy van: CHI K-U Dev-selection.
    * Moi mau truy van lay k0 lang gieng gan nhat trong K-U Train, rieng tung nhom.
    * a_g = trung vi cua TAT CA khoang cach do (k0 doc lap voi k du doan).
    * Neu a_g <= 1e-8: trung vi cac khoang cach duong giua K-U Dev-selection va
      K-U Train trong nhom do (ghi nhan 'fallback'); khong co khoang cach duong
      thi nhom bi loai (valid=False; scale luu bang 1.0 chi de vector hop le,
      trong so luon bang 0).
    """
    Xtrain, Xsel_ku = np.asarray(Xtrain, float), np.asarray(Xsel_ku, float)
    if not isinstance(k0, (int, np.integer)) or not 1 <= k0 <= len(Xtrain):
        raise ValueError('k0 must be an integer in [1, train size]')
    out = []
    for g in groups:
        sl = slice(int(g['start']), int(g['stop']))
        tr, se = Xtrain[:, sl], Xsel_ku[:, sl]
        dist, _ = _neighbors(tr, se, k0)
        median_all = float(np.median(dist))
        rule, a, valid = 'median_k0_neighbors', median_all, True
        if not np.isfinite(median_all) or median_all <= EPS:
            full = cdist(se, tr, metric='euclidean').ravel()
            pos = full[full > EPS]
            if pos.size:
                rule, a = 'fallback_median_positive_distances', float(np.median(pos))
            else:
                rule, a, valid = 'excluded_no_positive_distance', 1.0, False
        out.append({'name': g['name'], 'scale': float(a), 'valid': bool(valid), 'rule': rule,
                    'k0': int(k0), 'median_k0_neighbors': median_all,
                    'n_queries': int(len(se)), 'n_reference': int(len(tr))})
    return out


# ------------------------------------------------------------------ chon k ----
def select_k(Xtrain, ytrain, Xku_sel, yku_sel, groups, scales, active, candidates=DEFAULT_K_CANDIDATES):
    """Chon k bang macro-F1 5 ho cua Group-wise KNN (w_g = 1/G) tren K-U Dev-selection.

    Hoa -> k nho hon. Chi dung Train va K-U Dev-selection.
    """
    active = np.asarray(active, bool)
    if not active.any():
        raise ValueError('No active feature group')
    w = np.where(active, 1.0 / active.sum(), 0.0)
    rows = []
    for k in sorted(set(int(c) for c in candidates)):
        if not 1 <= k <= len(Xtrain):
            raise ValueError('Invalid candidate k: %s' % k)
        model = KNNDetector().fit(Xtrain, ytrain, k=k, groups=groups, scales=scales, weights=w)
        _, pred = model.score_predict(Xku_sel)
        rows.append({'k': k, 'macro_f1': float(f1_score(yku_sel, pred, labels=list(range(5)),
                                                        average='macro', zero_division=0))})
    best = sorted(rows, key=lambda r: (-r['macro_f1'], r['k']))[0]['k']
    return int(best), rows


# ---------------------------------------------------------------- RQ2 chinh ---
def analyze_groups(Xtrain, ytrain, Xsel, rows_sel, groups, k=None, k0=5,
                   k_candidates=DEFAULT_K_CANDIDATES):
    """Tinh RQ2 va trong so PAW chi bang K-U/K-P Dev-selection.

    Thu tu (kich ban muc 8): a_g (k0=5) -> tap nhom hop le -> chon k -> F_g -> S_g,
    S^E_g -> trong so. Neu k duoc truyen vao thi khong chon lai (kiem thu).
    """
    Xtrain, Xsel = np.asarray(Xtrain, float), np.asarray(Xsel, float)
    ytrain = np.asarray(ytrain, int)
    if Xtrain.ndim != 2 or Xsel.ndim != 2 or Xtrain.shape[1] != Xsel.shape[1]:
        raise ValueError('Train and selection feature dimensions differ')
    if len(Xsel) != len(rows_sel) or len(Xtrain) != len(ytrain):
        raise ValueError('Metadata and feature rows differ')
    if not np.isfinite(Xtrain).all() or not np.isfinite(Xsel).all():
        raise ValueError('Non-finite features in group analysis')
    if set(ytrain.tolist()) != set(range(5)):
        raise ValueError('Need all five known train labels')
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

    # (1) a_g voi k0 = 5, chi K-U Train / K-U Dev-selection.
    scale_info = compute_group_scales(Xtrain, Xsel[ku], groups, k0)
    scales = [s['scale'] for s in scale_info]

    # (2) cap cosine/Euclid tren khong gian da chuan hoa Train.
    a_by = dict(zip(names, scales))
    pairs = []
    for name, sl in [('full_vector', slice(None))] + list(zip(names, slices)):
        for i, j in pair_indices:
            r = rows_sel[j]
            zu, zp = Xsel[i, sl], Xsel[j, sl]
            cos = _cosine(zu, zp)
            nu, npk = np.linalg.norm(zu), np.linalg.norm(zp)
            euclid = float(np.linalg.norm(zu - zp)) if cos is not None else None
            pairs.append({'group': name, 'family': r['family'], 'packer': r.get('packer', ''),
                          'original_id': r['original_id'],
                          'unpacked_sha256': rows_sel[i].get('sha256', ''),
                          'packed_sha256': r.get('sha256', ''),
                          'cosine': cos, 'euclid': euclid,
                          'delta': (euclid / a_by[name]) if (euclid is not None and name != 'full_vector') else None,
                          'norm_ratio': float(npk / nu) if nu > EPS else None})
    statistics = []
    for name in ['full_vector'] + names:
        selected = [r for r in pairs if r['group'] == name]
        for dimension in ('all', 'family', 'packer'):
            values = ['all'] if dimension == 'all' else sorted({r[dimension] for r in selected})
            for value in values:
                subset = selected if dimension == 'all' else [r for r in selected if r[dimension] == value]
                cs, es = _summary([r['cosine'] for r in subset]), _summary([r['euclid'] for r in subset])
                rs = _summary([r['norm_ratio'] for r in subset if r['cosine'] is not None])
                statistics.append({'group': name, 'stratification': dimension, 'value': value,
                                   'n_pairs': cs['n_pairs'], 'n_valid': cs['n_valid'],
                                   'n_zero_norm_pairs': cs['n_invalid'],
                                   'zero_norm_fraction': (cs['n_invalid'] / cs['n_pairs']) if cs['n_pairs'] else None,
                                   'cosine': {k_: cs[k_] for k_ in ('mean', 'std', 'q05', 'q25', 'median', 'q75', 'iqr', 'q95')},
                                   'euclid': {k_: es[k_] for k_ in ('mean', 'median', 'q25', 'q75', 'iqr')},
                                   'norm_ratio': {k_: rs[k_] for k_ in ('mean', 'median', 'q25', 'q75', 'iqr')},
                                   # giu khoa cu de tuong thich bao cao
                                   'mean': cs['mean'], 'median': cs['median']})

    # (3) S_g, D_g va tap nhom hop le chung.
    S, D, coverage, fam_missing = [], [], [], []
    for name in names:
        sel = [r for r in pairs if r['group'] == name and r['cosine'] is not None]
        fam = [r['family'] for r in sel]
        org = [r['original_id'] for r in sel]
        S.append(_hier_mean([r['cosine'] for r in sel], fam, org))
        D.append(_hier_mean([r['delta'] for r in sel], fam, org))
        coverage.append({'group': name, 'valid_pairs': len(sel), 'valid_originals': len(set(org)),
                         'total_pairs': len(pair_indices)})
        fam_missing.append(sorted(set(KNOWN) - set(fam)))
    active = [bool(si['valid'] and S[g] is not None and D[g] is not None) for g, si in enumerate(scale_info)]
    if not any(active):
        raise ValueError('No group has valid a_g and valid K-U/K-P cosine pairs')
    # Nhom bi loai: scale = 1, weight = 0 trong moi bien the.
    scales = [s if a else 1.0 for s, a in zip(scales, active)]

    # (4) k sau khi co a_g (Group-wise KNN, w=1/G).
    k_search = None
    if k is None:
        k, k_search = select_k(Xtrain, ytrain, Xsel[ku], ysel[ku], groups, scales, active, k_candidates)
    if not 1 <= k <= len(ytrain):
        raise ValueError('Invalid k')

    # (5) F_g, bao cao phan loai tung nhom (k da khoa).
    stability = [float((S[g] + 1) / 2) if active[g] else 0. for g in range(len(names))]
    stab_euclid = [float(1.0 / (1.0 + D[g])) if active[g] else 0. for g in range(len(names))]
    discrimination, classification = [], []
    for g, (name, sl) in enumerate(zip(names, slices)):
        tr, se = Xtrain[:, sl], Xsel[:, sl]
        knn_ku = _class_report(ysel[ku], _knn_predict(tr, ytrain, se[ku], k))
        # F_g chi lay Macro-F1 tren K-U Dev-selection; K-P chi de phan tich them.
        discrimination.append(knn_ku['macro_f1_5'] if active[g] else 0.)
        per_group = {'group': name, 'active': active[g], 'scale': scales[g], 'knn': {}, 'centroid': {}}
        for status, m in [('KU', ku), ('KP', ~ku)]:
            per_group['knn'][status] = _class_report(ysel[m], _knn_predict(tr, ytrain, se[m], k))
            pred, zq, zc = _centroid_predict(tr, ytrain, se[m])
            per_group['centroid'][status] = {**_class_report(ysel[m], pred),
                                            'zero_norm_queries': zq, 'zero_norm_centroids': zc}
        for method in ('knn', 'centroid'):
            a_, b_ = per_group[method]['KU']['macro_f1_5'], per_group[method]['KP']['macro_f1_5']
            per_group[method]['macro_f1_drop_KU_to_KP'] = (a_ - b_) if a_ is not None and b_ is not None else None
        per_group['packed_by_packer'] = {}
        for packer in sorted({r.get('packer', '') for r, is_ku in zip(rows_sel, ku) if not is_ku}):
            pm = np.array([(not is_ku) and r.get('packer', '') == packer for r, is_ku in zip(rows_sel, ku)])
            pred, zq, zc = _centroid_predict(tr, ytrain, se[pm])
            per_group['packed_by_packer'][packer] = {
                'knn': _class_report(ysel[pm], _knn_predict(tr, ytrain, se[pm], k)),
                'centroid': {**_class_report(ysel[pm], pred), 'zero_norm_queries': zq, 'zero_norm_centroids': zc}}
        classification.append(per_group)

    # (6) cac bo trong so (A1..A5). Tong = 1 tren cac nhom hop le.
    act = np.array(active, float)
    raw = {'equal': act,
           'stability': np.array(stability) * act,
           'discrimination': np.array(discrimination) * act,
           'full': np.array(stability) * np.array(discrimination) * act,
           'euclid': np.array(stab_euclid) * np.array(discrimination) * act}
    weights, unbuildable = {}, {}
    for name, v in raw.items():
        total = float(v.sum())
        if not np.isfinite(total) or total <= 0:
            weights[name] = None
            unbuildable[name] = 'tong diem chuan hoa trong so = %s; khong xay dung duoc bien the (khong ep ve trong so deu)' % total
        else:
            weights[name] = (v / total).tolist()
    return {'scales': scales, 'scale_info': scale_info, 'active_groups': active,
            'stability': stability, 'stability_cosine_raw': S,
            'stability_euclid': stab_euclid, 'euclid_distance_D': D,
            'discrimination': discrimination, 'weights': weights, 'unbuildable_variants': unbuildable,
            'pair_coverage': coverage, 'families_without_valid_pairs': dict(zip(names, fam_missing)),
            'pairs': pairs, 'group_statistics': statistics, 'classification': classification,
            'k': int(k), 'k0': int(k0), 'k_search': k_search,
            'scale_rule': 'median of all k0=5 nearest K-U Train distances for each K-U Dev-selection query; '
                          'fallback median of positive distances only when a_g <= 1e-8',
            'stability_rule': 'hierarchical mean (version -> original_id -> family -> families); S~=(S+1)/2',
            'euclid_rule': 'D_g = hierarchical mean of ||z_U - z_P|| / a_g over the same valid-cosine pairs; S^E = 1/(1+D_g)',
            'zero_norm_rule': 'pair undefined for cosine if a norm <= 1e-8; excluded from both S and D',
            'vote_tie_rule': 'most votes; tie -> smaller summed distance of voting neighbours; then smaller label'}


# ----------------------------------------------------- kich ban 5 (Test/Dev) ---
def discrimination_retention(Xtrain, ytrain, Xku, Xkp, pairs_meta, groups, k, active=None):
    """F_{g,U}, F_{g,P}, Delta F_g va Retain_g cho tung nhom + toan vector.

    Tap tham chieu: K-U Train; KHONG dung buoc tu choi Unknown; bo phan loai khong
    huan luyen lai bang K-P. pairs_meta[i] = dict(family, original_id) cua cap i;
    Xku[i], Xkp[i] la hai phia cua cap i (mot dong cho moi phien ban packed).

    Retain_g = sum v 1{h(xU)=y & h(xP)=y} / sum v 1{h(xU)=y}, v = trong so phan cap.
    Mau so 0 -> None (khong xac dinh).
    """
    Xtrain, Xku, Xkp = np.asarray(Xtrain, float), np.asarray(Xku, float), np.asarray(Xkp, float)
    ytrain = np.asarray(ytrain, int)
    if len(Xku) != len(Xkp) or len(Xku) != len(pairs_meta):
        raise ValueError('pair arrays differ in length')
    y = np.array([KNOWN.index(m['family']) for m in pairs_meta])
    v = hierarchical_weights([m['family'] for m in pairs_meta], [m['original_id'] for m in pairs_meta])
    results = []
    units = [('full_vector', slice(None), True)]
    for g_i, g in enumerate(groups):
        units.append((g['name'], slice(int(g['start']), int(g['stop'])),
                      True if active is None else bool(active[g_i])))
    for name, sl, ok in units:
        pu = _knn_predict(Xtrain[:, sl], ytrain, Xku[:, sl], k)
        pp = _knn_predict(Xtrain[:, sl], ytrain, Xkp[:, sl], k)
        f_u = float(f1_score(y, pu, labels=range(5), average='macro', zero_division=0, sample_weight=v))
        f_p = float(f1_score(y, pp, labels=range(5), average='macro', zero_division=0, sample_weight=v))
        den = float(np.sum(v * (pu == y)))
        num = float(np.sum(v * ((pu == y) & (pp == y))))
        results.append({
            'group': name, 'active': ok, 'n_pairs': int(len(y)),
            'F_U': f_u, 'F_P': f_p, 'delta_F': f_p - f_u,
            'F_U_unweighted': float(f1_score(y, pu, labels=range(5), average='macro', zero_division=0)),
            'F_P_unweighted': float(f1_score(y, pp, labels=range(5), average='macro', zero_division=0)),
            'retain': (num / den) if den > 0 else None,
            'retain_denominator': den,
            'confusion_U': confusion_matrix(y, pu, labels=range(5), sample_weight=v).tolist(),
            'confusion_P': confusion_matrix(y, pp, labels=range(5), sample_weight=v).tolist()})
    return results


def pair_stability(Xku, Xkp, meta, groups, scales, active=None):
    """Thong ke on dinh cho cac cap (K-U, K-P) bat ky (Dev-selection hoac Test), kich ban 2.

    Cung dinh nghia voi analyze_groups: cosine trong khong gian da chuan hoa Train, cap co
    chuan <= 1e-8 la khong xac dinh (khong gan 1); S_g la trung binh phan cap; D_g va S^E_g
    dung cung tap cap hop le. Tra ve danh sach dong cho moi nhom (+ full_vector, khong co S^E).
    meta[i] = dict(family, original_id, packer).
    """
    Xku, Xkp = np.asarray(Xku, float), np.asarray(Xkp, float)
    fam = [m['family'] for m in meta]
    org = [m['original_id'] for m in meta]
    units = [('full_vector', slice(None), None, True)]
    for g_i, g in enumerate(groups):
        units.append((g['name'], slice(int(g['start']), int(g['stop'])), float(scales[g_i]),
                      True if active is None else bool(active[g_i])))
    rows = []
    for name, sl, a_g, ok in units:
        cos, eu, nr = [], [], []
        for u, p in zip(Xku[:, sl], Xkp[:, sl]):
            c = _cosine(u, p)
            cos.append(c)
            eu.append(float(np.linalg.norm(u - p)) if c is not None else None)
            nr.append(float(np.linalg.norm(p) / np.linalg.norm(u)) if c is not None else None)
        valid = [i for i, c in enumerate(cos) if c is not None]
        f_v, o_v = [fam[i] for i in valid], [org[i] for i in valid]
        S = _hier_mean([cos[i] for i in valid], f_v, o_v)
        D = _hier_mean([eu[i] / a_g for i in valid], f_v, o_v) if (a_g and valid) else None
        cs, es, rs = _summary(cos), _summary(eu), _summary(nr)
        rows.append({'group': name, 'active': ok, 'n_pairs': len(cos), 'n_valid_pairs': len(valid),
                     'n_valid_originals': len(set(o_v)), 'families_missing': ';'.join(sorted(set(KNOWN) - set(f_v))),
                     'S_g': S, 'S_tilde': (S + 1) / 2 if S is not None else None,
                     'cosine_mean': cs['mean'], 'cosine_median': cs['median'], 'cosine_iqr': cs['iqr'],
                     'euclid_mean': es['mean'], 'euclid_median': es['median'], 'euclid_iqr': es['iqr'],
                     'norm_ratio_median': rs['median'], 'D_g': D, 'S_euclid': (1 / (1 + D)) if D is not None else None})
    return rows
