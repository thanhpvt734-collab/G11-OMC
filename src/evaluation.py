from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, classification_report, confusion_matrix
from .config import KNOWN, UNSEEN, LABELS
from .feature_analysis import hierarchical_weights


def _target(row):
    if row['family'] in KNOWN:
        return KNOWN.index(row['family'])
    if row['family'] in UNSEEN:
        return 5
    raise ValueError('Unexpected family: ' + str(row['family']))


def _subsets(rows):
    result = {'KU': [], 'KP': [], 'UU': [], 'UP': []}
    for r in rows:
        state = r['packing_status']
        if state not in ('unpacked', 'packed'):
            raise ValueError('Evaluation requires verified packing status')
        if not np.isfinite(float(r['score'])) or int(r['prediction']) not in range(6):
            raise ValueError('Invalid score or prediction')
        prefix = 'K' if _target(r) < 5 else 'U'
        result[prefix + ('U' if state == 'unpacked' else 'P')].append(r)
    return result


def _wmean(flags, w):
    flags = np.asarray(flags, float)
    return float(np.average(flags, weights=w)) if w is not None else float(flags.mean())


def _subset_metrics(rows, known, weights=None):
    """Chi so mot trang thai. weights=None -> trong so phan cap trong trang thai do."""
    if not rows:
        return {'n': 0, 'n_originals': 0, 'accuracy': None, 'frr': None,
                'fnr': None, 'recall_unknown': None, 'wrong_known_family_rate': None}
    pred = np.array([int(r['prediction']) for r in rows]); y = np.array([_target(r) for r in rows])
    w = hierarchical_weights([r['family'] for r in rows], [r['original_id'] for r in rows]) if weights is None else weights
    out = {'n': len(rows), 'n_originals': len({r['original_id'] for r in rows}),
           'accuracy': _wmean(pred == y, w),
           'frr': _wmean(pred == 5, w) if known else None,
           'fnr': _wmean(pred != 5, w) if not known else None,
           'recall_unknown': _wmean(pred == 5, w) if not known else None,
           'wrong_known_family_rate': _wmean((pred != y) & (pred != 5), w) if known else None,
           'accuracy_raw': float(np.mean(pred == y)),
           'frr_raw': float(np.mean(pred == 5)) if known else None,
           'fnr_raw': float(np.mean(pred != 5)) if not known else None,
           'recall_unknown_raw': float(np.mean(pred == 5)) if not known else None}
    return out


def _auc(known, unseen):
    """AUROC lop duong = unseen; diem lon hon = bat thuong hon (nghieng ve unseen).

    Ban chinh dung trong so phan cap trong moi nhom; tra ve (co_trong_so, tho).
    """
    if not known or not unseen:
        return None
    y = [0] * len(known) + [1] * len(unseen)
    score = [float(r['score']) for r in known + unseen]
    wk = hierarchical_weights([r['family'] for r in known], [r['original_id'] for r in known])
    wu = hierarchical_weights([r['family'] for r in unseen], [r['original_id'] for r in unseen])
    try:
        return float(roc_auc_score(y, score, sample_weight=np.r_[wk, wu]))
    except ValueError:
        return None


def _auc_raw(known, unseen):
    if not known or not unseen:
        return None
    return float(roc_auc_score([0] * len(known) + [1] * len(unseen),
                              [float(r['score']) for r in known + unseen]))


def _matched_pairs(unpacked, packed):
    """Ghep mot quan sat goc cho moi phien ban sau packing.

    Neu mot goc co nhieu ban packed, lap lai quan sat goc tuong ung de hai
    phia co trong so bang nhau. Bootstrap van giu nguyen cac cap cua cung goc.
    """
    lookup = {r['original_id']: r for r in unpacked}
    paired_packed = [r for r in packed if r['original_id'] in lookup]
    paired_unpacked = [lookup[r['original_id']] for r in paired_packed]
    return paired_unpacked, paired_packed


def mixed_weights(s):
    """Trong so bang open-set gop: K-U 0,25; K-P 0,25; U-U 0,50 (U-P ngoai bo chinh)."""
    parts = [('KU', .25), ('KP', .25), ('UU', .5)]
    rows, w = [], []
    for name, mass in parts:
        rr = s[name]
        if not rr:
            continue
        rows.extend(rr)
        w.extend(mass * hierarchical_weights([r['family'] for r in rr], [r['original_id'] for r in rr]))
    w = np.asarray(w, float)
    return rows, (w / w.sum() if len(w) else w)


def _core_metrics(rows):
    s = _subsets(rows)
    sm = {name: _subset_metrics(rr, name.startswith('K')) for name, rr in s.items()}
    # Bo danh gia chinh khong tron unseen-packed vao unseen-unpacked.
    main, w = mixed_weights(s)
    macro = macro_raw = None
    if main:
        yy, pp = [_target(r) for r in main], [int(r['prediction']) for r in main]
        macro = float(f1_score(yy, pp, labels=range(6), average='macro', zero_division=0, sample_weight=w))
        macro_raw = float(f1_score(yy, pp, labels=range(6), average='macro', zero_division=0))
    known_pool = s['KU'] + s['KP']
    auc_known = None
    if known_pool and s['UU']:
        wk = np.r_[.5 * hierarchical_weights([r['family'] for r in s['KU']], [r['original_id'] for r in s['KU']]) if s['KU'] else [],
                   .5 * hierarchical_weights([r['family'] for r in s['KP']], [r['original_id'] for r in s['KP']]) if s['KP'] else []]
        wu = hierarchical_weights([r['family'] for r in s['UU']], [r['original_id'] for r in s['UU']])
        try:
            auc_known = float(roc_auc_score([0] * len(known_pool) + [1] * len(s['UU']),
                                            [float(r['score']) for r in known_pool + s['UU']],
                                            sample_weight=np.r_[wk, wu]))
        except ValueError:
            auc_known = None
    return {'subsets': sm, 'macro_f1_6': macro, 'macro_f1_6_unweighted': macro_raw,
            'auroc': {'KU_vs_UU': _auc(s['KU'], s['UU']), 'KP_vs_UU': _auc(s['KP'], s['UU']),
                      'known_vs_UU': auc_known,
                      'KU_vs_UU_raw': _auc_raw(s['KU'], s['UU']), 'KP_vs_UU_raw': _auc_raw(s['KP'], s['UU'])}}


def error_breakdown(s):
    """Tach ba co che loi (kich ban muc 2.4): tu choi / gan sai ho known / chap nhan unseen."""
    out = {}
    kp = s['KP']
    if kp:
        pred = np.array([int(r['prediction']) for r in kp]); y = np.array([_target(r) for r in kp])
        w = hierarchical_weights([r['family'] for r in kp], [r['original_id'] for r in kp])
        out['KP_rejected_to_unknown'] = _wmean(pred == 5, w)
        out['KP_assigned_to_other_known'] = _wmean((pred != y) & (pred != 5), w)
        out['KP_correct'] = _wmean(pred == y, w)
        out['KP_counts'] = {'n': len(kp), 'rejected': int((pred == 5).sum()),
                            'other_known': int(((pred != y) & (pred != 5)).sum()),
                            'correct': int((pred == y).sum())}
        out['KP_confusion_5x6_counts'] = confusion_matrix(y, pred, labels=list(range(6)))[:5].tolist()
        out['KP_by_family'] = {KNOWN[c]: {'n': int((y == c).sum()), 'rejected': int(((y == c) & (pred == 5)).sum()),
                                          'other_known': int(((y == c) & (pred != 5) & (pred != c)).sum())}
                               for c in range(5)}
    uu = s['UU']
    if uu:
        pred = np.array([int(r['prediction']) for r in uu])
        w = hierarchical_weights([r['family'] for r in uu], [r['original_id'] for r in uu])
        out['UU_accepted_into_known'] = _wmean(pred != 5, w)
        out['UU_rejected_unknown'] = _wmean(pred == 5, w)
        out['UU_counts'] = {'n': len(uu), 'accepted': int((pred != 5).sum()), 'rejected': int((pred == 5).sum())}
        out['UU_accepted_by_target_family'] = {}
        for f in UNSEEN:
            m = [i for i, r in enumerate(uu) if r['family'] == f]
            out['UU_accepted_by_target_family'][f] = {
                'n': len(m), 'accepted_into': {KNOWN[c]: int(sum(pred[i] == c for i in m)) for c in range(5)}}
    return out


def evaluate_records(rows):
    """Danh gia mot phuong phap/nguong; bao rieng unseen-packed ngoai tap chinh."""
    rows = list(rows); s = _subsets(rows); result = _core_metrics(rows)
    # Bo danh gia chinh khong tron unseen-packed vao unseen-unpacked.
    main, mw = mixed_weights(s)
    y, pred = [_target(r) for r in main], [int(r['prediction']) for r in main]
    result['labels'] = LABELS
    result['confusion_matrix_6'] = confusion_matrix(y, pred, labels=range(6)).tolist()  # so dem tho
    result['confusion_matrix_6_weighted'] = (confusion_matrix(y, pred, labels=range(6), sample_weight=mw).tolist()
                                              if main else [])
    result['error_breakdown'] = error_breakdown(s)
    result['per_label'] = classification_report(y, pred, labels=range(6), target_names=LABELS,
                                                output_dict=True, zero_division=0) if main else {}
    result['unseen_by_family'] = {
        family: {status: _subset_metrics([r for r in s[status] if r['family'] == family], False)
                 for status in ('UU', 'UP')} for family in UNSEEN}
    by_packer = {}
    for packer in sorted({r.get('packer', '') for r in s['KP']}):
        packed = [r for r in s['KP'] if r.get('packer', '') == packer]
        unpacked, paired_packed = _matched_pairs(s['KU'], packed)
        wp = hierarchical_weights([r['family'] for r in paired_packed], [r['original_id'] for r in paired_packed])
        u, p = _subset_metrics(unpacked, True, wp), _subset_metrics(paired_packed, True, wp)
        by_packer[packer] = {'KU': u, 'KP': p, 'UU': _subset_metrics(s['UU'], False),
                            'packed_without_test_original': len(packed) - len(paired_packed),
                            'delta_frr': p['frr'] - u['frr'] if u['n'] and p['n'] else None,
                            'delta_accuracy': (p['accuracy'] - u['accuracy']) if u['n'] and p['n'] else None,
                            'auroc_KU_UU': _auc(unpacked, s['UU']),
                            'auroc_KP_UU': _auc(paired_packed, s['UU'])}
    result['paired_rq1_by_packer'] = by_packer
    result['paired_weighting'] = 'Hierarchical weights (family -> original_id -> version); one KU observation per KP variant, matched by original_id within packer'
    result['primary_population'] = 'K-U (0.25) + K-P (0.25) + U-U (0.50); unseen-packed reported separately'
    return result


def cluster_bootstrap_indices(rows, rng):
    """Lay mau lai co hoan lai theo cum original_id, PHAN TANG THEO HO.

    Moi phien ban cua mot original_id di cung cum. Trong tung ho lay dung so cum cua ho do.
    [SUA] ban cu lay lai khong phan tang.
    """
    clusters, family_of = defaultdict(list), {}
    for i, row in enumerate(rows):
        if not row.get('original_id'):
            raise ValueError('Bootstrap requires original_id on every row')
        clusters[row['original_id']].append(i)
        family_of.setdefault(row['original_id'], row['family'])
    by_family = defaultdict(list)
    for key in clusters:
        by_family[family_of[key]].append(key)
    picked, tags = [], []
    for family in sorted(by_family):
        keys = sorted(by_family[family])
        chosen = rng.integers(0, len(keys), size=len(keys))
        for n, c in enumerate(chosen):
            picked.extend(clusters[keys[c]])
            # Nhan duy nhat cho moi lan boc: mot cum boc 2 lan phai co trong so gap doi.
            tags.extend(['%s#%d#%s' % (keys[c], n, family)] * len(clusters[keys[c]]))
    return np.array(picked, dtype=int), tags


def _flatten_core(metrics):
    out = {'macro_f1_6': metrics['macro_f1_6']}
    for name, subset in metrics['subsets'].items():
        for metric in ('accuracy', 'frr', 'fnr', 'recall_unknown', 'wrong_known_family_rate'):
            out[name + '.' + metric] = subset[metric]
    out.update({'auroc.' + key: value for key, value in metrics['auroc'].items()})
    return out


def _flatten_breakdown(rows):
    eb = error_breakdown(_subsets(rows))
    return {'KP_rejected_to_unknown': eb.get('KP_rejected_to_unknown'),
            'KP_assigned_to_other_known': eb.get('KP_assigned_to_other_known'),
            'UU_accepted_into_known': eb.get('UU_accepted_into_known')}


def _bootstrap_statistics(rows):
    out = _flatten_core(_core_metrics(rows))
    out.update(_flatten_breakdown(rows))
    s = _subsets(rows)
    for family in UNSEEN:
        subset = [r for r in s['UU'] if r['family'] == family]
        out['UU.' + family + '.recall_unknown'] = _subset_metrics(subset, False)['recall_unknown']
    for packer in sorted({r.get('packer', '') for r in s['KP']}):
        kp = [r for r in s['KP'] if r.get('packer', '') == packer]
        ku, kp = _matched_pairs(s['KU'], kp)
        wp = hierarchical_weights([r['family'] for r in kp], [r['original_id'] for r in kp])
        u, p = _subset_metrics(ku, True, wp), _subset_metrics(kp, True, wp)
        out['paired.' + packer + '.delta_frr'] = p['frr'] - u['frr'] if ku and kp else None
    return out


def bootstrap_records(rows, n_boot=2000, seed=42):
    """Khoang tin cay phan vi 95%, lay lai cum original_id, khong lay roi tung ban.

    Mot lan lay lai co the thieu nhom du lieu. Chi so khong xac dinh duoc
    bo qua va so lan bootstrap hop le duoc bao rieng cho tung chi so.
    """
    rows = list(rows)
    if n_boot < 1:
        raise ValueError('n_boot must be positive')
    point = _bootstrap_statistics(rows); draws = {key: [] for key in point}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        indices, tags = cluster_bootstrap_indices(rows, rng)
        sample = []
        for i, tag in zip(indices, tags):
            r = dict(rows[i]); r['original_id'] = tag
            sample.append(r)
        metrics = _bootstrap_statistics(sample)
        for key, value in metrics.items():
            if value is not None and np.isfinite(value):
                draws[key].append(value)
    return {'n_boot': int(n_boot), 'seed': int(seed), 'unit': 'original_id', 'stratified_by': 'family',
            'n_originals': len({r['original_id'] for r in rows}),
            'intervals': {key: {'estimate': point[key], 'low': float(np.quantile(values, .025)) if values else None,
                                'high': float(np.quantile(values, .975)) if values else None,
                                'valid_replicates': len(values)} for key, values in draws.items()}}


def paired_bootstrap_difference(records_a, records_b, statistic, n_boot=2000, seed=42):
    """CI 95% cho chenh lech statistic(B) - statistic(A) giua hai phuong phap tren CUNG mau lay lai.

    records_a/records_b phai cung tap mau va cung thu tu (cung metadata Test). Lay lai theo
    cum original_id, phan tang ho; moi lan lay lai tinh chenh lech truc tiep (kich ban muc 8).
    statistic(rows) -> so hoac None.
    """
    if len(records_a) != len(records_b):
        raise ValueError('Paired records must align')
    for ra, rb in zip(records_a, records_b):
        if ra['original_id'] != rb['original_id'] or ra['packing_status'] != rb['packing_status']:
            raise ValueError('Paired records are not aligned')
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx, tags = cluster_bootstrap_indices(records_a, rng)
        sa, sb = [], []
        for i, tag in zip(idx, tags):
            ra, rb = dict(records_a[i]), dict(records_b[i])
            ra['original_id'] = rb['original_id'] = tag
            sa.append(ra); sb.append(rb)
        va, vb = statistic(sa), statistic(sb)
        if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
            diffs.append(vb - va)
    pa, pb = statistic(list(records_a)), statistic(list(records_b))
    return {'estimate': (pb - pa) if pa is not None and pb is not None else None,
            'low': float(np.quantile(diffs, .025)) if diffs else None,
            'high': float(np.quantile(diffs, .975)) if diffs else None,
            'valid_replicates': len(diffs), 'n_boot': int(n_boot)}
