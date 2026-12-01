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
    """Tach ba co che loi : tu choi / gan sai ho known / chap nhan unseen."""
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


def _bootstrap_records_reference(rows, n_boot=2000, seed=42):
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


def _paired_bootstrap_reference(records_a, records_b, statistic, n_boot=2000, seed=42):
    """CI 95% cho chenh lech statistic(B) - statistic(A) giua hai phuong phap tren CUNG mau lay lai.

    records_a/records_b phai cung tap mau va cung thu tu (cung metadata Test). Lay lai theo
    cum original_id, phan tang ho; moi lan lay lai tinh chenh lech truc tiep .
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

from collections import Counter
from functools import lru_cache

def metadata(rows):
    return tuple((r['family'], r['original_id'], r['packing_status'], r.get('packer', ''))
                 for r in rows)


@lru_cache(maxsize=2)
def multiplicities(keys, n_boot, seed):
    families = {}
    for family, original, *_ in keys:
        families.setdefault(family, set()).add(original)
    groups = [sorted(families[family]) for family in sorted(families)]
    order = {original: j for j, original in enumerate(x for group in groups for x in group)}
    col = [order[key[1]] for key in keys]
    draws = np.empty((n_boot, len(order)), dtype=np.int32)
    rng = np.random.default_rng(seed)
    for row in draws:
        start = 0
        for group in groups:
            size = len(group)
            row[start:start + size] = np.bincount(rng.integers(size, size=size), minlength=size)
            start += size
    return draws[:, col]


def ratio(numerator, denominator):
    out = np.full(np.broadcast_shapes(np.shape(numerator), np.shape(denominator)), np.nan)
    return np.divide(numerator, denominator, out=out, where=np.asarray(denominator) > 0)


def distributed_weights(draws, keys):
    result = np.zeros(draws.shape, dtype=float)
    groups = {}
    for i, (family, original, *_rest) in enumerate(keys):
        groups.setdefault(family, []).append(i)
    for idx in groups.values():
        counts = Counter(keys[i][1] for i in idx)
        weights = draws[:, idx] / [counts[keys[i][1]] for i in idx]
        result[:, idx] = np.nan_to_num(ratio(weights, weights.sum(axis=1, keepdims=True)))
    return np.nan_to_num(ratio(result, result.sum(axis=1, keepdims=True)))


def auc(score_known, score_unseen, weight_known, weight_unseen):
    # Sort once for each method. Collapse exact ties to use average ranks.
    score = np.r_[score_known, score_unseen]
    if not len(score_known) or not len(score_unseen):
        return np.full(len(weight_known), np.nan)
    order = np.argsort(score, kind='stable')
    breaks = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    neg = np.c_[weight_known, np.zeros_like(weight_unseen)]
    pos = np.c_[np.zeros_like(weight_known), weight_unseen]
    neg = np.add.reduceat(neg[:, order], breaks, axis=1)
    pos = np.add.reduceat(pos[:, order], breaks, axis=1)
    return ratio(np.sum(pos * (np.cumsum(neg, axis=1) - 0.5 * neg), axis=1),
                 pos.sum(axis=1) * neg.sum(axis=1))


def indicator_mean(weight, condition):
    return ratio(weight @ np.asarray(condition, dtype=float), weight.sum(axis=1))


def draw_metrics(rows, draws):
    keys = metadata(rows)
    target = np.array([_target(row) for row in rows])
    pred = np.array([int(row['prediction']) for row in rows])
    score = np.array([float(row['score']) for row in rows])
    packed = np.array([r['packing_status'] == 'packed' for r in rows])
    masks = {'KU': (target < 5) & ~packed, 'KP': (target < 5) & packed,
             'UU': (target == 5) & ~packed, 'UP': (target == 5) & packed}
    ws = {}
    out = {}
    for state, mask in masks.items():
        indices = np.flatnonzero(mask)
        w = distributed_weights(draws[:, indices], [keys[i] for i in indices])
        ws[state] = w
        y, p = target[mask], pred[mask]
        out[state + '.accuracy'] = indicator_mean(w, y == p)
        if state.startswith('K'):
            out[state + '.frr'] = indicator_mean(w, p == 5)
            out[state + '.wrong_known_family_rate'] = indicator_mean(w, (p != 5) & (p != y))
        else:
            out[state + '.fnr'] = indicator_mean(w, p != 5)
            out[state + '.recall_unknown'] = indicator_mean(w, p == 5)

    known = np.r_[score[masks['KU']], score[masks['KP']]]
    weights_known = 0.5 * np.c_[ws['KU'], ws['KP']]
    unseen = score[masks['UU']]
    for state in ('KU', 'KP'):
        out['auroc.' + state + '_vs_UU'] = auc(score[masks[state]], unseen, ws[state], ws['UU'])
        out['auroc.' + state + '_vs_UU_raw'] = auc(
            score[masks[state]], unseen, draws[:, masks[state]], draws[:, masks['UU']])
    out['auroc.known_vs_UU'] = auc(known, unseen, weights_known, ws['UU'])

    mix = np.c_[0.25 * ws['KU'], 0.25 * ws['KP'], 0.50 * ws['UU']]
    y = np.concatenate([target[masks[state]] for state in ('KU', 'KP', 'UU')])
    p = np.concatenate([pred[masks[state]] for state in ('KU', 'KP', 'UU')])
    codes = np.arange(6)
    y_hot, p_hot = (y[:, None] == codes).astype(float), (p[:, None] == codes).astype(float)
    numer = 2 * (mix @ (y_hot * p_hot))
    denom = mix @ (y_hot + p_hot)
    out['macro_f1_6'] = np.nan_to_num(ratio(numer, denom)).mean(axis=1)
    out['macro_f1_6'][mix.sum(axis=1) == 0] = np.nan

    out['KP_rejected_to_unknown'] = out['KP.frr']
    out['KP_assigned_to_other_known'] = out['KP.wrong_known_family_rate']
    out['UU_accepted_into_known'] = out['UU.fnr']
    for family in UNSEEN:
        idx = [i for i in np.flatnonzero(masks['UU']) if keys[i][0] == family]
        w = distributed_weights(draws[:, idx], [keys[i] for i in idx])
        out['UU.' + family + '.recall_unknown'] = indicator_mean(w, pred[idx] == 5)

    lookup = {keys[i][1]: i for i in np.flatnonzero(masks['KU'])}
    for packer in {keys[i][3] for i in np.flatnonzero(masks['KP'])}:
        pi = [i for i in np.flatnonzero(masks['KP']) if keys[i][3] == packer and keys[i][1] in lookup]
        ui = [lookup[keys[i][1]] for i in pi]
        weights = distributed_weights(draws[:, pi], [keys[i] for i in pi])
        out['paired.' + packer + '.delta_frr'] = (
            indicator_mean(weights, pred[pi] == 5) - indicator_mean(weights, pred[ui] == 5))
    return out


def intervals(point, values):
    valid = values[np.isfinite(values)]
    return dict(estimate=point, low=float(np.quantile(valid, .025)) if len(valid) else None,
                high=float(np.quantile(valid, .975)) if len(valid) else None,
                valid_replicates=len(valid))


def bootstrap_records(rows, n_boot=2000, seed=42):
    rows = list(rows)
    if n_boot < 1:
        raise ValueError('n_boot must be positive')
    keys = metadata(rows)
    point = _bootstrap_statistics(rows)
    draws = draw_metrics(rows, multiplicities(keys, n_boot, seed))
    return dict(n_boot=n_boot, seed=seed, unit='original_id', stratified_by='family',
                n_originals=len({key[1] for key in keys}),
                intervals={k: intervals(v, draws.get(k, np.full(n_boot, np.nan)))
                           for k, v in point.items()})


def paired_bootstrap_difference(records_a, records_b, statistic, n_boot=2000, seed=42, *, metric=None):
    """Estimate B - A using common original_id draws stratified by family.

    Pass a built-in metric key to vectorize the draws. Arbitrary statistics
    retain the reference implementation.
    """
    if metric is None or n_boot < 1:
        return _paired_bootstrap_reference(records_a, records_b, statistic, n_boot, seed)
    keys = metadata(records_a)
    if keys != metadata(records_b):
        raise ValueError('Paired metadata differ')
    counts = multiplicities(keys, n_boot, seed)
    a = draw_metrics(records_a, counts)[metric]
    b = draw_metrics(records_b, counts)[metric]
    pa, pb = statistic(list(records_a)), statistic(list(records_b))
    estimate = pb - pa if pa is not None and pb is not None else None
    return dict(n_boot=n_boot, **intervals(estimate, b - a))
