"""Chi so RQ1/RQ3 va bootstrap theo original_id.
Tinh diem sau khi mo hinh da khoa; khong thay doi mo hinh hoac nguong."""

from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, classification_report, confusion_matrix
from .config import KNOWN, UNSEEN, LABELS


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


def _subset_metrics(rows, known):
    if not rows:
        return {'n': 0, 'n_originals': 0, 'accuracy': None, 'frr': None,
                'fnr': None, 'recall_unknown': None, 'wrong_known_family_rate': None}
    pred = np.array([int(r['prediction']) for r in rows]); y = np.array([_target(r) for r in rows])
    return {'n': len(rows), 'n_originals': len({r['original_id'] for r in rows}),
            'accuracy': float(np.mean(pred == y)),
            'frr': float(np.mean(pred == 5)) if known else None,
            'fnr': float(np.mean(pred != 5)) if not known else None,
            'recall_unknown': float(np.mean(pred == 5)) if not known else None,
            'wrong_known_family_rate': float(np.mean((pred != y) & (pred != 5))) if known else None}


def _auc(known, unseen):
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


def _core_metrics(rows):
    s = _subsets(rows)
    sm = {name: _subset_metrics(rr, name.startswith('K')) for name, rr in s.items()}
    # Bo danh gia chinh khong tron unseen-packed vao unseen-unpacked.
    main = s['KU'] + s['KP'] + s['UU']
    macro = float(f1_score([_target(r) for r in main], [int(r['prediction']) for r in main],
                          labels=range(6), average='macro', zero_division=0)) if main else None
    return {'subsets': sm, 'macro_f1_6': macro,
            'auroc': {'KU_vs_UU': _auc(s['KU'], s['UU']), 'KP_vs_UU': _auc(s['KP'], s['UU']),
                      'known_vs_UU': _auc(s['KU'] + s['KP'], s['UU'])}}


def evaluate_records(rows):
    """Danh gia mot phuong phap/nguong; bao rieng unseen-packed ngoai tap chinh."""
    rows = list(rows); s = _subsets(rows); result = _core_metrics(rows)
    # Bo danh gia chinh khong tron unseen-packed vao unseen-unpacked.
    main = s['KU'] + s['KP'] + s['UU']
    y, pred = [_target(r) for r in main], [int(r['prediction']) for r in main]
    result['labels'] = LABELS
    result['confusion_matrix_6'] = confusion_matrix(y, pred, labels=range(6)).tolist()
    result['per_label'] = classification_report(y, pred, labels=range(6), target_names=LABELS,
                                                output_dict=True, zero_division=0) if main else {}
    result['unseen_by_family'] = {
        family: {status: _subset_metrics([r for r in s[status] if r['family'] == family], False)
                 for status in ('UU', 'UP')} for family in UNSEEN}
    by_packer = {}
    for packer in sorted({r.get('packer', '') for r in s['KP']}):
        packed = [r for r in s['KP'] if r.get('packer', '') == packer]
        unpacked, paired_packed = _matched_pairs(s['KU'], packed)
        u, p = _subset_metrics(unpacked, True), _subset_metrics(paired_packed, True)
        by_packer[packer] = {'KU': u, 'KP': p, 'UU': _subset_metrics(s['UU'], False),
                            'packed_without_test_original': len(packed) - len(paired_packed),
                            'delta_frr': p['frr'] - u['frr'] if u['n'] and p['n'] else None,
                            'auroc_KU_UU': _auc(unpacked, s['UU']),
                            'auroc_KP_UU': _auc(paired_packed, s['UU'])}
    result['paired_rq1_by_packer'] = by_packer
    result['paired_weighting'] = 'One KU observation per KP variant, matched by original_id within packer'
    result['primary_population'] = 'K-U + K-P + U-U; unseen-packed reported separately'
    return result


def cluster_bootstrap_indices(rows, rng):
    """Lay mau lai theo cum original_id co hoan lai, giu moi phien ban cung cum."""
    clusters = defaultdict(list)
    for i, row in enumerate(rows):
        if not row.get('original_id'):
            raise ValueError('Bootstrap requires original_id on every row')
        clusters[row['original_id']].append(i)
    keys = list(clusters)
    if not keys:
        return np.array([], dtype=int)
    chosen = rng.integers(0, len(keys), size=len(keys))
    return np.array([i for key_index in chosen for i in clusters[keys[key_index]]], dtype=int)


def _flatten_core(metrics):
    out = {'macro_f1_6': metrics['macro_f1_6']}
    for name, subset in metrics['subsets'].items():
        for metric in ('accuracy', 'frr', 'fnr', 'recall_unknown', 'wrong_known_family_rate'):
            out[name + '.' + metric] = subset[metric]
    out.update({'auroc.' + key: value for key, value in metrics['auroc'].items()})
    return out


def _bootstrap_statistics(rows):
    out = _flatten_core(_core_metrics(rows))
    s = _subsets(rows)
    for family in UNSEEN:
        subset = [r for r in s['UU'] if r['family'] == family]
        out['UU.' + family + '.recall_unknown'] = _subset_metrics(subset, False)['recall_unknown']
    for packer in sorted({r.get('packer', '') for r in s['KP']}):
        kp = [r for r in s['KP'] if r.get('packer', '') == packer]
        ku, kp = _matched_pairs(s['KU'], kp)
        u, p = _subset_metrics(ku, True), _subset_metrics(kp, True)
        out['paired.' + packer + '.delta_frr'] = p['frr'] - u['frr'] if ku and kp else None
    return out


def bootstrap_records(rows, n_boot=200, seed=42):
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
        indices = cluster_bootstrap_indices(rows, rng)
        metrics = _bootstrap_statistics([rows[i] for i in indices])
        for key, value in metrics.items():
            if value is not None and np.isfinite(value):
                draws[key].append(value)
    return {'n_boot': int(n_boot), 'seed': int(seed), 'unit': 'original_id',
            'n_originals': len({r['original_id'] for r in rows}),
            'intervals': {key: {'estimate': point[key], 'low': float(np.quantile(values, .025)) if values else None,
                                'high': float(np.quantile(values, .975)) if values else None,
                                'valid_replicates': len(values)} for key, values in draws.items()}}
