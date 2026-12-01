import copy
import json
import pickle
import platform
from collections import defaultdict
from pathlib import Path
import numpy as np
import sklearn
from scipy.special import expit
from sklearn.metrics import f1_score
from .config import KNOWN, DEFAULT_CONFIG
from .data import load_dataset, load_schema
from .features.preprocessor import FeaturePreprocessor
from .models import MahalanobisCosine, MahalanobisNearestFamily, MLPViM, KNNDetector
from .feature_analysis import analyze_groups, hierarchical_weights, DEFAULT_K_CANDIDATES
from .evaluation import evaluate_records, bootstrap_records
from .utils import write_json, write_csv, digest, fresh_directory

RHOS = (0.05, 0.01, 0.10)          # 0,05 la thiet lap chinh; 0,01 va 0,10 chi de do nhay
MODES = ('A', 'B', 'C', 'A_matched')
TOL = 1e-9


def _rho_key(rho):
    return '%.2f' % rho


# --------------------------------------------------------------- nguong -------
def threshold(scores, target_frr=0.05, weights=None):
    """T = inf{t : F_hat(t) >= 1 - rho}, F_hat co trong so; chi tu choi khi score > T.

    Khong noi suy. Trong so None -> deu (j = ceil((1-rho) n)).
    Dung dung sai 1e-9 de sai so dau phay dong khong day phan vi sang vi tri ke tiep.
    """
    s = np.asarray(scores, dtype=float)
    if len(s) == 0 or not np.isfinite(s).all() or (not 0 < target_frr < 1):
        raise ValueError('Invalid calibration scores or target FRR')
    w = np.ones(len(s)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != s.shape or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('Calibration weights must be finite and positive')
    order = np.argsort(s, kind='stable')
    cdf = np.cumsum(w[order]) / w.sum()
    j = int(np.searchsorted(cdf, 1 - target_frr - TOL, side='left'))
    return float(s[order[min(j, len(s) - 1)]])


def mask(rows, split, packing=None):
    """Chon mau known theo phan tap va trang thai packing."""
    return np.array([r['split'] == split and r['family'] in KNOWN and (packing is None or r['packing_status'] == packing) for r in rows])


def calibration_sets(meta_ku, meta_kp):
    """Chuan bi chi so va trong so cho cach A, B, C va A_matched tren Dev-calibration.

    meta_ku/meta_kp: danh sach dict(family, original_id) theo thu tu diem so.
    * A: moi ho tong trong so 1/5 (can bang ho), tat ca K-U hieu chinh.
    * Cap hop le: original_id K-U co it nhat mot ban packed hop le trong Dev-calibration.
      n_f = so original co cap cua ho f; m_i = so ban packed cua original i; F = so ho
      co it nhat mot cap (5 neu du ho). v_U = 1/(2 F n_f); v_P,j = 1/(2 F n_f m_i).
    * A_matched: cach A tren chinh cac original co cap; trong so 1/(F n_f).
    * C: tung trang thai chuan hoa tong 1, cung quy tac ho -> original -> ban.
    Neu F < 5, B/C khong phai hieu chinh can bang du nam ho: ghi vao 'balanced_five_families'.
    """
    ku_fam = [m['family'] for m in meta_ku]
    ku_org = [m['original_id'] for m in meta_ku]
    kp_fam = [m['family'] for m in meta_kp]
    kp_org = [m['original_id'] for m in meta_kp]
    paired = set(kp_org) & set(ku_org)
    kp_idx = [i for i, o in enumerate(kp_org) if o in paired]
    ku_idx = [i for i, o in enumerate(ku_org) if o in paired]
    out = {'A': {'ku_idx': list(range(len(meta_ku))),
                 'ku_w': hierarchical_weights(ku_fam, ku_org)}}
    # A voi trong so ho (ban chuan hoa moi original co 1 ban K-U => hierarchical = 1/(F*n_f)).
    fam_present = sorted(set(kp_fam[i] for i in kp_idx))
    n_fam = len(fam_present)
    out['A_matched'] = {'ku_idx': ku_idx,
                        'ku_w': hierarchical_weights([ku_fam[i] for i in ku_idx], [ku_org[i] for i in ku_idx]) if ku_idx else np.array([])}
    wkp = hierarchical_weights([kp_fam[i] for i in kp_idx], [kp_org[i] for i in kp_idx]) if kp_idx else np.array([])
    out['B'] = {'ku_idx': ku_idx, 'kp_idx': kp_idx,
                'ku_w': 0.5 * out['A_matched']['ku_w'], 'kp_w': 0.5 * wkp}
    out['C'] = {'ku_idx': ku_idx, 'kp_idx': kp_idx,
                'ku_w': out['A_matched']['ku_w'], 'kp_w': wkp}
    out['info'] = {'n_ku': len(meta_ku), 'n_kp': len(meta_kp), 'n_paired_originals': len(paired),
                   'families_with_pairs': fam_present, 'n_families_with_pairs': n_fam,
                   'balanced_five_families': n_fam == len(KNOWN),
                   'kp_per_family': {f: int(sum(1 for i in kp_idx if kp_fam[i] == f)) for f in KNOWN},
                   'paired_originals_per_family': {f: len({kp_org[i] for i in kp_idx if kp_fam[i] == f}) for f in KNOWN}}
    return out


def compute_thresholds(su, sp, sets, rho):
    """Ngưong cua mot phuong phap cho mot muc rho; su/sp la diem K-U/K-P Dev-calibration."""
    su, sp = np.asarray(su, float), np.asarray(sp, float)
    res = {'A': threshold(su, rho, sets['A']['ku_w'])}
    ok_pairs = len(sets['B']['kp_idx']) > 0
    if len(sets['A_matched']['ku_idx']):
        res['A_matched'] = threshold(su[sets['A_matched']['ku_idx']], rho, sets['A_matched']['ku_w'])
    else:
        res['A_matched'] = None
    if ok_pairs:
        bs = np.r_[su[sets['B']['ku_idx']], sp[sets['B']['kp_idx']]]
        bw = np.r_[sets['B']['ku_w'], sets['B']['kp_w']]
        res['B'] = threshold(bs, rho, bw)
        qu = threshold(su[sets['C']['ku_idx']], rho, sets['C']['ku_w'])
        qp = threshold(sp[sets['C']['kp_idx']], rho, sets['C']['kp_w'])
        res['C'] = max(qu, qp)
    else:
        res['B'] = res['C'] = None
    return res


# ----------------------------------------------------------------- fit --------
def _optional_torch(config):
    try:
        import torch
        torch.set_num_threads(int(config.get('threads', 2)))
        return torch
    except ImportError:
        return None


def fit(args):
    """Huan luyen va khoa mo hinh.

    1. Fit scaler chi tren K-U Train.
    2. a_g (k0=5) tu K-U Dev-selection -> K-U Train; chon k bang Group-wise KNN.
    3. RQ2 (S_g, S^E_g, F_g) va trong so chi tren Dev-selection.
    4. Fit Mahalanobis, MLP-ViM va cac KNN bang K-U Train.
    5. Hieu chinh cach A/B/C (+A_matched) o rho 1/5/10% tren Dev-calibration.
    6. Luu moi thanh phan; khong tinh ket qua Test tai day."""
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output must be empty; use a new run directory')
    config = json.loads(Path(args.config).read_text()) if args.config else copy.deepcopy(DEFAULT_CONFIG)
    seed = int(config.get('seed', 42))
    np.random.seed(seed)
    X, rows, groups, schema_id = load_dataset(args.features, args.manifest, args.schema, allow_nonfinite=True)
    tr = mask(rows, 'train', 'unpacked')
    se = mask(rows, 'dev_selection')
    ku = mask(rows, 'dev_selection', 'unpacked')
    ca = mask(rows, 'dev_calibration', 'unpacked')
    cp = mask(rows, 'dev_calibration', 'packed')
    if not any((r['packing_status'] == 'packed' for r, m in zip(rows, se) if m)):
        raise ValueError('PAW-KNN requires verified KU/KP pairs in dev_selection; no packing inference is allowed')
    if not cp.any():
        raise ValueError('Cach B/C requires verified KP in dev_calibration')
    y = np.array([KNOWN.index(r['family']) if r['family'] in KNOWN else 5 for r in rows])
    blockers = []
    torch = _optional_torch(config)
    if torch is None:
        blockers.append('PyTorch khong co trong moi truong: B2_ViM KHONG duoc huan luyen va KHONG co ket qua thay the.')
    scaler = FeaturePreprocessor(groups=groups).fit(X[tr], metadata=[r for r, m in zip(rows, tr) if m])
    Xt, Xs = scaler.transform(X[tr]), scaler.transform(X[se])
    Xku, Xca, Xcp = scaler.transform(X[ku]), scaler.transform(X[ca]), scaler.transform(X[cp])
    sel_rows = [r for r, m in zip(rows, se) if m]
    k0 = int(config.get('k0', 5))
    rq2 = analyze_groups(Xt, y[tr], Xs, sel_rows, groups, k=None, k0=k0,
                         k_candidates=config.get('k_candidates', list(DEFAULT_K_CANDIDATES)))
    k = rq2['k']
    print('a_g tinh voi k0 =', k0, '; k du doan da chon =', k, flush=True)
    global_model = MahalanobisCosine().fit(Xt, y[tr])
    models = {'B1_Mahalanobis': global_model, 'B3_MahalanobisMin': MahalanobisNearestFamily(global_model)}
    if torch is not None:
        print('Dang huan luyen MLP va fit ViM', flush=True)
        models['B2_ViM'] = MLPViM().fit(Xt, y[tr], Xku, y[ku], config['mlp'])
    active_columns = np.zeros(Xt.shape[1], dtype=bool)
    for group, active in zip(groups, rq2['active_groups']):
        active_columns[group['start']:group['stop']] = active
    models['A0_StandardKNN'] = KNNDetector().fit(Xt, y[tr], k=k, active_columns=active_columns)
    variants = [('A1_GroupKNN', 'equal'), ('A2_Stability', 'stability'), ('A3_Discrimination', 'discrimination'),
                ('A4_PAW_KNN', 'full'), ('A5_PAW_KNN_Euclid', 'euclid')]
    unbuilt = {}
    for name, weight in variants:
        w = rq2['weights'][weight]
        if w is None:
            unbuilt[name] = rq2['unbuildable_variants'][weight]
            continue
        models[name] = KNNDetector().fit(Xt, y[tr], k=k, groups=groups, scales=rq2['scales'], weights=w)
    if unbuilt:
        blockers.append('Bien the khong xay dung duoc (khong thay bang trong so deu): ' + json.dumps(unbuilt, ensure_ascii=False))
    # ---- hieu chinh nguong tren Dev-calibration (K-U va K-P known) ----
    meta_ku = [dict(family=r['family'], original_id=r['original_id']) for r, m in zip(rows, ca) if m]
    meta_kp = [dict(family=r['family'], original_id=r['original_id']) for r, m in zip(rows, cp) if m]
    sets = calibration_sets(meta_ku, meta_kp)
    if not sets['info']['balanced_five_families']:
        blockers.append('Cach B/C: ho khong co cap K-U/K-P hop le trong Dev-calibration = %s; ket qua B/C KHONG phai '
                        'hieu chinh can bang du nam ho.' % sorted(set(KNOWN) - set(sets['info']['families_with_pairs'])))
    thresholds, calibration, cal_scores = {}, [], []
    for name, model in models.items():
        su, _ = model.score_predict(Xca)
        sp, _ = model.score_predict(Xcp)
        thresholds[name] = {}
        for rho in RHOS:
            res = compute_thresholds(su, sp, sets, rho)
            thresholds[name][_rho_key(rho)] = res
            for mode, t in res.items():
                if t is None:
                    continue
                calibration.append(dict(method=name, mode=mode, rho=rho, threshold=t,
                                        n_KU=len(su), n_KP=len(sp),
                                        frr_KU_unweighted=float(np.mean(su > t)),
                                        frr_KP_unweighted=float(np.mean(sp > t))))
        cal_scores += [dict(method=name, state='KU', family=m['family'], original_id=m['original_id'], score=float(v))
                       for m, v in zip(meta_ku, su)]
        cal_scores += [dict(method=name, state='KP', family=m['family'], original_id=m['original_id'], score=float(v))
                       for m, v in zip(meta_kp, sp)]
    out.mkdir(parents=True, exist_ok=True)
    inputs = {name: digest(getattr(args, name)) for name in ('features', 'manifest', 'schema')}
    bundle = dict(models=models, scaler=scaler, thresholds=thresholds, schema_id=schema_id, groups=groups,
                  dimensions=X.shape[1], known=list(KNOWN), config=config, k=k, k0=k0, input_sha256=inputs,
                  rq2_summary={key: rq2[key] for key in ('scales', 'weights', 'active_groups', 'stability',
                                                         'stability_euclid', 'discrimination', 'k', 'k0')},
                  blockers=blockers)
    with (out / 'model.pkl').open('wb') as f:
        pickle.dump(bundle, f, pickle.HIGHEST_PROTOCOL)
    write_json(out / 'config_frozen.json', config)
    write_json(out / 'rq2.json', rq2)
    write_json(out / 'scales.json', {'k0': k0, 'k_prediction': k, 'groups': rq2['scale_info'],
                                     'scales_used': rq2['scales'], 'active_groups': rq2['active_groups']})
    write_json(out / 'weights.json', {'groups': [g['name'] for g in groups], 'weights': rq2['weights'],
                                      'stability_cosine': rq2['stability'], 'stability_euclid': rq2['stability_euclid'],
                                      'discrimination': rq2['discrimination'], 'unbuildable': rq2['unbuildable_variants']})
    write_json(out / 'thresholds.json', thresholds)
    write_json(out / 'calibration_sets.json', sets['info'])
    write_csv(out / 'calibration.csv', calibration)
    write_csv(out / 'calibration_scores.csv', cal_scores)
    if 'B2_ViM' in models:
        write_csv(out / 'mlp_training.csv', models['B2_ViM'].history_)
    write_csv(out / 'k_selection.csv', rq2['k_search'] or [])
    scaler.save(out / 'preprocessor.joblib')
    write_json(out / 'preprocessing.json', dict(policy='NaN=0, +Inf=1e6, -Inf=-1e6; StandardScaler fit only K-U Train', train=scaler.cleaning_counts(X[tr]), selection=scaler.cleaning_counts(X[se]), calibration=scaler.cleaning_counts(X[ca | cp])))
    write_json(out / 'run_info.json', dict(input_sha256=inputs, schema_id=schema_id, k=k, k0=k0, seed=seed,
        counts={'KU_train': int(tr.sum()), 'selection': int(se.sum()), 'KU_calibration': int(ca.sum()), 'KP_calibration': int(cp.sum())},
        kp_by_family_selection={f: int(sum(1 for r, m in zip(rows, se) if m and r['packing_status'] == 'packed' and r['family'] == f)) for f in KNOWN},
        kp_by_family_calibration=sets['info']['kp_per_family'],
        versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                      torch=(torch.__version__ if torch is not None else None)),
        blockers=blockers, test_used_for_selection=False))
    print('Da luu mo hinh va nguong:', out, flush=True)
    for b in blockers:
        print('BLOCKER:', b, flush=True)


def load_bundle(path):
    """Nap model do chinh file nay tao; khong nap pickle tu nguon khong tin cay."""
    with open(path, 'rb') as f:
        return pickle.load(f)


# ------------------------------------------------------------- evaluate -------
def score_test(bundle, X, rows):
    """Diem OOD va nhan known truoc tu choi cua moi phuong phap tren Test (mot lan)."""
    idx = [i for i, r in enumerate(rows) if r['split'] == 'test']
    if not idx:
        raise ValueError('No Test rows')
    Xt = bundle['scaler'].transform(X[idx])
    metadata = [rows[i] for i in idx]
    scored = {}
    for name, model in bundle['models'].items():
        score, candidate = model.score_predict(Xt)
        scored[name] = (np.asarray(score, float), np.asarray(candidate, int))
    return idx, metadata, scored


def records_for(metadata, score, candidate, t, name, mode, rho):
    rec = []
    for r, s, c in zip(metadata, score, candidate):
        rec.append(dict(sha256=r['sha256'], family=r['family'], packing_status=r['packing_status'],
                        original_id=r['original_id'], packer=r['packer'], method=name, mode=mode, rho=rho,
                        score=float(s), threshold=t, candidate=int(c), prediction=5 if s > t else int(c),
                        target=KNOWN.index(r['family']) if r['family'] in KNOWN else 5))
    return rec


def evaluate(args):
    """Danh gia Test sau khi da khoa mo hinh/nguong. Moi cach nguong dung CUNG diem Test."""
    bundle = load_bundle(args.model)
    for name, expected in bundle['input_sha256'].items():
        if digest(getattr(args, name)) != expected:
            raise ValueError('Dataset changed since fit: ' + name)
    X, rows, groups, schema_id = load_dataset(args.features, args.manifest, args.schema, allow_nonfinite=isinstance(bundle['scaler'], FeaturePreprocessor))
    idx, metadata, scored = score_test(bundle, X, rows)
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Evaluation directory must be empty')
    out.mkdir(parents=True, exist_ok=True)
    n_boot = int(args.bootstrap)
    summary, predictions, comparison, score_rows = {}, [], [], []
    for name, (score, candidate) in scored.items():
        score_rows += [dict(sha256=r['sha256'], family=r['family'], packing_status=r['packing_status'],
                            original_id=r['original_id'], packer=r['packer'], method=name,
                            score=float(s), candidate=int(c)) for r, s, c in zip(metadata, score, candidate)]
        aurocs = set()
        for rho_key, per_mode in bundle['thresholds'][name].items():
            rho = float(rho_key)
            for mode, t in per_mode.items():
                if t is None:
                    continue
                records = records_for(metadata, score, candidate, t, name, mode, rho)
                metrics = evaluate_records(records)
                main = abs(rho - 0.05) < 1e-12 and mode in ('A', 'B')
                if main and n_boot > 0:
                    metrics['bootstrap'] = bootstrap_records(records, n_boot, bundle['config'].get('seed', 42))
                summary['%s_%s_rho%s' % (name, mode, rho_key)] = metrics
                if abs(rho - 0.05) < 1e-12:
                    predictions.extend(records)
                aurocs.add((metrics['auroc']['KU_vs_UU'], metrics['auroc']['KP_vs_UU']))
                sm = metrics['subsets']
                eb = metrics['error_breakdown']
                comparison.append(dict(method=name, mode=mode, rho=rho, threshold=t,
                    macro_f1_6=metrics['macro_f1_6'], accuracy_KU=sm['KU']['accuracy'], accuracy_KP=sm['KP']['accuracy'],
                    frr_KU=sm['KU']['frr'], frr_KP=sm['KP']['frr'],
                    recall_UU=sm['UU']['recall_unknown'], recall_UP=sm['UP']['recall_unknown'],
                    recall_unseen_total=_unseen_total(metadata, score, candidate, t),
                    unseen_accepted_into_known=eb.get('UU_accepted_into_known'),
                    KP_rejected_to_unknown=eb.get('KP_rejected_to_unknown'),
                    KP_assigned_to_other_known=eb.get('KP_assigned_to_other_known'),
                    auroc_KU_UU=metrics['auroc']['KU_vs_UU'], auroc_KP_UU=metrics['auroc']['KP_vs_UU'],
                    auroc_known_UU=metrics['auroc']['known_vs_UU']))
        if len(aurocs) > 1:
            raise AssertionError('AUROC thay doi khi chi doi nguong cho ' + name + ': ' + str(aurocs))
        print('Da danh gia', name, flush=True)
    write_csv(out / 'scores_test.csv', score_rows)
    write_csv(out / 'predictions.csv', predictions)
    write_json(out / 'metrics.json', summary)
    write_csv(out / 'comparison.csv', comparison)
    if isinstance(bundle['scaler'], FeaturePreprocessor):
        write_json(out / 'preprocessing_test.json', bundle['scaler'].cleaning_counts(X[idx]))
    return summary


def _unseen_total(metadata, score, candidate, t):
    """Recall unseen tong (U-U va U-P) voi trong so phan cap trong moi nhom."""
    pick = [i for i, r in enumerate(metadata) if r['family'] not in KNOWN]
    if not pick:
        return None
    w = hierarchical_weights([metadata[i]['family'] for i in pick], [metadata[i]['original_id'] for i in pick])
    return float(np.sum(w * (np.asarray(score)[pick] > t)))


def predict(args):
    """Du doan vector moi, ap dung dung preprocessor va nguong da luu."""
    b = load_bundle(args.model)
    groups, sid = load_schema(args.schema)
    if sid != b['schema_id'] or groups != b['groups']:
        raise ValueError('Extractor/schema mismatch')
    with np.load(args.features, allow_pickle=False) as a:
        X = a['X']
        sha = a['sha256'].astype(str)
        if 'schema_id' in a.files and str(a['schema_id'].item()) != sid:
            raise ValueError('NPZ extractor/schema mismatch')
    if X.ndim != 2 or X.shape[1] != b['dimensions'] or len(sha) != len(X):
        raise ValueError('Wrong input shape')
    model = b['models'][args.method]
    rho = getattr(args, 'rho', 0.05)
    t = b['thresholds'][args.method][_rho_key(rho)][args.mode]
    if t is None:
        raise ValueError('Nguong %s khong xac dinh duoc (thieu cap K-U/K-P hieu chinh)' % args.mode)
    records = []
    for row, h in zip(X, sha):
        nonfinite = int(np.sum(~np.isfinite(row)))
        if nonfinite and (not isinstance(b['scaler'], FeaturePreprocessor)):
            records.append(dict(sha256=h, status='error_nonfinite', prediction='', candidate='', score='', threshold=t, vim_virtual_probability='', imputed_values=nonfinite))
            continue
        score, c = model.score_predict(b['scaler'].transform(row[None]))
        s = float(score[0])
        label = 5 if s > t else int(c[0])
        records.append(dict(sha256=h, status='ok_imputed' if nonfinite else 'ok', prediction=(b['known'] + ['Unknown'])[label], candidate=b['known'][int(c[0])], score=s, threshold=t, vim_virtual_probability=float(expit(s)) if args.method == 'B2_ViM' else '', imputed_values=nonfinite))
    write_csv(args.output, records)


def run_complete(args):
    """Chay fit roi evaluate. Test chi duoc danh gia sau khi fit da ket thuc."""
    out = fresh_directory(args.output)
    fit_args = copy.copy(args)
    fit_args.output = out / 'model'
    fit(fit_args)
    test_args = copy.copy(args)
    test_args.model = out / 'model/model.pkl'
    test_args.output = out / 'test'
    evaluate(test_args)
    print('Hoan tat. Xem:', out / 'test/comparison.csv')
