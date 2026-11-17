"""Dieu phoi fit, calibration C0/C1, evaluate va predict.
Doc file nay de hieu trinh tu chay cac phuong phap."""

import copy
import json
import pickle
import platform
from pathlib import Path
import numpy as np
import sklearn
import torch
from scipy.special import expit
from sklearn.metrics import f1_score
from .config import KNOWN, DEFAULT_CONFIG
from .data import load_dataset, load_schema
from .preprocessor_updated import FeaturePreprocessor
from .models import MahalanobisCosine, MLPViM, KNNDetector
from .feature_analysis import analyze_groups
from .evaluation import evaluate_records, bootstrap_records
from .utils import write_json, write_csv, digest, fresh_directory


def threshold(scores, target_frr=0.05, weights=None):
    """Chon phan vi co trong so tren Dev-calibration. Chi tu choi khi score > nguong."""
    s = np.asarray(scores, dtype=float)
    if len(s) == 0 or not np.isfinite(s).all() or (not 0 < target_frr < 1):
        raise ValueError('Invalid calibration scores or target FRR')
    w = np.ones(len(s)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != s.shape or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('Calibration weights must be finite and positive')
    order = np.argsort(s, kind='stable')
    cdf = np.cumsum(w[order]) / w.sum()
    j = min(np.searchsorted(cdf, 1 - target_frr, side='left'), len(s) - 1)
    return float(s[order[j]])


def mask(rows, split, packing=None):
    """Chon mau known theo phan tap va trang thai packing."""
    return np.array([r['split'] == split and r['family'] in KNOWN and (packing is None or r['packing_status'] == packing) for r in rows])


def fit(args):
    """Huan luyen va khoa mo hinh.

    1. Fit scaler chi tren K-U Train.
    2. Chon k va tinh trong so chi tren Dev-selection.
    3. Fit Mahalanobis, MLP-ViM va cac KNN bang K-U Train.
    4. Hieu chinh nguong C0/C1 tren Dev-calibration.
    5. Luu moi thanh phan; khong tinh ket qua Test tai day."""
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output must be empty; use a new run directory')
    config = json.loads(Path(args.config).read_text()) if args.config else copy.deepcopy(DEFAULT_CONFIG)
    X, rows, groups, schema_id = load_dataset(args.features, args.manifest, args.schema, allow_nonfinite=True)
    tr = mask(rows, 'train', 'unpacked')
    se = mask(rows, 'dev_selection')
    ku = mask(rows, 'dev_selection', 'unpacked')
    ca = mask(rows, 'dev_calibration', 'unpacked')
    cp = mask(rows, 'dev_calibration', 'packed')
    if not any((r['packing_status'] == 'packed' for r, m in zip(rows, se) if m)):
        raise ValueError('PAW-KNN requires verified KU/KP pairs in dev_selection; no packing inference is allowed')
    if not cp.any():
        raise ValueError('C1 requires verified KP in dev_calibration')
    y = np.array([KNOWN.index(r['family']) if r['family'] in KNOWN else 5 for r in rows])
    torch.set_num_threads(int(config.get('threads', 2)))
    scaler = FeaturePreprocessor(groups=groups).fit(X[tr], metadata=[r for r, m in zip(rows, tr) if m])
    Xt = scaler.transform(X[tr])
    Xs = scaler.transform(X[se])
    Xku = scaler.transform(X[ku])
    Xca = scaler.transform(X[ca])
    Xcp = scaler.transform(X[cp])
    search = []
    for k in config['k_candidates']:
        if not isinstance(k, int) or not 1 <= k <= len(Xt):
            raise ValueError('Invalid candidate k')
        model = KNNDetector().fit(Xt, y[tr], k=k, groups=None, scales=None, weights=None)
        _, pred = model.score_predict(Xku)
        search.append({'k': k, 'macro_f1': float(f1_score(y[ku], pred, labels=list(range(5)), average='macro', zero_division=0))})
    k = sorted(search, key=lambda r: (-r['macro_f1'], r['k']))[0]['k']
    print('Da chon k chung:', k, flush=True)
    rq2 = analyze_groups(Xt, y[tr], Xs, [r for r, m in zip(rows, se) if m], groups, k)
    models = {'B1_Mahalanobis': MahalanobisCosine().fit(Xt, y[tr])}
    print('Dang huan luyen MLP va fit ViM', flush=True)
    models['B2_ViM'] = MLPViM().fit(Xt, y[tr], Xku, y[ku], config['mlp'])
    models['A0_StandardKNN'] = KNNDetector().fit(Xt, y[tr], k=k, groups=None, scales=None, weights=None)
    for name, weight in [('A1_GroupKNN', 'equal'), ('A2_Stability', 'stability'), ('A3_Discrimination', 'discrimination'), ('A4_PAW_KNN', 'full')]:
        models[name] = KNNDetector().fit(Xt, y[tr], k=k, groups=groups, scales=rq2['scales'], weights=rq2['weights'][weight])
    thresholds = {}
    calibration = []
    frr = config['target_frr']
    for name, model in models.items():
        su, _ = model.score_predict(Xca)
        sp, _ = model.score_predict(Xcp)
        combined = np.r_[su, sp]
        w = np.r_[np.full(len(su), 0.5 / len(su)), np.full(len(sp), 0.5 / len(sp))]
        thresholds[name] = {'C0': threshold(su, frr), 'C1': threshold(combined, frr, w)}
        for mode, t in thresholds[name].items():
            calibration.append(dict(method=name, mode=mode, threshold=t, target_frr=frr, n_KU=len(su), n_KP=len(sp), frr_KU=float(np.mean(su > t)), frr_KP=float(np.mean(sp > t)), balanced_frr=float(0.5 * np.mean(su > t) + 0.5 * np.mean(sp > t))))
    out.mkdir(parents=True, exist_ok=True)
    inputs = {name: digest(getattr(args, name)) for name in ('features', 'manifest', 'schema')}
    bundle = dict(models=models, scaler=scaler, thresholds=thresholds, schema_id=schema_id, groups=groups, dimensions=X.shape[1], known=list(KNOWN), config=config, k=k, input_sha256=inputs)
    with (out / 'model.pkl').open('wb') as f:
        pickle.dump(bundle, f, pickle.HIGHEST_PROTOCOL)
    write_json(out / 'config_frozen.json', config)
    write_json(out / 'rq2.json', rq2)
    write_json(out / 'thresholds.json', thresholds)
    write_csv(out / 'calibration.csv', calibration)
    write_csv(out / 'mlp_training.csv', models['B2_ViM'].history_)
    write_csv(out / 'k_selection.csv', search)
    scaler.save(out / 'preprocessor.joblib')
    write_json(out / 'preprocessing.json', dict(policy='NaN=0, +Inf=1e6, -Inf=-1e6; StandardScaler fit only K-U Train', train=scaler.cleaning_counts(X[tr]), selection=scaler.cleaning_counts(X[se]), calibration=scaler.cleaning_counts(X[ca | cp])))
    write_json(out / 'run_info.json', dict(input_sha256=inputs, schema_id=schema_id, k=k, counts={'KU_train': int(tr.sum()), 'selection': int(se.sum()), 'KU_calibration': int(ca.sum()), 'KP_calibration': int(cp.sum())}, versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__), test_used_for_selection=False))
    print('Da luu mo hinh va nguong:', out, flush=True)


def load_bundle(path):
    """Nap model do chinh file nay tao; khong nap pickle tu nguon khong tin cay."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def evaluate(args):
    """Danh gia Test sau khi da khoa mo hinh/nguong; C0 va C1 dung cung score."""
    bundle = load_bundle(args.model)
    for name, expected in bundle['input_sha256'].items():
        if digest(getattr(args, name)) != expected:
            raise ValueError('Dataset changed since fit: ' + name)
    X, rows, groups, schema_id = load_dataset(args.features, args.manifest, args.schema, allow_nonfinite=isinstance(bundle['scaler'], FeaturePreprocessor))
    idx = [i for i, r in enumerate(rows) if r['split'] == 'test']
    if not idx:
        raise ValueError('No Test rows')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Evaluation directory must be empty')
    out.mkdir(parents=True, exist_ok=True)
    Xt = bundle['scaler'].transform(X[idx])
    metadata = [rows[i] for i in idx]
    summary = {}
    predictions = []
    comparison = []
    for name, model in bundle['models'].items():
        score, candidate = model.score_predict(Xt)
        for mode, t in bundle['thresholds'][name].items():
            records = []
            for r, s, c in zip(metadata, score, candidate):
                records.append(dict(sha256=r['sha256'], family=r['family'], packing_status=r['packing_status'], original_id=r['original_id'], packer=r['packer'], method=name, mode=mode, score=float(s), threshold=t, candidate=int(c), prediction=5 if s > t else int(c), target=KNOWN.index(r['family']) if r['family'] in KNOWN else 5))
            metrics = evaluate_records(records)
            metrics['bootstrap'] = bootstrap_records(records, args.bootstrap, bundle['config']['seed'])
            summary[name + '_' + mode] = metrics
            predictions.extend(records)
            comparison.append(dict(method=name, mode=mode, threshold=t, macro_f1_6=metrics['macro_f1_6'], accuracy_KU=metrics['subsets']['KU']['accuracy'], accuracy_KP=metrics['subsets']['KP']['accuracy'], frr_KU=metrics['subsets']['KU']['frr'], frr_KP=metrics['subsets']['KP']['frr'], recall_unseen=metrics['subsets']['UU']['recall_unknown'], fnr_unseen=metrics['subsets']['UU']['fnr'], auroc_KU_UU=metrics['auroc']['KU_vs_UU'], auroc_KP_UU=metrics['auroc']['KP_vs_UU']))
        print('Da danh gia', name, flush=True)
    write_csv(out / 'predictions.csv', predictions)
    write_json(out / 'metrics.json', summary)
    write_csv(out / 'comparison.csv', comparison)
    if isinstance(bundle['scaler'], FeaturePreprocessor):
        write_json(out / 'preprocessing_test.json', bundle['scaler'].cleaning_counts(X[idx]))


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
    t = b['thresholds'][args.method][args.mode]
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
