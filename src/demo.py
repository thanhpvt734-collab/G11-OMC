"""Du lieu gia lap de kiem tra luong chay; khong phai ket qua nghien cuu.
Moi lenh chay o tien trinh rieng de kiem tra luu/nap model."""

import copy
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from .config import KNOWN, UNSEEN, DEFAULT_CONFIG, FEATURE_GROUP_SLICES
from .utils import fresh_directory, write_manifest, write_json


def generate_demo(output, seed=42):
    """Tao du lieu so gia lap chi de kiem tra luong, khong mo phong packer that."""
    out = fresh_directory(output)
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(7, 32)) * 3
    rows, vectors = [], []
    counts = dict(train=30, dev_selection=8, dev_calibration=8, test=10)
    for ci, family in enumerate(KNOWN + UNSEEN):
        role = 'known' if family in KNOWN else 'unseen'
        partitions = counts.items() if role == 'known' else [('test', 20)]
        for split_name, count in partitions:
            for j in range(count):
                ident = f'SYNTHETIC-{family}-{split_name}-{j}'
                original = centers[ci] + rng.normal(size=32) * 0.5
                variants = ['unpacked'] + (['packed'] if role == 'known' and split_name != 'train' else [])
                for status in variants:
                    sha = hashlib.sha256((ident + '-' + status).encode()).hexdigest()
                    rows.append(dict(sha256=sha, family=family, family_role=role,
                        packing_status=status, packer='SYNTHETIC' if status == 'packed' else '',
                        original_id=ident, group_id=ident, split=split_name, extractor_id='synthetic-v1'))
                    x = original.copy()
                    if status == 'packed':
                        x[16:] += rng.normal(size=16) * 3
                    vectors.append(x)
    write_manifest(out / 'manifest.csv', rows)
    np.savez_compressed(out / 'features.npz', X=np.asarray(vectors, dtype=np.float32),
        sha256=np.array([r['sha256'] for r in rows]), schema_id=np.array('synthetic-v1'))
    write_json(out / 'schema.json', dict(schema_id='synthetic-v1',
        groups=[dict(name=f'synthetic_group_{i}', start=4*i, stop=4*(i+1)) for i in range(8)]))
    config = copy.deepcopy(DEFAULT_CONFIG)
    config['seed'] = seed
    config['mlp']['seed'] = seed
    config['k_candidates'] = [1, 3, 5]
    config['mlp'].update(hidden=[32, 16], d=8, epochs=30, patience=8, lr=0.003)
    write_json(out / 'config.json', config)
    (out / 'CHI_LA_DU_LIEU_GIA_LAP.txt').write_text(
        'Khong dung cac so lieu nay lam ket qua nghien cuu ma doc that.\n', encoding='utf8')
    return out


def demo_command(args):
    """Chay tung buoc o tien trinh rieng de kiem tra ca viec luu/nap mo hinh."""
    out = fresh_directory(args.output)
    data = generate_demo(out / 'data', args.seed)
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'main.py')]
    subprocess.run(command + ['run', '--data', str(data), '--config', str(data / 'config.json'),
        '--output', str(out / 'experiment'), '--bootstrap', '30'], check=True)
    subprocess.run(command + ['predict', '--data', str(data),
        '--model', str(out / 'experiment/model/model.pkl'),
        '--output', str(out / 'demo_predictions.csv')], check=True)
    print('DEMO GIA LAP da chay xong. Khong phai ket qua ma doc that:', out)


def selftest():
    """Kiem tra nhanh cong thuc, schema, tien xu ly va cach ghep cap."""
    from .preprocessor_updated import EmberFeaturePreprocessor
    from .models import KNNDetector
    from .ember_updated import ModernEMBERExtractor
    from .pipeline import threshold
    from .evaluation import evaluate_records
    assert sum(e-s for s, e in FEATURE_GROUP_SLICES.values()) == 2381
    clean = EmberFeaturePreprocessor.clean_features(np.array([[np.nan, np.inf, -np.inf]]))
    np.testing.assert_array_equal(clean, [[0, 1e6, -1e6]])
    # Quan sat dung bang nguong phai duoc chap nhan.
    assert threshold(np.arange(1, 21), 0.05) == 19
    ku, kp = np.zeros(100), np.array([1., 2.])
    w = np.r_[np.full(100, .5/100), np.full(2, .5/2)]
    assert threshold(np.r_[ku, kp], .05, w) == 2
    # Khoang cach PAW phai bang cong thuc trong methodology.
    train = np.array([[0., 0.], [4., 6.]])
    knn = KNNDetector().fit(train, np.array([0, 1]), k=1,
        groups=[dict(name='a', start=0, stop=1), dict(name='b', start=1, stop=2)],
        scales=[2., 3.], weights=[.25, .75])
    score, _ = knn.score_predict(np.array([[2., 3.]]))
    np.testing.assert_allclose(score, [1.])
    ext = ModernEMBERExtractor()
    _, valid = ext.extract_from_bytes(b'khong phai PE')
    assert not valid
    assert ext.extract_strings(b'MZ\x00')[103] == 1
    def sample(original, status, prediction):
        return dict(original_id=original, family='Agensla', packing_status=status,
                    packer='test' if status == 'packed' else '', score=float(prediction), prediction=prediction)
    records = [sample('a', 'unpacked', 5), sample('b', 'unpacked', 0),
               sample('a', 'packed', 5), sample('a', 'packed', 5), sample('b', 'packed', 0)]
    assert evaluate_records(records)['paired_rq1_by_packer']['test']['delta_frr'] == 0
    # [SUA] kiem tra them: cach A/B, bo phieu hoa, AUROC chieu diem
    from .models import vote_labels
    assert threshold(np.arange(1, 101, dtype=float), .05) == 95
    assert vote_labels([[1, 0]], [[1., 2.]], 5)[0] == 1
    print('SELFTEST DAT: schema, lam sach, nguong, PAW, PE loi va ghep cap. Chay them: python -m pytest tests -q')
