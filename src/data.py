"""Kiem ke, chia tap, nap vector va kiem tra metadata.
Khong tu nhan unpacked. Unseen chi o Test; mau goc va packed cung split."""

import csv
import json
import re
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .config import KNOWN, UNSEEN, UNKNOWN, FIELDS, SPLITS, MAX_FILE_BYTES
from .utils import fresh_directory, write_manifest, write_csv, write_json


def read_manifest(path):
    """Doc bang metadata; manifest chi dan duong, khong phai vector dau vao mo hinh."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Manifest missing columns: {sorted(missing)}')
        return [{k: (v or '').strip() for k, v in r.items()} for r in reader]


def validate_metadata(rows, schema_id, require_development=True):
    """Chan nhan sai, packing chua xac minh va ro ri mau goc giua cac tap.

    Mau packed phai lien ket dung mot ban unpacked va cung nhan, group, split.
    Unseen chi nam o Test; Train chi duoc chua known da xac minh unpacked.
    """
    if not rows:
        raise ValueError('Manifest is empty')
    hashes = set()
    originals, groups = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        where = f'Manifest row {i + 2}'
        missing = set(FIELDS) - set(r)
        if missing:
            raise ValueError(f'{where}: missing {sorted(missing)}')
        if not re.fullmatch('[0-9a-f]{64}', r['sha256']):
            raise ValueError(f'{where}: SHA-256 must be 64 lowercase hex characters')
        if r['sha256'] in hashes:
            raise ValueError(f'{where}: duplicate SHA-256 {r["sha256"]}; remove duplicates/conflicts first')
        hashes.add(r['sha256'])
        if r['family'] not in KNOWN + UNSEEN:
            raise ValueError(f'{where}: family is outside the fixed seven-family experiment')
        role = 'known' if r['family'] in KNOWN else 'unseen'
        if r['family_role'] != role:
            raise ValueError(f'{where}: incorrect family_role for {r["family"]}')
        if r['packing_status'] not in ('unpacked', 'packed'):
            raise ValueError(f'{where}: packing_status must be verified unpacked/packed; unknown is ineligible')
        if r['split'] not in SPLITS:
            raise ValueError(f'{where}: split must be one of {SPLITS}')
        if role == 'unseen' and r['split'] != 'test':
            raise ValueError(f'{where}: unseen is test-only')
        if r['split'] == 'train' and (role != 'known' or r['packing_status'] != 'unpacked'):
            raise ValueError(f'{where}: training/reference data must contain K-U only')
        if not r['original_id'] or not r['group_id']:
            raise ValueError(f'{where}: original_id and group_id are required')
        if r['packing_status'] == 'packed' and not r['packer']:
            raise ValueError(f'{where}: packed sample requires a packer')
        if not schema_id or r['extractor_id'] != schema_id:
            raise ValueError(f'{where}: extractor_id does not match schema_id; re-extract incompatible pairs')
        originals[r['original_id']].append(r)
        groups[r['group_id']].append(r)
    for label, buckets in [('original_id', originals), ('group_id', groups)]:
        for key, rs in buckets.items():
            if len({r['split'] for r in rs}) != 1:
                raise ValueError(f'{label} {key}: cross-split leakage')
            if len({r['family'] for r in rs}) != 1:
                raise ValueError(f'{label} {key}: conflicting family labels')
    for key, rs in originals.items():
        if rs[0]['family_role'] == 'known':
            if sum(r['packing_status'] == 'unpacked' for r in rs) != 1:
                raise ValueError(f'original_id {key}: exactly one unpacked original is required for known family')
        else:
            if sum(r['packing_status'] == 'unpacked' for r in rs) > 1:
                raise ValueError(f'original_id {key}: multiple unpacked originals in unseen family')
        if len({r['group_id'] for r in rs}) != 1:
            raise ValueError(f'original_id {key}: original and packed variants must share group_id')
    if require_development:
        for split in SPLITS[:3]:
            present = {r['family'] for r in rows if r['split'] == split and r['packing_status'] == 'unpacked'}
            if not set(KNOWN).issubset(present):
                raise ValueError(f'{split}: missing K-U families {sorted(set(KNOWN) - present)}')


def load_schema(path, dimension=None):
    """Kiem tra tam nhom phu kin vector, khong chong lan va dung thu tu."""
    with open(path, encoding='utf-8') as f:
        schema = json.load(f)
    if not isinstance(schema, dict) or not schema.get('schema_id'):
        raise ValueError('Schema must be an object with schema_id and groups')
    groups = schema.get('groups', [])
    if len(groups) != 8:
        raise ValueError('Updated protocol requires eight feature groups (imports and exports combined)')
    offset, names = 0, set()
    for g in groups:
        if not isinstance(g.get('start'), int) or not isinstance(g.get('stop'), int):
            raise ValueError('Group boundaries must be integer column offsets')
        if g['start'] != offset or g['stop'] <= g['start'] or not g.get('name') or g['name'] in names:
            raise ValueError('Feature groups must be unique, ordered, contiguous, nonempty and nonoverlapping')
        names.add(g['name']); offset = g['stop']
    if dimension is not None and offset != dimension:
        raise ValueError(f'Schema has {offset} columns but X has {dimension}')
    return groups, schema['schema_id']


def load_dataset(npz, manifest, schema, require_development=True, allow_nonfinite=False):
    """Ghep vector voi metadata bang SHA-256, khong dua vao thu tu hang.

    allow_nonfinite chi bat khi buoc tien xu ly co quy tac thay NaN/Inf ro rang.
    Khong tao vector 0 de bu cho mau bi loi trich xuat.
    """
    rows = read_manifest(manifest)
    with np.load(npz, allow_pickle=False) as d:
        if not {'X', 'sha256'}.issubset(d.files):
            raise ValueError('NPZ must contain X and sha256')
        X = d['X']; hashes = d['sha256']
        if X.ndim != 2 or X.dtype.kind not in 'fiu' or (not allow_nonfinite and not np.isfinite(X).all()):
            raise ValueError('X must be a finite numeric matrix; do not zero-fill extraction failures')
        if hashes.ndim != 1 or len(hashes) != len(X) or hashes.dtype.kind not in 'US':
            raise ValueError('sha256 must be a string array aligned to X')
        hashes = hashes.astype(str)
        if len(set(hashes)) != len(hashes):
            raise ValueError('NPZ contains duplicate hashes')
        groups, schema_id = load_schema(schema, X.shape[1])
        if 'schema_id' in d.files and str(d['schema_id'].item()) != schema_id:
            raise ValueError('NPZ schema_id differs from supplied schema')
        validate_metadata(rows, schema_id, require_development)
        index = {s: i for i, s in enumerate(hashes)}
        missing = [r['sha256'] for r in rows if r['sha256'] not in index]
        if missing:
            raise ValueError(f'{len(missing)} manifest hashes absent from features: {missing[:3]}')
        # Chi lay cac mau trong manifest; khong dua cac hang NPZ ngoai thiet ke vao bai.
        X = X[[index[r['sha256']] for r in rows]].astype(np.float64)
    return X, rows, groups, schema_id


def split_manifest(source, output, seed=42, quotas=(120, 20, 20, 40), unseen=200, allow_smaller=False):
    """Chia mau goc unpacked truoc khi tao packed. Moi group chi lay mot mau dai dien.
Khong nhan ban mau de bu thieu; chi giam quy mo khi nguoi dung yeu cau."""
    rows = read_manifest(source)
    if any((r['split'] for r in rows)):
        raise ValueError('Split only a new unassigned manifest; existing splits must not be silently replaced')
    if any((r['packing_status'] != 'unpacked' for r in rows)):
        raise ValueError('Split verified unpacked originals only, before creating packed variants; exclude unknown records')
    ids = {r['extractor_id'] for r in rows}
    if len(ids) != 1 or not next(iter(ids)):
        raise ValueError('A single verified extractor_id is required')
    for r in rows:
        r['split'] = 'test'
    validate_metadata(rows, next(iter(ids)), require_development=False)
    if len(quotas) != 4 or min(quotas) < 1 or unseen < 1:
        raise ValueError('Four positive known quotas and a positive unseen quota are required')
    rng = np.random.default_rng(seed)
    result = []
    report = {}
    for family in KNOWN + UNSEEN:
        buckets = defaultdict(list)
        for r in rows:
            if r['family'] == family:
                buckets[r['group_id']].append(r)
        keys = sorted(buckets)
        rng.shuffle(keys)
        candidates = [sorted(buckets[k], key=lambda r: r['sha256'])[0] for k in keys]
        need = sum(quotas) if family in KNOWN else unseen
        if len(candidates) < need and (not allow_smaller):
            raise ValueError(f'{family}: only {len(candidates)} eligible groups; need {need}. Use explicit reduced --quotas and --unseen, or --allow-smaller.')
        if family in KNOWN:
            q = np.array(quotas, dtype=int)
            if len(candidates) < need:
                if len(candidates) < 4:
                    raise ValueError(f'{family}: fewer than four eligible groups')
                q = np.ones(4, dtype=int)
                rest = len(candidates) - 4
                raw = rest * np.asarray(quotas) / sum(quotas)
                q += np.floor(raw).astype(int)
                for j in np.argsort(-(raw - np.floor(raw)), kind='stable')[:len(candidates) - q.sum()]:
                    q[j] += 1
            pos = 0
            for split, n in zip(SPLITS, q):
                for r in candidates[pos:pos + n]:
                    r['split'] = split
                    result.append(r)
                pos += n
            report[family] = dict(zip(SPLITS, map(int, q)))
        else:
            chosen = candidates[:unseen]
            result.extend(chosen)
            report[family] = {'test': len(chosen)}
    validate_metadata(result, next(iter(ids)))
    write_manifest(output, result)
    report = dict(seed=seed, counts=report, selected_originals=len(result), note='One original per near-duplicate group; add packed variants with the same split/original_id/group_id afterwards.')
    Path(str(output) + '.report.json').write_text(json.dumps(report, indent=2))
    return report


def scan_dataset(args):
    """Kiem ke PE va tao manifest NHAP; khong tu nhan unpacked.

    group_id o buoc nay chi bang SHA256. Neu biet nhom gan trung thi nguoi
    nghien cuu can bo sung group_id truoc split. Hash trung nhan bi cach ly.
    """
    from .features.ember import _precheck, schema_id
    out = fresh_directory(args.output)
    rows, errors, seen, conflicts = [], [], {}, set()
    for family in KNOWN + UNSEEN:
        folder = Path(args.root) / family
        if not folder.is_dir():
            errors.append(dict(path=str(folder), error='Khong co thu muc ho'))
            continue
        for path in sorted(folder.rglob('*')):
            if not path.is_file():
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    raise ValueError('Tep vuot gioi han 128 MiB')
                raw = path.read_bytes()
                _precheck(raw)
                sha = hashlib.sha256(raw).hexdigest()
                if sha in seen:
                    if seen[sha] != family:
                        conflicts.add(sha)
                    raise ValueError('Hash trung, ho truoc: ' + seen[sha])
                seen[sha] = family
                rows.append(dict(path=str(path.resolve()), sha256=sha, family=family,
                    family_role='known' if family in KNOWN else 'unseen',
                    packing_status='unknown', packer='', original_id=sha,
                    group_id=sha, split='', extractor_id=schema_id()))
            except Exception as exc:
                errors.append(dict(path=str(path), error=str(exc)))
        print('Da kiem ke ho:', family, flush=True)
    rows = [r for r in rows if r['sha256'] not in conflicts]
    write_manifest(out / 'manifest_to_verify.csv', rows)
    write_csv(out / 'scan_errors.csv', errors)
    write_json(out / 'scan_summary.json', dict(counts=dict(Counter(r['family'] for r in rows)),
        conflicting_hashes=sorted(conflicts), errors=len(errors),
        note='Packing chua xac minh; group gan trung chua duoc tu dong phat hien.'))
