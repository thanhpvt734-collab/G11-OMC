"""Cac thao tac doc/ghi va tao thu muc dung chung. Khong huan luyen mo hinh."""

import csv
import json
import hashlib
from pathlib import Path
from .config import FIELDS


def write_json(path, obj):
    """Luu ket qua thanh JSON; khong cho phep NaN/Inf trong bao cao."""
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def write_csv(path, rows):
    """Luu bang ket qua; moi dong la mot ban ghi duoc giai thich o ten cot."""
    with Path(path).open('w', newline='', encoding='utf8') as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def digest(path):
    """Tinh SHA-256 cua tep de phat hien du lieu bi doi sau khi fit."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def fresh_directory(path):
    """Chi ghi vao thu muc moi/rong de tranh ghi de ket qua cu."""
    out = Path(path)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Thu muc output phai moi hoac rong: ' + str(out))
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_manifest(path, rows):
    """Luu metadata voi du cot, ke ca khi khong co mau hop le."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = sorted(set().union(*(set(r) for r in rows)) - set(FIELDS)) if rows else []
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS + extra)
        writer.writeheader()
        writer.writerows(rows)
