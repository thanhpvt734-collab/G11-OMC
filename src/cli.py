"""Giao dien lenh. Chi nap module can thiet cho lenh duoc chon.
Vi du extract va --help khong can nap PyTorch."""

import argparse
import json
import sys
from pathlib import Path


def resolve_data_args(args):
    """--data la cach viet gon cho ba duong dan features, manifest, schema."""
    if getattr(args, 'data', None):
        for name, filename in [('features', 'features.npz'), ('manifest', 'manifest.csv'), ('schema', 'schema.json')]:
            if hasattr(args, name) and getattr(args, name) is None:
                setattr(args, name, str(Path(args.data) / filename))
    for name in ('features', 'schema', 'manifest'):
        if hasattr(args, name) and getattr(args, name) is None:
            raise ValueError('Can --data hoac cung cap duong dan --' + name)


def main():
    """Doc lenh cua nguoi dung va goi dung phan xu ly."""
    # Che do noi bo cho tien trinh trich xuat; khong hien trong menu nguoi dung.
    if len(sys.argv) == 3 and sys.argv[1] == '_extract_worker':
        from .features.ember import extract_path
        vector, metadata = extract_path(sys.argv[2])
        print(json.dumps(dict(X=vector.tolist(), metadata=metadata)))
        return
    parser = argparse.ArgumentParser(
        description='Do an G11: trich xuat, baseline, ViM, PAW-KNN theo module.',
        epilog='Bat dau bang: python main.py demo --output demo_g11')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('fit', 'evaluate', 'predict', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--data', help='Thu muc chua features.npz, manifest.csv, schema.json')
        p.add_argument('--features')
        p.add_argument('--schema')
        p.add_argument('--output', required=True)
        if name != 'predict':
            p.add_argument('--manifest')
        if name in ('fit', 'run'):
            p.add_argument('--config', help='JSON tuy chon; bo qua de dung DEFAULT_CONFIG trong file')
        if name in ('evaluate', 'predict'):
            p.add_argument('--model', required=True)
        if name in ('evaluate', 'run'):
            p.add_argument('--bootstrap', type=int, default=2000)
        if name == 'predict':
            p.add_argument('--method', default='A4_PAW_KNN', choices=[
                'B1_Mahalanobis', 'B3_MahalanobisMin', 'B2_ViM', 'A0_StandardKNN', 'A1_GroupKNN',
                'A2_Stability', 'A3_Discrimination', 'A4_PAW_KNN', 'A5_PAW_KNN_Euclid'])
            p.add_argument('--mode', choices=['A', 'B', 'C', 'A_matched'], default='A')
            p.add_argument('--rho', type=float, default=0.05, choices=[0.01, 0.05, 0.1])
    p = sub.add_parser('extract', help='Trich xuat dac trung PE tinh')
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--manifest')
    choice.add_argument('--pe')
    p.add_argument('--output', required=True)
    p.add_argument('--timeout', type=float, default=30)
    p.add_argument('--workers', type=int, default=2, help='So PE xu ly dong thoi; 1 de giam RAM')
    p = sub.add_parser('scan', help='Tao manifest nhap, packing de unknown')
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('split', help='Chia mau goc da xac minh unpacked truoc khi tao packed')
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--quotas', type=int, nargs=4, default=[120, 20, 20, 40])
    p.add_argument('--unseen', type=int, default=200)
    p.add_argument('--allow-smaller', action='store_true')
    p = sub.add_parser('demo', help='Tu chay toan bo bang du lieu gia lap')
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=42)
    sub.add_parser('selftest', help='Kiem tra nhanh cong thuc va quy tac')
    args = parser.parse_args()
    if args.command == 'scan':
        from .data import scan_dataset
        scan_dataset(args)
    elif args.command == 'split':
        from .data import split_manifest
        report = split_manifest(args.manifest, args.output, args.seed, args.quotas, args.unseen, args.allow_smaller)
        print(json.dumps(report, indent=2))
    elif args.command == 'extract':
        from .features.ember import extract_command
        extract_command(args)
    elif args.command == 'demo':
        from .demo import demo_command
        demo_command(args)
    elif args.command == 'selftest':
        from .demo import selftest
        selftest()
    else:
        from .pipeline import fit, evaluate, predict, run_complete
        resolve_data_args(args)
        if args.command == 'fit':
            fit(args)
        elif args.command == 'evaluate':
            evaluate(args)
        elif args.command == 'predict':
            predict(args)
        else:
            run_complete(args)
