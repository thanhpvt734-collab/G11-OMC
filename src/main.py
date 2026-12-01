"""Diem vao duy nhat. Chay python main.py --help de xem cac lenh."""
import os

# Tranh BLAS tao qua nhieu luong khi may dang xu ly nhieu PE.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

if __package__:
    from .cli import main
else:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.cli import main

if __name__ == '__main__':
    main()
