"""Trich xuat 2.381 dac trung tinh tu tep Windows PE cho thi nghiem G11.

Giu nguyen thu tu cac nhom dac trung, bam toan bo ten section chua diem
vao va chuan hoa entropy cua cua so ngan theo do dai khoi thuc te.

Vector co cau truc tuong tu EMBER, nhung khong bao dam trung khop gia tri
voi EMBER JSONL cu. Can dung cung mot phien ban bo trich xuat cho mau goc,
mau sau packing va tat ca cac tap Train, Dev, Test.
"""

from pathlib import Path
import hashlib
import re

import lief
import numpy as np
from sklearn.feature_extraction import FeatureHasher

from .static_features import _precheck, MAX_FILE_BYTES


EXTRACTOR_VERSION = 'g11-user-ember-v1.0.0'

# Nam ho known duoc gan nhan rieng; hai ho unseen dung chung nhan Unknown = 5.
KNOWN_FAMILIES = {
    'Agensla': 0,
    'Taskun': 1,
    'Stealerc': 2,
    'Remcos': 3,
    'DCRat': 4,
}
UNSEEN_FAMILIES = {'Convagent': 5, 'Injuke': 5}
ALL_VALID_FAMILIES = {**KNOWN_FAMILIES, **UNSEEN_FAMILIES}

# Moi khoang co dang [start, stop): lay start nhung khong lay stop.
# Thu tu nay phai trung voi thu tu ghep vector trong extract_from_bytes().
FEATURE_GROUP_SLICES = {
    'byte_histogram': (0, 256),
    'byte_entropy_histogram': (256, 512),
    'strings': (512, 616),
    'general_file_info': (616, 626),
    'pe_header': (626, 688),
    'sections': (688, 943),
    'imports_exports': (943, 2351),
    'data_directories': (2351, 2381),
}
TOTAL_DIM = 2381


def schema_id():
    """Tao ma schema tu phien ban bo trich xuat va phien ban LIEF."""
    return EXTRACTOR_VERSION + '-lief-' + lief.__version__


def schema():
    """Mo ta kich thuoc, vi tri cac nhom va quy tac xu ly dac trung."""
    return {
        'schema_id': schema_id(),
        'dimension': TOTAL_DIM,
        'source_format': 'pe-user-ember',
        'groups': [
            dict(name=n, start=s, stop=e)
            for n, (s, e) in FEATURE_GROUP_SLICES.items()
        ],
        'source': (
            'User-provided ember.py, repaired indentation and LIEF API compatibility'
        ),
        'numeric_policy': (
            'Extractor NaN, +Inf and -Inf become 0; counts recorded per sample'
        ),
        'entry_section_hashing': (
            'full section name token, not legacy character hashing'
        ),
        'short_entropy_window_divisor': 'actual block length',
        'packing_status_inference': 'none',
    }


class ModernEMBERExtractor:
    """Trich xuat 8 nhom dac trung va luu trang thai cua lan xu ly gan nhat."""

    def __init__(self):
        """Khoi tao bieu thuc tim chuoi, thong tin loi va bo dem lam sach."""
        self._str_path = re.compile(rb'c:\\', re.IGNORECASE)
        self._str_url = re.compile(rb'https?://', re.IGNORECASE)
        self._str_reg = re.compile(rb'HKEY_')
        self._str_mz = re.compile(rb'MZ')

        # Giu nguyen dai byte 0x20-0x7f va do dai toi thieu 5 cua ban goc.
        self._printable_re = re.compile(rb'[\x20-\x7f]{5,}')
        self.last_error = None
        self.last_cleaning_counts = {
            'nan': 0,
            'positive_inf': 0,
            'negative_inf': 0,
        }

    @staticmethod
    def _hash_string_list(items, n_features):
        """Bam danh sach chuoi thanh vector co so chieu co dinh."""
        if not items:
            return np.zeros(n_features, dtype=np.float32)
        return (
            FeatureHasher(
                n_features=n_features,
                input_type='string',
                alternate_sign=True,
            )
            .transform([items])
            .toarray()[0]
            .astype(np.float32)
        )

    @staticmethod
    def _hash_pair_list(pairs, n_features):
        """Bam cac cap (ten, gia tri) thanh vector co so chieu co dinh."""
        if not pairs:
            return np.zeros(n_features, dtype=np.float32)
        return (
            FeatureHasher(
                n_features=n_features,
                input_type='pair',
                alternate_sign=True,
            )
            .transform([pairs])
            .toarray()[0]
            .astype(np.float32)
        )

    @staticmethod
    def _enum_name(obj):
        """Lay ten enum; tra ve chuoi rong neu khong co doi tuong."""
        if obj is None:
            return ''
        return getattr(obj, 'name', str(obj).split('.')[-1])

    @staticmethod
    def _characteristics(obj, *names):
        """Thu cac ten thuoc tinh LIEF; bao loi neu khong tim thay ten nao."""
        for name in names:
            if hasattr(obj, name):
                return list(getattr(obj, name))
        raise AttributeError('LIEF object exposes none of: ' + ', '.join(names))

    def extract_byte_histogram(self, raw_bytes):
        """Tinh tan suat tuong doi cua 256 gia tri byte trong tep."""
        if not raw_bytes:
            return np.zeros(256, dtype=np.float32)
        counts = np.bincount(
            np.frombuffer(raw_bytes, dtype=np.uint8),
            minlength=256,
        )
        return (counts / counts.sum()).astype(np.float32)

    def extract_byte_entropy_histogram(self, raw_bytes, window=2048, step=1024):
        """Tao histogram 16 x 16 ket hop nhom byte va muc entropy."""
        if window <= 0 or step <= 0:
            raise ValueError('window and step must be positive')
        output = np.zeros((16, 16), dtype=np.float64)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        if not len(arr):
            return output.ravel().astype(np.float32)

        # Tep ngan hon window dung toan bo du lieu lam mot khoi.
        # Voi tep dai, chi lay cua so du do dai; giu cach xu ly duoi cua ban goc.
        blocks = [arr] if len(arr) < window else (
            arr[start:start + window]
            for start in range(0, len(arr) - window + 1, step)
        )
        for block in blocks:
            # Lay 4 bit cao de gom 256 gia tri byte thanh 16 nhom.
            counts = np.bincount(block >> 4, minlength=16)
            p = counts[counts > 0] / float(len(block))
            entropy = -np.sum(p * np.log2(p)) * 2.0
            entropy_bin = min(max(int(entropy * 2.0), 0), 15)
            output[entropy_bin] += counts
        return (output.ravel() / output.sum()).astype(np.float32)

    def extract_strings(self, raw_bytes):
        """Trich xuat 104 dac trung ve chuoi va cac mau ky tu dac biet."""
        strings = self._printable_re.findall(raw_bytes)
        counts = np.zeros(96, dtype=np.float64)
        average = entropy = 0.0
        if strings:
            joined = b''.join(strings)
            average = len(joined) / len(strings)
            counts = np.bincount(
                np.frombuffer(joined, dtype=np.uint8) - 0x20,
                minlength=96,
            )
        total = counts.sum()
        distribution = counts / total if total else counts
        positive = distribution[distribution > 0]
        if positive.size:
            entropy = -np.sum(positive * np.log2(positive))

        # Van dem duong dan, URL, HKEY_ va MZ tren byte goc,
        # ke ca khi khong co chuoi nao dat do dai toi thieu 5 ky tu.
        return np.r_[
            len(strings),
            average,
            total,
            distribution,
            entropy,
            len(self._str_path.findall(raw_bytes)),
            len(self._str_url.findall(raw_bytes)),
            len(self._str_reg.findall(raw_bytes)),
            len(self._str_mz.findall(raw_bytes)),
        ].astype(np.float32)

    def extract_general_file_info(self, raw_bytes, lbinary):
        """Lay 10 dac trung tong quat: kich thuoc, so ham va cac co PE."""
        if lbinary is None:
            return np.array([len(raw_bytes)] + [0] * 9, dtype=np.float32)
        exports = list(lbinary.exported_functions) if lbinary.has_exports else []
        imports = (
            sum(len(list(lib.entries)) for lib in lbinary.imports)
            if lbinary.has_imports else 0
        )
        signature = getattr(
            lbinary,
            'has_signatures',
            getattr(lbinary, 'has_signature', False),
        )
        return np.array(
            [
                len(raw_bytes),
                lbinary.virtual_size,
                int(lbinary.has_debug),
                len(exports),
                imports,
                int(lbinary.has_relocations),
                int(lbinary.has_resources),
                int(signature),
                int(lbinary.has_tls),
                len(list(lbinary.symbols)),
            ],
            dtype=np.float32,
        )

    def extract_pe_header(self, lbinary):
        """Ghep thong tin so va cac truong enum da bam thanh 62 dac trung."""
        if lbinary is None:
            return np.zeros(62, dtype=np.float32)
        hdr, opt = lbinary.header, lbinary.optional_header
        chars = [
            self._enum_name(c)
            for c in self._characteristics(
                hdr, 'characteristics_list', 'characteristics_lists'
            )
        ]
        dll = [
            self._enum_name(c)
            for c in self._characteristics(
                opt, 'dll_characteristics_lists', 'dll_characteristics_list'
            )
        ]

        def enum_hash(value):
            """Bam mot gia tri enum thanh vector 10 chieu."""
            name = self._enum_name(value)
            return self._hash_string_list([name] if name else [], 10)

        scalars = [
            getattr(opt, key)
            for key in (
                'major_image_version',
                'minor_image_version',
                'major_linker_version',
                'minor_linker_version',
                'major_operating_system_version',
                'minor_operating_system_version',
                'major_subsystem_version',
                'minor_subsystem_version',
                'sizeof_code',
                'sizeof_headers',
                'sizeof_heap_commit',
            )
        ]
        return np.concatenate(
            [
                [hdr.time_date_stamps],
                enum_hash(hdr.machine),
                self._hash_string_list(chars, 10),
                enum_hash(opt.subsystem),
                self._hash_string_list(dll, 10),
                enum_hash(opt.magic),
                scalars,
            ]
        ).astype(np.float32)

    def extract_sections(self, lbinary):
        """Lay 255 dac trung ve kich thuoc, entropy, ten va quyen section."""
        if lbinary is None:
            return np.zeros(255, dtype=np.float32)
        sections = list(lbinary.sections)
        if not sections:
            return np.zeros(255, dtype=np.float32)
        try:
            entry = lbinary.section_from_rva(
                lbinary.optional_header.addressof_entrypoint
            )
        except (RuntimeError, ValueError):
            entry = None
        entry_name = (
            entry.name.strip('\x00') if entry is not None and entry.name else ''
        )
        sizes, entropies, vsizes, entry_props = [], [], [], []
        nrx = nw = 0
        for sec in sections:
            name = sec.name.strip('\x00') if sec.name else ''
            props = [
                self._enum_name(c)
                for c in self._characteristics(
                    sec, 'characteristics_lists', 'characteristics_list'
                )
            ]
            # nrx dem section vua doc vua thuc thi; nw dem section co quyen ghi.
            nrx += 'MEM_READ' in props and 'MEM_EXECUTE' in props
            nw += 'MEM_WRITE' in props
            sizes.append((name, float(sec.size)))
            entropies.append((name, float(sec.entropy)))
            vsizes.append((name, float(sec.virtual_size)))
            if name == entry_name:
                entry_props.extend(props)
        general = [
            len(sections),
            sum(s.size == 0 for s in sections),
            sum(not s.name or s.name.strip('\x00') == '' for s in sections),
            nrx,
            nw,
        ]

        # Bam ca ten section chua diem vao, khong tach ten thanh tung ky tu.
        return np.concatenate(
            [
                general,
                self._hash_pair_list(sizes, 50),
                self._hash_pair_list(entropies, 50),
                self._hash_pair_list(vsizes, 50),
                self._hash_string_list([entry_name] if entry_name else [], 50),
                self._hash_string_list(entry_props, 50),
            ]
        ).astype(np.float32)

    def extract_imports_exports(self, lbinary):
        """Bam ten thu vien, ham import va ham export thanh 1.408 dac trung."""
        if lbinary is None:
            return np.zeros(1408, dtype=np.float32)
        libraries, imports, exports = [], [], []
        if lbinary.has_imports:
            for lib in lbinary.imports:
                name = (lib.name or '').lower()
                libraries.append(name)
                for entry in lib.entries:
                    # Ham import theo so thu tu duoc bieu dien bang ordinalN.
                    function = (
                        f'ordinal{entry.ordinal}'
                        if entry.is_ordinal else (entry.name or '')
                    )
                    imports.append(name + ':' + function[:10000])
        if lbinary.has_exports:
            for function in lbinary.exported_functions:
                name = function if isinstance(function, str) else function.name
                if name:
                    exports.append(name[:10000])
        return np.concatenate(
            [
                self._hash_string_list(sorted(set(libraries)), 256),
                self._hash_string_list(imports, 1024),
                self._hash_string_list(exports, 128),
            ]
        )

    def extract_data_directories(self, lbinary):
        """Lay kich thuoc va RVA cua toi da 15 data directory, du 30 chieu."""
        output = np.zeros(30, dtype=np.float32)
        if lbinary is not None:
            for i, directory in enumerate(lbinary.data_directories):
                if i == 15:
                    break
                output[2 * i:2 * i + 2] = [directory.size, directory.rva]
        return output

    def extract_from_bytes(self, raw_bytes):
        """Tra ve (vector, hop_le); luu nguyen nhan vao last_error neu loi."""
        self.last_error = None
        self.last_cleaning_counts = {
            'nan': 0,
            'positive_inf': 0,
            'negative_inf': 0,
        }
        try:
            # Kiem tra so bo va doi chieu so section de tranh parse PE thieu.
            info = _precheck(raw_bytes)
            lbinary = lief.PE.parse(raw_bytes)
            if lbinary is None or len(list(lbinary.sections)) != info['section_count']:
                raise ValueError('LIEF failed to parse complete PE section table')
            groups = [
                self.extract_byte_histogram(raw_bytes),
                self.extract_byte_entropy_histogram(raw_bytes),
                self.extract_strings(raw_bytes),
                self.extract_general_file_info(raw_bytes, lbinary),
                self.extract_pe_header(lbinary),
                self.extract_sections(lbinary),
                self.extract_imports_exports(lbinary),
                self.extract_data_directories(lbinary),
            ]

            # Kiem tra so chieu tung nhom truoc khi ghep vector hoan chinh.
            for value, (name, (start, end)) in zip(
                groups, FEATURE_GROUP_SLICES.items()
            ):
                if value.shape != (end - start,):
                    raise ValueError('Invalid feature dimension: ' + name)
            full = np.concatenate(groups).astype(np.float32)
            self.last_cleaning_counts = {
                'nan': int(np.isnan(full).sum()),
                'positive_inf': int(np.isposinf(full).sum()),
                'negative_inf': int(np.isneginf(full).sum()),
            }

            # Ghi so gia tri bat thuong truoc khi thay NaN va vo cuc bang 0.
            return np.nan_to_num(full, nan=0.0, posinf=0.0, neginf=0.0), True
        except Exception as exc:
            # Vector 0 chi la gia tri tra ve khi loi; phai kiem tra co False.
            # Khong dung vector nay de suy luan ho hoac tu gan nhan Unknown.
            self.last_error = f'{type(exc).__name__}: {exc}'
            return np.zeros(TOTAL_DIM, dtype=np.float32), False

    @staticmethod
    def split_into_groups(feature_matrix):
        """Tach vector hoac ma tran 2.381 chieu thanh 8 nhom dac trung."""
        matrix = np.asarray(feature_matrix)
        if matrix.ndim not in (1, 2) or matrix.shape[-1] != TOTAL_DIM:
            raise ValueError('Expected (2381,) or (N, 2381)')
        return {
            name: matrix[..., start:end]
            for name, (start, end) in FEATURE_GROUP_SLICES.items()
        }


def extract_path(path):
    """Doc tep PE va tra ve vector kem metadata; phat sinh ngoai le neu loi."""
    path = Path(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('file exceeds 128 MiB extractor limit')
    with path.open('rb') as stream:
        # Doc toi da gioi han + 1 byte, sau do chuyen qua buoc precheck.
        raw = stream.read(MAX_FILE_BYTES + 1)
    extractor = ModernEMBERExtractor()
    vector, valid = extractor.extract_from_bytes(raw)
    if not valid:
        raise ValueError(extractor.last_error)
    return vector, {
        'sha256': hashlib.sha256(raw).hexdigest(),
        'schema_version': schema_id(),
        'extractor_id': schema_id(),
        'lief_version': lief.__version__,
        'dimension': TOTAL_DIM,
        'file_size': len(raw),
        'packing_status': 'unknown',
        'cleaning_counts': extractor.last_cleaning_counts.copy(),
    }


def process_sample_record(
    extractor,
    file_path,
    family,
    packing_status='unknown',
    packer='none',
    original_id=None,
    split='unassigned',
):
    """Tao ban ghi dac trung va metadata cho mot mau thuoc 7 ho da chon.

    Ho ngoai danh sach gay ValueError. Loi doc tep hoac trich xuat duoc
    tra ve bang ban ghi status='error'. Nhan ho chi nam trong metadata.
    """
    if family not in ALL_VALID_FAMILIES:
        raise ValueError('Family outside the fixed seven-family experiment: ' + family)
    try:
        path = Path(file_path)
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError('file exceeds 128 MiB extractor limit')
        with path.open('rb') as f:
            raw = f.read(MAX_FILE_BYTES + 1)
        sha = hashlib.sha256(raw).hexdigest()
        vector, valid = extractor.extract_from_bytes(raw)
        if not valid:
            raise ValueError(extractor.last_error)
    except (OSError, ValueError) as exc:
        return {
            'status': 'error',
            'error_msg': str(exc),
            'file_path': str(file_path),
            'family': family,
        }

    # Voi mau packed, can truyen original_id cua mau goc de giu lien ket cap.
    # Trang thai packing do ben goi cung cap, khong tu suy ra tu vector.
    return {
        'status': 'ok',
        'features': vector,
        'metadata': {
            'sha256': sha,
            'family': family,
            'family_role': 'known' if family in KNOWN_FAMILIES else 'unseen',
            'target_label': ALL_VALID_FAMILIES[family],
            'packing_status': packing_status,
            'packer': packer,
            'original_id': original_id or sha,
            'split': split.replace('-', '_'),
            'extractor_id': schema_id(),
            'cleaning_counts': extractor.last_cleaning_counts.copy(),
        },
    }

