"""Cau hinh chung: nhan, schema 2381 chieu va tham so mo hinh.
Chi sua nhan/schema o day; cac module khac cung doc mot nguon."""




KNOWN = ['Agensla', 'Taskun', 'Stealerc', 'Remcos', 'DCRat']


UNSEEN = ['Convagent', 'Injuke']


UNKNOWN = 5


LABELS = KNOWN + ['Unknown']


DEFAULT_CONFIG = {
    'seed': 42, 'threads': 2, 'target_frr': 0.05,
    'k_candidates': [1, 3, 5, 7, 9],
    'mlp': {
        'hidden': [256, 128], 'd': 64, 'epochs': 100, 'patience': 12,
        'batch_size': 64, 'lr': 0.001, 'weight_decay': 0.0001,
        'seed': 42, 'device': 'cpu',
    },
}


MAX_FILE_BYTES = 128 * 1024 * 1024


MAX_SECTIONS = 128


EXTRACTOR_VERSION = 'g11-user-ember-v1.0.0'


KNOWN_FAMILIES = {name: i for i, name in enumerate(KNOWN)}
UNSEEN_FAMILIES = {name: UNKNOWN for name in UNSEEN}
ALL_VALID_FAMILIES = {**KNOWN_FAMILIES, **UNSEEN_FAMILIES}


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


FIELDS = ['sha256', 'family', 'family_role', 'packing_status', 'packer',
          'original_id', 'group_id', 'split', 'extractor_id']


SPLITS = ['train', 'dev_selection', 'dev_calibration', 'test']


PREPROCESSOR_VERSION = 'g11-modular-preprocessor-v1.0'


CLEANING_POLICY = {'nan': 0.0, 'posinf': 1e6, 'neginf': -1e6}
