"""Cau hinh chung: nhan, schema 2381 chieu va tham so mo hinh.
Chi sua nhan/schema o day; cac module khac cung doc mot nguon."""




KNOWN = ['Agensla', 'Taskun', 'Stealerc', 'Remcos', 'DCRat']


UNSEEN = ['Convagent', 'Injuke']


UNKNOWN = 5


LABELS = KNOWN + ['Unknown']


# [SUA] theo kich ban: k0 = 5 (thang khoang cach, doc lap voi k du doan);
# k chon trong {1,3,5,7,11,15}; MLP 128-64, dropout 0,2, batch 32, toi da 200 epoch,
# patience 15 theo macro-F1 Dev-selection; ViM D = 32 tren bieu dien m = 64.
# Muc tu choi rho (1%, 5%, 10%) va cach A/B/C duoc dat trong pipeline.RHOS/MODES.
DEFAULT_CONFIG = {
    'seed': 42, 'threads': 2, 'k0': 5,
    'k_candidates': [1, 3, 5, 7, 11, 15],
    'mlp': {
        'hidden': [128, 64], 'd': 32, 'dropout': 0.2, 'epochs': 200, 'patience': 15,
        'batch_size': 32, 'lr': 0.001, 'weight_decay': 0.0001,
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
