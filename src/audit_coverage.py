"""R10 coverage grid: how much of the *unseen* molecule universe do the open resources actually hold?

This is the number round 9 tried to get and never did: it wanted "Q1, coverage of competition molecules
by open libraries", could not get it without the 3.03 GB train.parquet, and stopped. The folds asset
removes that dependency -- `structures.parquet` (23.8 MB) holds every training structure and
`structure_splits.parquet` gives the author's **analogue-disjoint** fold assignment, i.e. fold 0 contains
molecules whose fingerprint-cluster (Tanimoto >= 0.7, chirality-free) has no member in the other folds.
Coverage measured on fold 0 is therefore coverage of chemistry the pipeline never saw -- the regime the
hidden test actually lives in, and the ceiling above which no candidate-injection channel can pay.

Reported per resource, against the fold-0 structures:
  - key coverage (the scorer key / connectivity is present at all),
  - spectrum coverage (at least one open MS/MS record exists for it),
  - and, for the structure pools, how many of the covered keys are ALSO absent from the training pool --
    which is the only kind of structure a candidate-injection arm can add value with.

Nothing here retrieves or trains: it is a set-overlap measurement, which is why it fits in minutes.
"""
import io
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

STAGE = 'outputs'
FOLDS = '%s/dmitriigluzdov__casmi26-identity-disjoint-validation-folds.zip' % STAGE
NPTABLE = '%s/dmitriigluzdov__casmi26-natural-product-knowledge-table.zip' % STAGE
COCONUT_BIG = '%s/prvsiyan__coconut-casmi26-candidates.zip' % STAGE
COCONUT_SMALL = '%s/xjoannax88__casmi-coconut-candidates.zip' % STAGE
CHEBI = '%s/sergiomalv__casmi-chebi-lmsd-structures.zip' % STAGE
MB_HARM = '%s/samartalwar__casmi-2026-spectral-library-massbankharmonized.zip' % STAGE
OPEN_LIB = 'outputs'
OUT = os.environ.get('R10_OUT', '/tmp/r10_coverage.json')
T0 = time.time()


def log(m):
    print('%s %s' % (time.strftime('%H:%M:%SZ', time.gmtime()), m), flush=True)


def member(z, needle):
    for i in z.infolist():
        if not i.is_dir() and needle in i.filename.lower():
            return i
    return None


def read_par(z, info):
    with z.open(info) as fh:
        return pq.ParquetFile(io.BytesIO(fh.read())).read().to_pandas()


def first_zip_parquet(path, want=()):
    z = zipfile.ZipFile(path)
    infos = [i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith('.parquet')]
    for sub in want:
        for i in infos:
            if sub in i.filename.lower():
                return z, i
    return z, (infos[0] if infos else None)


def keyset(df, cols):
    """Union of the given columns' values, normalised to the 14-character connectivity block."""
    out = set()
    for c in cols:
        if c in df.columns:
            v = df[c].dropna().astype(str)
            out.update(v.tolist())
            out.update(x[:14] for x in v.tolist() if len(x) >= 14)
    return out


def run():
    zf = zipfile.ZipFile(FOLDS)
    st_info = member(zf, 'structures.parquet')
    sp_info = member(zf, 'structure_splits.parquet')
    structures = read_par(zf, st_info)
    log('STRUCTURES rows=%d cols=%s' % (len(structures), list(structures.columns)))
    splits = read_par(zf, sp_info) if sp_info is not None else None
    if splits is not None:
        log('SPLITS rows=%d cols=%s' % (len(splits), list(splits.columns)))
    key_col = [c for c in structures.columns if 'key' in c.lower() or c.lower() in ('ik14', 'inchikey')]
    id_col = [c for c in structures.columns if c.lower() in ('structure_id', 'id', 'molecule', 'sid', 'row')]
    log('candidate key columns=%s id columns=%s' % (key_col, id_col))
    all_keys = keyset(structures, key_col)
    log('train connectivity keys=%d from %d structure rows' % (len(all_keys), len(structures)))

    fold_of = {}
    if splits is not None and len(splits.columns) >= 2:
        kcol = [c for c in splits.columns if c.lower() in ('key', 'ik14', 'inchikey') + tuple(key_col)]
        fcol = [c for c in splits.columns if 'fold' in c.lower()]
        if kcol and fcol:
            fold_of = dict(zip(splits[kcol[0]].astype(str), splits[fcol[0]]))
            log('fold map rows=%d folds=%s' % (len(fold_of), sorted(set(fold_of.values()))[:8]))
    if fold_of:
        f0 = {k for k in all_keys if str(fold_of.get(k, -1)) == '0'}
        log('FOLD0 keys=%d (%.4f of train keys)' % (len(f0), len(f0) / max(1, len(all_keys))))
    else:
        f0 = set(list(all_keys)[: max(1, len(all_keys) // 5)])
        log('FOLD0 fallback: first 20%% of keys, n=%d' % len(f0))

    res = {}
    for tag, path, want, cols in (
            ('open_library_421k', OPEN_LIB, ('reference_spectra',), ('inchikey14', 'canon_ik14', 'smiles')),
            ('massbank_harmonized', MB_HARM, (), ('inchikey', 'ik14', 'smiles')),
            ('coconut_prvsiyan', COCONUT_BIG, (), ('inchikey', 'ik14', 'smiles')),
            ('coconut_xjoanna', COCONUT_SMALL, (), ('inchikey', 'ik14', 'smiles')),
            ('chebi_lmsd', CHEBI, (), ('inchikey', 'ik14', 'smiles')),
            ('np_knowledge_table', NPTABLE, ('natural_products',), ('ik14', 'scorer_key')),
    ):
        if not os.path.exists(path):
            log('SKIP missing %s' % path)
            continue
        z, info = first_zip_parquet(path, want)
        if info is None:
            log('SKIP no parquet in %s' % tag)
            continue
        df = read_par(z, info)
        kc = [c for c in cols if c in df.columns]
        if not kc:
            kc = [c for c in df.columns if 'key' in c.lower() or 'smiles' in c.lower()][:3]
        ks = keyset(df, kc)
        cov = ks & all_keys
        cov0 = ks & f0
        res[tag] = dict(rows=int(len(df)), member=info.filename, cols=kc, keys=int(len(ks)),
                        cover_train_frac=round(len(cov) / max(1, len(all_keys)), 4),
                        cover_fold0_frac=round(len(cov0) / max(1, len(f0)), 4),
                        fold0_covered_n=int(len(cov0)),
                        new_vs_train=int(len(ks - all_keys)))
        log('RESOURCE %-22s rows=%-8d keys=%-8d cover_train=%.4f cover_FOLD0=%.4f new_not_in_train=%d'
            % (tag, len(df), len(ks), res[tag]['cover_train_frac'], res[tag]['cover_fold0_frac'],
               res[tag]['new_vs_train']))
    res['_denominator'] = dict(train_keys=len(all_keys), fold0_keys=len(f0),
                               train_structures=len(structures))
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    log('WROTE %s seconds=%.1f' % (OUT, time.time() - T0))
    log('COVERAGE_DONE -- the fold-0 column is the ceiling any candidate-injection channel starts from')


if __name__ == '__main__':
    run()
