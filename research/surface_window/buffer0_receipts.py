"""Check saved physical inputs against their catalog derivation and index all paired runs."""
import hashlib
import importlib.metadata
import json
import subprocess
import os

import numpy as np
import stim
from buffer0_data import DEST
from buffer0_figures import OUTPUT
from data import ARCHIVE,OUT,POINTS,load_prepared,point_dir
from cascade_postselection.window_endpoint import circuit_text,zero_buffer


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def receipt(d,L,registered):
    root = DEST/'registered_z' if registered else DEST
    path = root/f'd{d}_L{L}'
    rec = json.loads((path/'audit.json').read_text())
    pt = zero_buffer(load_prepared(point_dir(d,L)/'point'),require_registered_z=registered)
    model = path/'matching.dem'
    assert stim.DetectorErrorModel.from_file(model) == pt.matching_dem
    file = path/'physical.stim'
    exact = circuit_text(pt.circuit)
    if file.read_text()!=exact:
        # Older Stim text printed probabilities with six significant digits.
        assert file.read_text() == str(pt.circuit)
        file.write_text(exact)
    assert stim.Circuit.from_file(file)==pt.circuit
    rec['circuit_sha256'] = sha(file)
    rec['matching_dem_sha256'] = sha(model)
    (path/'audit.json').write_text(json.dumps(rec,indent=2)+'\n')
    with np.load(path/'shots.npz') as shots:
        assert np.all(np.diff(shots['ids'])>0) and np.isclose(shots['weight'].sum(),rec['shots'])
        assert rec['counts']==[int(round(shots['weight'][(2*(shots['obs']^shots['visible_prediction'])+
                                                (shots['obs']^shots['closed_prediction']))==j].sum())) for j in range(4)]
    with np.load(path/'scores.npz') as scores:
        assert all(np.all(np.isfinite(scores[k])) for k in scores)
        if registered:
            diff = abs(scores['virtual']-scores['closed_abs'])
            assert np.max(diff)<2e-5
            rec['max_absolute_gap_difference'] = float(diff.max())
    rec['run_directory'] = path.as_posix()
    rec['score_stats'] = json.loads((path/'score_stats.json').read_text())
    rec['shot_sha256'] = sha(path/'shots.npz')
    rec['score_sha256'] = sha(path/'scores.npz')
    return rec


if __name__=='__main__':
    OUTPUT.mkdir(parents=True,exist_ok=True)
    freeze = json.loads((OUT/'freeze.json').read_text())
    used = [OUT/'expanded_multi.cbm', OUT/'expanded_wall.cbm', ARCHIVE/'d11_joint32/model.pt',
            OUT/'transfer_d13.pt', OUT/'transfer_d15.pt']
    data = dict(estimator_artifacts={'/'.join(p.parts[-2:]):sha(p) for p in used},packages={k:importlib.metadata.version(k) for k in
                ['stim','pymatching','numpy','torch','rsmf','matplotlib']},
                source_revisions={repo:subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],
                                  text=True).strip() for repo in ['../cascade-decoder','../qec-benchmark-catalog']},
                estimator=freeze['winner'],freeze_sha256=sha(OUT/'freeze.json'),
                baseline_model_hashes=freeze['model_sha256'],
                runs=[receipt(d,L,registered) for registered in [False,True] for d,L in POINTS])
    data['packages']['catboost'] = next(d.version for d in importlib.metadata.distributions(
        path=[os.environ['CATBOOST_SITE']]) if d.metadata['Name'].lower()=='catboost')
    (OUTPUT/'points.json').write_text(json.dumps(data,indent=2)+'\n')
