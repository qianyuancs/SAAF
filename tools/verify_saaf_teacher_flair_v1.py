"""Bounded teacher/text-table verification; run with the original tdbi Python."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def select_rows(manifest, reference):
    obj = json.loads(manifest.read_text(encoding='utf-8'))
    rows = obj if isinstance(obj, list) else [r for v in obj.values() if isinstance(v, list) for r in v]
    groups = {False: [], True: []}
    for original in rows:
        if original.get('split') != 'train':
            continue
        name = f"{original['zone']}_{original['image_id']}" if 'zone' in original else str(original['image_id'])
        if name in {'.', '..'} or any(c in name for c in '/\\:\x00'):
            raise ValueError(f'Unsafe sample ID: {name!r}')
        meta_path = reference / name / 'meta.json'
        if not meta_path.is_file() or not (reference / name / 'change_score.png').is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('teacher') != 'spat_tcl_rgb_agreement_v1':
            continue
        empty = bool(meta.get('is_nochange', False))
        if not empty and meta.get('score_smooth') != 5:
            continue
        if len(groups[empty]) >= (2 if empty else 4):
            continue
        row = {k: v for k, v in original.items() if k not in {'change_mask', 'm1', 'm2', 'M1', 'M2'}}
        for key in ('i1', 'i2'):
            p = Path(row[key])
            if not p.is_absolute():
                p = manifest.parent / p
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f'Missing/empty selected input: {p}')
            row[key] = str(p.resolve())
        groups[empty].append((name, row, meta))
        if len(groups[False]) == 4 and len(groups[True]) == 2:
            break
    if len(groups[False]) != 4 or len(groups[True]) != 2:
        raise RuntimeError(f'Need 4 change and 2 no-change cached training samples; found {len(groups[False])} and {len(groups[True])}. No generation started.')
    selected = groups[False] + groups[True]
    if len({name for name, _, _ in selected}) != 6:
        raise ValueError('Duplicate selected sample IDs')
    return selected


def run_stage(name, command, cwd, run_dir):
    print(f'===== {name} =====', flush=True)
    env = os.environ.copy()
    # Each stage resolves imports from its own checkout, not an inherited PYTHONPATH.
    env.pop('PYTHONPATH', None)
    env['PYTHONUNBUFFERED'] = '1'
    with (run_dir / f'{name}.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors='replace')
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
        code = process.wait()
    if code:
        raise RuntimeError(f'{name} failed (exit {code}); see {run_dir / (name + ".log")}')


COMPARE = r'''
import json, sys, inspect
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from saaf.checkpoints import load_checkpoint, state_dict
run, reference, full = map(Path, sys.argv[1:])
selection = json.loads((run / 'selection.json').read_text())
results = []
for item in selection:
    name = item['sample']
    with Image.open(run / 'original' / name / 'change_score.png') as im: original = np.array(im)
    with Image.open(run / 'reorganized' / name / 'change_score.png') as im: new = np.array(im)
    with Image.open(reference / name / 'change_score.png') as im: cached = np.array(im)
    if original.shape != (256, 256) or new.shape != original.shape or cached.shape != original.shape:
        raise ValueError('Unexpected score shape for ' + name)
    diff = np.abs(original.astype(np.int16) - new.astype(np.int16))
    cached_diff = np.abs(cached.astype(np.int16) - new.astype(np.int16))
    with Image.open(run / 'reorganized' / name / 'pseudo_mask.png') as im: mask = np.array(im) > 0
    expected = new.astype(np.float32) / 255.0 >= 0.25
    target_ok = bool(np.array_equal(mask, expected))
    empty_ok = not item['is_nochange'] or bool(not np.any(new))
    results.append({'sample': name, 'is_nochange': item['is_nochange'],
        'original_vs_reorganized_max_uint8_error': int(diff.max()),
        'original_vs_reorganized_different_pixels': int(np.count_nonzero(diff)),
        'cached_vs_reorganized_max_uint8_error': int(cached_diff.max()),
        'cached_vs_reorganized_different_pixels': int(np.count_nonzero(cached_diff)),
        'training_threshold_mask_correct': target_ok, 'nochange_zero_score_correct': empty_ok})
table = load_checkpoint(run / 'text_table.pth')
checkpoint = load_checkpoint(full)
state = state_dict(checkpoint)
mapping = json.loads((run / 'class_map.json').read_text())['class_to_id']
if table['class_to_id'] != mapping:
    raise ValueError('Exported class map mismatch')
stored_mapping = checkpoint.get('class_map', {}).get('class_to_id')
if stored_mapping is not None and stored_mapping != mapping:
    raise ValueError('Detector checkpoint class map mismatch')
text_report = {}
for key in ('source_emb.text_features', 'target_emb.text_features'):
    old, new = state[key].float().cpu(), table['text_features'].float().cpu()
    if old.shape != new.shape or not torch.isfinite(new).all():
        raise ValueError('Invalid text feature table')
    text_report[key] = {'shape': list(new.shape), 'max_abs_error': (old-new).abs().max().item(),
        'exact': torch.equal(old, new), 'allclose_rtol1e_5_atol1e_6': torch.allclose(old, new, rtol=1e-5, atol=1e-6)}
parity = all(r['original_vs_reorganized_max_uint8_error'] == 0 and r['training_threshold_mask_correct'] and r['nochange_zero_score_correct'] for r in results)
text_ok = all(v['allclose_rtol1e_5_atol1e_6'] for v in text_report.values())
cached_ok = all(r['cached_vs_reorganized_max_uint8_error'] == 0 for r in results)
report = {'status': 'PASS' if parity and text_ok and cached_ok else 'REVIEW_REQUIRED',
    'torch': torch.__version__, 'numpy': np.__version__, 'cuda_available': torch.cuda.is_available(),
    'selected_samples': 6, 'original_vs_reorganized_exact': parity,
    'historical_cached_scores_exact': cached_ok, 'text_features_within_stated_tolerance': text_ok,
    'text_features': text_report, 'samples': results,
    'scope': 'Six training samples and frozen class text table; not full teacher regeneration or TCL adaptation training. Cached scores lack a recorded TCL checkpoint hash; mismatches require investigation, not automatic regeneration.'}
(run / 'final_results.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
if report['status'] != 'PASS': sys.exit(2)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-root', default='/root/autodl-tmp/tcl')
    parser.add_argument('--release-root', default='/root/autodl-tmp/SAAF_release_candidate')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    original, release = Path(args.original_root).resolve(), Path(args.release_root).resolve()
    manifest = original / 'output/tdbi_nochange_hardneg/tdbi_real3w_plus_nochange6k_manifest_v2_nochange_other.json'
    class_map = original / 'output/tdbi_dg_class_map_flair.json'
    tcl = original / 'output/tdbi_tcl_da/full/checkpoint.pth'
    full = original / 'output/tdbi_pseudo_student/student_textname_spat_asymdice035065_real3w_plus_nochange6k_v1/best.pth'
    reference = original / 'output/tdbi_pseudo_student/pseudo_spat_tcl_rgb_agreement_real3w_plus_nochange6k_v1'
    teacher = original / 'tdbi_tcl_pseudo_student_impl/tools/generate_student_pseudo_spat_v1.py'
    for path in (manifest, class_map, tcl, full, teacher, release/'saaf/pseudo.py', release/'saaf/text_table.py'):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    selected = select_rows(manifest, reference)
    print('Selected:', [(name, bool(meta.get('is_nochange'))) for name, _, meta in selected], flush=True)
    if args.preflight_only:
        print('FILE AND SAMPLE PREFLIGHT PASSED (does not load TCL or verify CUDA dependencies)')
        return
    parent = release / 'outputs/verification'
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='flair_teacher.', dir=parent))
    print('REPORT DIRECTORY:', run, flush=True)
    try:
        save(run/'manifest.json', [row for _, row, _ in selected])
        save(run/'class_map.json', json.loads(class_map.read_text()))
        save(run/'selection.json', [{'sample': name, 'is_nochange': bool(meta.get('is_nochange')),
             'historical_metadata': meta, 'historical_score_sha256': digest(reference/name/'change_score.png'),
             'image_sha256': {k: digest(row[k]) for k in ('i1','i2')}} for name, row, meta in selected])
        save(run/'provenance.json', {'python':sys.version, 'tcl_checkpoint':str(tcl),
             'tcl_checkpoint_sha256':digest(tcl), 'student_checkpoint_sha256':digest(full),
             'class_map_sha256':digest(class_map), 'original_teacher_sha256':digest(teacher),
             'script_sha256':digest(__file__), 'score_smooth':5, 'kp_w':0.3, 'apply_pamr':False,
             'image_size':256, 'teacher_threshold':0.25})
        common = ['--manifest',str(run/'manifest.json'),'--class-map',str(class_map),
                  '--tcl-checkpoint',str(tcl),'--split','train','--image-size','256','--score-smooth','5','--kp-w','0.3']
        run_stage('original_teacher',[sys.executable,str(teacher),*common,'--out-root',str(run/'original')],original,run)
        run_stage('reorganized_teacher',[sys.executable,'-m','saaf','pseudo',*common,'--teacher','agreement',
                  '--teacher-threshold','0.25','--out-root',str(run/'reorganized')],release,run)
        run_stage('text_table',[sys.executable,'-m','saaf','text-table','--class-map',str(class_map),
                  '--tcl-checkpoint',str(tcl),'--output',str(run/'text_table.pth')],release,run)
        run_stage('compare',[sys.executable,'-c',COMPARE,str(run),str(reference),str(full)],release,run)
        print('TEACHER VERIFICATION COMPLETE:',run/'final_results.json',flush=True)
    except Exception as error:
        save(run/'failure.json', {'error':str(error),'report_directory':str(run)})
        print('VERIFICATION STOPPED. Preserve logs in:',run,flush=True)
        raise


if __name__ == '__main__':
    main()
