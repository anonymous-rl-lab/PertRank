"""Run from any working directory; outputs must be new and outside the package."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
S1=ROOT/'Data_S1/source_data'
S2=ROOT/'Data_S2'
STUDY=S1/'decision_study'

def launch(script,*args):
    subprocess.run([sys.executable,'-B',str(script),*map(str,args)],check=True,cwd=S1)

def verify():
    lines=globals().get('CHECKSUM_FILE',HERE/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in lines:
        sha,f=line.split('  ',1)
        if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('Checksum mismatch: '+f)
    print('Verified',len(lines),'files.',flush=True)
    return len(lines)

def compare(folder,truth):
    import pandas as pd
    refs=sorted(truth.glob('*.csv'))
    outputs=sorted(folder.glob('*.csv'))
    assert refs and [x.name for x in refs]==[x.name for x in outputs]
    same=0
    for f,o in zip(refs,outputs):
        if f.read_bytes()==o.read_bytes():
            same+=1
        else:
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(o),check_dtype=False,
                                          rtol=1e-10,atol=1e-10)
    return {'matched':len(refs),'byte_identical':same}

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not use -O: checks must remain active.')
    # Use the bundled implementation both here (runpy) and in child interpreters.
    local_source = str(S2)
    sys.path.insert(0, local_source)
    existing = os.environ.get('PYTHONPATH', '').split(os.pathsep)
    os.environ['PYTHONPATH'] = os.pathsep.join([local_source, *(p for p in existing if p and p != local_source)])
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path,nargs='?')
    ap.add_argument('--hashes-only',action='store_true')
    ap.add_argument('--workers',type=int,choices=range(1,5),default=3)
    ap.add_argument('--fixed',action='store_true',help='Also rerun archived fixed-panel factorials and all random permutations.')
    ap.add_argument('--plots',action='store_true',help='Also render the five main figures, six supplemental figures and graphical abstract from supplied sources.')
    ap.add_argument('--records',action='store_true',help='Recompute comparisons from paired pilot outcomes and retained profile inputs.')
    args=ap.parse_args()
    if args.records and (args.plots or args.fixed):
        ap.error('--records uses existing pilot outcomes. Use the cell replay for --fixed or --plots.')
    if not S2.is_dir():
        ap.error('Extract Data_S1 and Data_S2 into the same parent directory. See Data_S1/README.md.')
    report={'sha256_files':verify()}
    if args.hashes_only:sys.exit(0)
    if not args.out:ap.error('Choose a new output folder.')
    out=args.out.resolve()
    if out==ROOT or ROOT in out.parents or out.exists():ap.error('Use a NEW directory outside this package.')
    out.mkdir(parents=True)
    for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[var]='1'
    sys.dont_write_bytecode=True
    if args.records:
        from record_replay import run
        report.update(run(out))
        (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print("Paired-record replay complete.",flush=True)
        sys.exit(0)
    launch(S1/'v42_table1/build.py','--check',S1/'v42_table1/values.csv')
    report['main_table_1'] = '16 displayed values verified against retained input contrasts and screen means'
    launch(STUDY/'checks/check_evidence.py',S1,out/'checks')
    launch(STUDY/'allocation/replay.py',S2,out/'allocation','--workers',args.workers)
    launch(STUDY/'profile/build.py',S1,out/'profile','--workers',args.workers)
    launch(STUDY/'extensions/build.py',S1,out/'extensions','--profile',out/'profile')
    launch(STUDY/'policies/example.py',S2,out/'policies.json')
    report['policies']=json.loads((out/'policies.json').read_text(encoding='utf-8'))
    if report['policies']['status']!='PASS':
        raise RuntimeError('Policy example failed.')
    launch(STUDY/'synthesis/build.py',S1,out/'synthesis')
    launch(STUDY/'margins/check.py',S1,out/'margins')
    for stage in ('allocation','profile','extensions','checks','synthesis','margins'):
        report[stage]=compare(out/stage,STUDY/stage/'results')
    with tempfile.TemporaryDirectory(dir=out) as work:
        runpy.run_path(str(S2/'run.py'))['restore'](Path(work))
        launch(STUDY/'sharing/diagnose.py',work,out/'sharing')
        report['sharing']=compare(out/'sharing',STUDY/'sharing/results')
        launch(STUDY/'allocation/independent.py',work,out/'allocation/inputs.csv')
    report['independent']='passed: direct reconstruction of eight paired inputs and cross-check of all summary point estimates'
    launch(S1/'mechanism/run.py',out/'mechanism')
    report['mechanism']=json.loads((out/'mechanism/receipt.json').read_text())
    launch(S1/'depth/run.py',out/'depth','--workers',args.workers)
    report['depth']=json.loads((out/'depth/depth_receipt.json').read_text())
    summarize=runpy.run_path(str(HERE/'selection_evidence.py'))['summarize']
    report['selection_evidence']=summarize(out)
    (out/'selection_evidence.json').write_text(json.dumps(report['selection_evidence'],indent=2)+'\n',encoding='utf-8')
    if args.fixed:
        launch(S2/'run.py',out/'fixed','--verify','full','--workers',args.workers)
        report['fixed']='completed'
    if args.plots:
        dest=out/'plots'
        dest.mkdir()
        os.environ['MPLBACKEND']='Agg'
        for script in (S1/'plot_decisions.py',STUDY/'supplement/render.py',S1/'v35/capture/render_capture_sensitivity.py'):
            launch(script,'--out-dir',dest)
        for name in ('figures_shared','estimator_figure','program_figure','depth','graphical'):
            launch(S1/name/'draw.py',dest)
        expected = {f'Figure_{j}.pdf' for j in range(1,6)} | {'Graphical_Abstract.pdf'} | {f'Supplementary_Figure_{j}.pdf' for j in (2,6,7,8,9,10)}
        if not all((dest/f).is_file() for f in expected):
            raise RuntimeError('Missing plots: '+str(expected-set(f.name for f in dest.glob('*.pdf'))))
        report['plots']=sorted(f.name for f in dest.glob('*.pdf'))
    (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

