"""Render and audit all PRW v48 figures from retained scientific inputs.

Example: python build_figures.py --output ../rendered
No model fitting, biological resampling, network connection, or raw-data download.
"""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    if out == HERE or HERE in out.parents:
        parser.error('Choose an output directory outside Figure_source.')
    out.mkdir(parents=True, exist_ok=True)
    logs = out / 'audit'
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    scripts = [
        ('source_data/figures_shared/draw.py', [str(out)]),
        ('source_data/estimator_figure/draw.py', [str(out)]),
        ('source_data/program_figure/draw.py', [str(out)]),
        ('source_data/depth/draw.py', [str(out)]),
        ('source_data/graphical/draw.py', [str(out)]),
        ('render_supp_1_5.py', ['--out-dir', str(out)]),
        ('source_data/decision_study/supplement/render.py', ['--out-dir', str(out)]),
        ('source_data/plot_decisions.py', ['--out-dir', str(out)]),
        ('source_data/v35/capture/render_capture_sensitivity.py', ['--out-dir', str(out)]),
    ]
    def render(job):
        index, (script, params) = job
        log = logs / f'inputs_{index:02d}.json'
        cmd = [sys.executable, '-B', str(HERE/'_run_tracked.py'), '--log', str(log), str(HERE/script), *params]
        result = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        (logs/f'render_{index:02d}.log').write_text(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(f'{script} failed; see {logs/f"render_{index:02d}.log"}')
        print(f'Rendered {script}', flush=True)
        return json.loads(log.read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        inputs = set().union(*pool.map(render, enumerate(scripts)))
    for script, params in [
        ('audit_main.py', [str(out), str(logs/'main')]),
        ('validate_supp_6_10.py', ['--out-dir', str(out)]),
        ('check_graphical.py', ['--output', str(logs/'graphical_numeric_audit.json')]),
    ]:
        subprocess.run([sys.executable, '-B', str(HERE/script), *params], check=True, cwd=HERE, env=env)
    import fitz
    stems = [f'Figure_{i}' for i in range(1,6)] + [f'Supplementary_Figure_{i}' for i in range(1,11)] + ['Graphical_Abstract']
    figures = []
    for stem in stems:
        pdf = out/(stem+'.pdf')
        svg = out/(stem+'.svg')
        assert pdf.is_file() and svg.is_file(), stem
        document = fitz.open(pdf)
        assert len(document) == 1 and len(document[0].get_images()) == 0, stem
        assert abs(document[0].rect.width-504)<.01, stem
        assert 'PertRank' not in document[0].get_text(), stem
        document[0].get_pixmap(dpi=300, alpha=False).save(out/(stem+'.png'))
        figures.append(dict(figure=stem, width_pt=504, height_pt=document[0].rect.height,
                            raster_images_in_pdf=0, png_dpi=300,
                            pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest()))
    manifest = [{'path': p, 'sha256':hashlib.sha256((HERE/p).read_bytes()).hexdigest(),
                 'bytes':(HERE/p).stat().st_size} for p in sorted(inputs)]
    (logs/'read_input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report = dict(status='PASS', figure_count=len(stems), source_files_read=len(inputs),
                  mode='Frozen figure-input rendering and display audit; no new experiment', figures=figures)
    (out/'Figure_Render_Receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'PASS','figures':len(stems),'source_files_read':len(inputs),'output':str(out)}), flush=True)

if __name__ == '__main__':
    main()
