"""Render all 17 PRW v48 publication files from frozen data and verify their pixels.

The scientific full/quick/prepare commands retain their original interfaces.
--from-plots is accepted by the full launcher; final v48 graphics are rebuilt
from the frozen numeric inputs, never relabeled from historical PDF artwork.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import fitz
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EDITION=HERE/'v48'

def verify_figures(folder):
    expected=json.loads((HERE/'published_pixels.json').read_text())
    measured={}
    for name,reference in expected.items():
        path=folder/name
        if path.suffix=='.pdf':
            with fitz.open(path) as document:
                if len(document)!=1:raise ValueError('Expected a single-page graphic: '+name)
                pixmap=document[0].get_pixmap(matrix=fitz.Matrix(2,2),colorspace=fitz.csRGB,alpha=False)
                width,height,pixels=pixmap.width,pixmap.height,pixmap.samples
        else:
            with Image.open(path) as image:
                width,height=image.size;pixels=image.convert('RGBA').tobytes()
        current=[width,height,hashlib.sha256(pixels).hexdigest()]
        if current!=reference:raise ValueError(f'Published v48 pixel comparison differs for {name}: {current}')
        measured[name]=current
    return measured

def render(output,plot_inputs=None,workers=3):
    if plot_inputs is not None and not plot_inputs.is_dir():
        raise ValueError('--from-plots must name the journal workflow plot directory')
    # v48 changes the publication display, not the source scientific pipeline.
    # The journal's historical plotting outputs are not used to overwrite it.
    with TemporaryDirectory(prefix='prw-v48-display-') as folder:
        flat=Path(folder)/'rendered'
        env={**os.environ,'MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1',
             'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        subprocess.run([sys.executable,'-B',str(EDITION/'build_figures.py'),
                        '--output',str(flat),'--workers',str(workers)],check=True,cwd=EDITION,env=env)
        (output/'LaTeX/figures').mkdir(parents=True)
        (output/'Submission').mkdir()
        (output/'Editable_SVG').mkdir()
        (output/'Preview_PNG').mkdir()
        (output/'Source_Data').mkdir()
        for p in flat.glob('*.pdf'):
            dest=output/('Submission' if p.stem=='Graphical_Abstract' else 'LaTeX/figures')/p.name
            shutil.copyfile(p,dest)
        shutil.copyfile(flat/'Graphical_Abstract.png',output/'Submission/Graphical_Abstract.png')
        for p in flat.glob('*.svg'):shutil.copyfile(p,output/'Editable_SVG'/p.name)
        for p in flat.glob('*.png'):shutil.copyfile(p,output/'Preview_PNG'/p.name)
        for p in flat.glob('*.csv'):shutil.copyfile(p,output/'Source_Data'/p.name)
        shutil.copytree(flat/'audit',output/'audit')
        shutil.copyfile(flat/'Figure_Render_Receipt.json',output/'Figure_Render_Receipt.json')
    return {'publication_version':'v48','display_engine':'Figure_source/v48/build_figures.py',
            'from_plots_argument':str(plot_inputs) if plot_inputs else None,
            'from_plots_handling':'Accepted for launcher compatibility; v48 publication figures are rendered from unchanged frozen numeric inputs.',
            'scientific_analysis_rerun':False,'old_pdf_label_replacement_used':False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='New figure directory outside the package')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--from-plots',type=Path,help='Journal workflow plots; v48 display is rebuilt from frozen data')
    modes.add_argument('--check-only',action='store_true',help='Verify existing publication files against v48 pixels')
    parser.add_argument('--workers',type=int,choices=range(1,5),default=3)
    args=parser.parse_args();output=args.output.resolve()
    report={'publication_version':'v48','mode':'check-only'}
    if not args.check_only:
        if output.exists() or output==ROOT or ROOT in output.parents:parser.error('Use a new output directory outside the package.')
        report=render(output,args.from_plots.resolve() if args.from_plots else None,args.workers)
    checked=verify_figures(output)
    report.update(status='PASS',verified_publication_files=len(checked),pixels=checked)
    if not args.check_only:(output/'Publication_Figures_v48.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verified {len(checked)} v48 publication figures and formats.')

if __name__=='__main__':main()
