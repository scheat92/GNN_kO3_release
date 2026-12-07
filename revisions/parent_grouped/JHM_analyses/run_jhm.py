"""Reproduce the frozen model, external analysis and publication figures."""
import argparse,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;F=H.parent/'JHM_CEJ_final_DB';X=H/'external_provenance'
def run(script,*args):
 subprocess.run([sys.executable,str(script),*map(str,args)],cwd=script.parent,check=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=['verify','figures','external','local','all']);p.add_argument('--jobs',type=int,default=5);p.add_argument('--figure-dir',type=Path,default=H/'figures');args=p.parse_args()
 if args.task in ('verify','all'):run(F/'reproduce.py',*(['--verify-only'] if args.task=='verify' else ['--jobs',args.jobs]))
 if args.task in ('local','all'):
  for name in ['local_sites','evaluate_support','evaluate_errors']:run(H/'local_ad'/(name+'.py'),F)
  run(H/'local_ad/make_report.py')
 if args.task in ('external','all','verify'):
  run(X/'predict_external.py',F,X)
  run(X/'extension_ad.py',F,H/'local_ad',X)
  run(X/'verify_extension.py',F,X)
 if args.task in ('figures','all'):
  run(H/'make_figures.py',F,args.figure_dir.resolve());run(X/'plot_external.py',X,args.figure_dir.resolve())
if __name__=='__main__':main()

