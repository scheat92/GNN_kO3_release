"""Rebuild the paper outputs with the package's immutable split manifest and formal atom inputs."""
import argparse
from pathlib import Path
import subprocess
import sys
import hashlib
F=Path(__file__).resolve().parent
def execute(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=F,check=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--jobs',type=int,default=5)
    args=parser.parse_args()
    hashes={'final_DB.csv':'3ab947fbb974324e238bbae520ce57bdb049086ee6557d41006a47b5e7bf2f7e','results/split_manifest.csv':'6476f99f79328608748d0a23608703a0222e908b3707c0dfdd09e10c1213a012'}
    for name,h in hashes.items():
        if hashlib.sha256((F/name).read_bytes()).hexdigest()!=h:raise ValueError('Incompatible input: '+name)
    core=F.parent/'JHM_CEJ_species_recovery'
    for entry,manifest,output in [(core/'code/evaluate_parent_gine.py',core/'results/split_manifest.csv',F/'comparison_389_corrected'),(F/'run_final.py',F/'results/split_manifest.csv',F/'results')]:
        cmd=[str(entry),'--manifest',str(manifest),'--output',str(output)]
        if not args.verify_only:execute(*cmd,'--jobs',args.jobs,'--threads','1')
        execute(*cmd,'--verify-only')
    if not args.verify_only:
        for name in ['compare','paper_analysis','review_controls','nested_features','site_checks','feature_checks','frozen_panels','expanded_controls','applicability_domain','validation_checks','external_support','external_overlap']:
            execute(F/(name+'.py'))
if __name__=='__main__':main()

