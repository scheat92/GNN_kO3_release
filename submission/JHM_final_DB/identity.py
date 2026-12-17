from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import quote
import json,time
from concurrent.futures import ThreadPoolExecutor
names={30:'2,5-dimethylfuran',72:'1,1,2,4,4-pentachloro-1,3-butadiene',82:'alpha-terpineol',83:'1,1,2,3-tetrachloro-1,3-butadiene',84:'1,1,4,4-tetrachloro-1,3-butadiene',103:'tamoxifen',104:'toremifene',142:'L-glutamic acid',149:'L-methionine sulfone',150:'L-methionine sulfoxide',208:'cyclophosphamide',210:'N-methylacetamide',448:'ethanol',475:'sucrose',477:'tetranitromethane',141:'ethylamine',112:'1-ethynyl-1-cyclohexanol',381:'1-methylnaphthalene',401:'3,4-dimethoxytoluene',450:'formic acid',267:'isoorotic acid',18:'cyclohexene'}
def run(it):
 i,n=it
 for step in range(3):
  try:
   url='https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/'+quote(n)+'/property/SMILES,InChIKey/JSON'
   if i==84:url='https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/37345/property/SMILES,InChIKey/JSON'
   rec=json.load(urlopen(Request(url,headers={'User-Agent':'publication-structure-check'}),timeout=12))['PropertyTable']['Properties'][0]
   return str(i),dict(name=n,**rec)
  except Exception as e:
   err=str(e);time.sleep(.8*(step+1))
 return str(i),dict(name=n,error=err)
with ThreadPoolExecutor(max_workers=4) as p:r=dict(p.map(run,names.items()))
Path(__file__).with_name('identity.json').write_text(json.dumps(r,indent=2))
for i,x in r.items():print(i,x.get('SMILES'),x.get('error',''))

