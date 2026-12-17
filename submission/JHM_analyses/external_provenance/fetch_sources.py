from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,urllib.parse
p=Path(__file__).resolve().parent
def get(x):
 tag,doi=x
 try:
  rr=requests.get('https://api.figshare.com/v2/articles',params={'resource_doi':doi,'page_size':100},timeout=28).json()
  for entry in rr:
   item=requests.get(entry['url'],timeout=30).json()
   for f in item['files']:
    print(tag,f['name'],f['download_url'],flush=True);dest=p/(tag+'_'+f['name'])
    if not dest.exists():
     resp=requests.get(f['download_url'],timeout=70);resp.raise_for_status();dest.write_bytes(resp.content)
 except Exception as e:print(tag,str(e)[:250],flush=True)
with ThreadPoolExecutor(5) as pool:list(pool.map(get,[('met','10.1021/acs.est.5c08128'),('lee','10.1021/acs.est.5b00902'),('zhong','10.1021/acs.est.1c04883'),('sorb','10.1021/acs.est.4c07119')]))


