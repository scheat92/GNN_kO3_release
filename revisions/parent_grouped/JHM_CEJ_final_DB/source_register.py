from pathlib import Path
import csv, json, re, urllib.request as u, urllib.parse as p
from concurrent.futures import ThreadPoolExecutor
from html import unescape
F=Path(__file__).resolve().parent
rows=list(csv.DictReader((F.parent/'JHM_CEJ_DB_expansion/screening_review.csv').open(encoding='utf-8-sig')))
ds=sorted({d.strip().split('Get rights')[0] for r in rows if r['status']=='new_parent_candidate' and r['review_outcome']!='included_verified_additions' for d in r['source_dois'].split('|')}|{'10.1021/acs.est.8b00996'})
def get(url):
 req=u.Request(url,headers={'User-Agent':'Mozilla/5.0 (scientific citation verification)'})
 with u.urlopen(req,timeout=18) as f:return json.load(f)
def fetch(d):
 a={}
 for nm,url in [('crossref','https://api.crossref.org/works/'+p.quote(d,safe='/')),('epmc','https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+p.urlencode(dict(query='DOI:"'+d+'"',resultType='core',format='json'))),('openalex','https://api.openalex.org/works/https://doi.org/'+p.quote(d,safe='/'))]:
  try:
   z=get(url)
   if nm=='crossref':
    m=z['message'];a['title']=m['title'][0];a['crossref_abstract']=m.get('abstract','')
   elif nm=='epmc':
    m=z['resultList']['result'];a['abstract']=m[0].get('abstractText','') if m else ''
   else:
    a['oa_urls']=[v['pdf_url'] or v['landing_page_url'] for v in z['locations'] if v.get('is_oa')];ai=z.get('abstract_inverted_index') or {};a['oa_abstract']=' '.join(x[1] for x in sorted((n,w) for w,ss in ai.items() for n in ss))
  except Exception as e:a[nm+'_error']=str(e)
 return d,a
with ThreadPoolExecutor(max_workers=12) as pool: docs=dict(pool.map(fetch,ds))
(F/'source_register.json').write_text(json.dumps(docs,indent=2,ensure_ascii=False),encoding='utf8')
for k,v in docs.items():print(k,v.get('title',''),v.get('oa_urls',[]),len(v.get('abstract','') or v.get('oa_abstract','') or v.get('crossref_abstract','')))

