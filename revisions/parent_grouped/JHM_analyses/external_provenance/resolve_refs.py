from pathlib import Path
import re,time,requests,json,openpyxl,unicodedata
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
p=Path(__file__).parent
def norm(t):return set(re.findall('[a-z0-9]+',unicodedata.normalize('NFKD',str(t).lower())))
w=openpyxl.load_workbook(p/'source_v10.xlsx',read_only=True,data_only=True)
refs={str(m[1]):str(r[20]) for r in list(w.worksheets[0].values)[1:] if (m:=re.match(r'\[(\d+)\]',str(r[20])))}
s=(p/'lee.txt').read_text(encoding='utf8');section=s[s.rfind('(1) ',0,s.index('(48) Hoigné')):];section=re.sub(r'\bPAGE \d+\s+S\d+\b',' ',section)
for m in re.finditer(r'(?ms)^\((\d+)\)\s+(.+?)(?=^\(\d+\)\s+|\Z)',section):
 if len(m[2])<1400:refs['Lee'+m[1]]=' '.join(m[2].split())
def get(kv):
 k,src=kv;dm=re.search(r'10\.\d{4,9}/[^\s]+',src,re.I);ex=bool(dm);doi=dm[0].rstrip(' .),') if ex else ''
 if k=='99':return k,dict(match='structure database',doi='',title='PubChem',raw=src)
 for rt in range(2):
  try:
   u='https://api.crossref.org/works';req=requests.get(u+'/'+doi if ex else u,params={} if ex else {'query.bibliographic':re.sub(r'^\[\d+\] ','',src)[:450],'rows':2},timeout=22)
   if req.status_code==404 and ex:return k,dict(match='DOI not registered (404)',doi='',candidate=doi,raw=src)
   if req.status_code!=200:time.sleep(2+rt);continue
   rr=req.json()['message'];res=[rr] if ex else rr['items']
   for r in res:
    title=(r.get('title') or [''])[0];sy=str(r.get('published',{}).get('date-parts',[['']])[0][0]);au=r.get('author',[{}])[0].get('family','');t=norm(title);score=len(t&norm(src))/max(1,len(t));valid=ex or (score>=.72 and sy in src and bool(norm(au)&norm(src)))
    if valid:return k,dict(doi=r['DOI'].lower(),title=title,year=sy,match='DOI resolved' if ex else 'title, year and author',raw=src)
   return k,dict(doi='',match='no secure title match',raw=src)
  except Exception:time.sleep(1)
 return k,dict(doi='',match='metadata unavailable',candidate=doi,raw=src)
out={};t=p/'ref_cache.json'
with ThreadPoolExecutor(4) as pool:
 for k,r in pool.map(get,refs.items()):
  out[k]=r
  if len(out)%5==0:t.write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
t.write_text(json.dumps(out,ensure_ascii=False),encoding='utf8');print(len(out),Counter(v['match'] for v in out.values()))

