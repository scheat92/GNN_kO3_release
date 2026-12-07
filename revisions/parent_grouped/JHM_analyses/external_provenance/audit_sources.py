"""Reconcile frozen rows with source ledgers. Do not change kinetic training targets."""
import argparse,collections,csv,hashlib,itertools,json,math,re,unicodedata
from pathlib import Path
import openpyxl
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize as std
RDLogger.DisableLog('rdApp.warning')
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def key(s):return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKD',str(s).lower().replace('α','alpha').replace('β','beta')))
def same(a,b,tol=2e-6):
 try:return abs(math.log10(float(a)/float(b)))<=tol
 except:return False
def join(x):return ' | '.join(dict.fromkeys(str(y) for y in x if y not in ('',None)))
def sheet(sh):return list(sh.values)
def ident(s):return Chem.MolToInchiKey(Chem.MolFromSmiles(s))
def main(f,p):
 x=f.parent/'JHM_CEJ_DB_expansion';base=f.parent/'JHM_CEJ_species_recovery';refs=json.loads((p/'ref_cache.json').read_text(encoding='utf8'))
 source=sheet(openpyxl.load_workbook(p/'source_v10.xlsx',read_only=True,data_only=True).worksheets[0]);raw=read(f/'results/curation_ledger.csv');db=read(f/'final_DB.csv');manifest={r['record_id']:r for r in read(f/'results/split_manifest.csv')};cross={int(r['row_id']):r for r in read(base/'results/measurement_crosswalk.csv')};additional={r['record_id']:r for path in [x/'verified_additions.csv',f/'verified_additions.csv'] for r in read(path)}
 recovered={r['row_id']:r for r in read(base/'code/data/recovered_species.csv')};end={r['row_id']:r for r in read(base/'code/data/endpoint_audit_v2.csv')};wang=read(x/'wang477_crosswalk.csv');wraw=sheet(openpyxl.load_workbook(x/'wang_source.xlsx',read_only=True,data_only=True).worksheets[0])
 zhong=sheet(openpyxl.load_workbook(next(p.glob('zhong*001.xlsx')),read_only=True,data_only=True)['O3_data'])
 z=[]; evidence=[];audit=[]
 for i,r in enumerate(zhong[1:],2):
  try:z.append((i,ident(r[4]),10**float(r[2]),r[6],r[3]))
  except:pass
 lee=[];page=table=None
 for l in (p/'lee.txt').read_text(encoding='utf8').splitlines():
  if l.startswith('PAGE '):page=int(l.split()[1]);continue
  mt=re.match(r'Table (S[1-5])\.',l)
  if mt:table=mt[1]
  if not (page and table and 20<=page<=62):continue
  name=re.match(r'^(.+?)\*?\s+(?=[~<>≤≥]?\s*-?\d)',l.strip())
  if not name:continue
  for mt in re.finditer(r'(?<![\d.])([0-9]+(?:\.\d+)?)\s*(?:[×x]\s*10([−‒–\-]?\d+))?\s*\((\d{1,3})\)',l):
   val=float(mt[1])*10**int((mt[2] or '0').replace('−','-').replace('‒','-').replace('–','-'));lee.append((key(name[1]),val,mt[3],page,table))
 labels={};ledger_refs={int(re.match(r'\[(\d+)\]',r[20])[1]):r[20] for r in source[1:] if re.match(r'\[(\d+)\]',str(r[20]))}
 overrides={'48':'10.1016/0043-1354(83)90098-2','68':'10.1039/a909668j','78':'10.1021/es0625327','106':'10.1016/0043-1354(83)90270-1'}
 for row in db:
  id=row['record_id'];k=float(row['k_M_inv_s_inv']);n=row['compound'];ik=row['species_inchikey'];assert ident(row['smiles'])==ik
  data={};extra='';priority=[];flags=[];sources=[]
  def add(rank,src,doi,loc,remark=''):
   priority.append(rank);sources.append((rank,doi,loc));evidence.append(dict(record_id=id,evidence_level=rank,source=src,doi=doi,locator=loc,detail=remark))
  r=None
  if id.startswith('release-'):
   idx=int(id.split('-')[1]);cr=cross[idx];sr=int(cr['source_excel_row']);r=source[sr-1];assert cr['source_record']==str(r[2]) and same(cr['ledger_k_M_inv_s_inv'],r[8]);nums=[int(a) for a in re.findall(r'\d+',str(r[10]))];tag=str(r[0]);data=dict(upstream=tag,upstream_id=r[2],source_row=sr,source_state=r[4],raw_name=r[3],raw_k=r[8],raw_pH=r[9],raw_refs=r[10],raw_pKa=r[11],edited=raw[idx]['reason'])
   for num in nums:
    ref=refs.get(str(num),{});status=ref.get('match','missing ledger entry')
    if status in ['DOI not registered (404)','missing ledger entry','no secure title match','metadata unavailable','structure database']:flags.append(f'[{num}] {status}')
    if num in [3,99,102] or (ref.get('title') and not re.search(r'ozon|oxidation|aqueous|water treatment',ref['title'],re.I)):flags.append(f'[{num}] verify kinetic relevance')
    add('D','author ledger',ref.get('doi',''),f'v10 K{sr} [{num}]',ledger_refs.get(num,'Bibliography entry absent')+' / '+status)
   if not nums:flags.append('kinetic-reference cell blank')
   rawid=str(idx)
   if rawid in recovered:
    v=recovered[rawid];add('A','species recovery',v['source_doi'],v['source_locator'],v['endpoint'])
   if rawid in end and end[rawid]['decision']!='exclude':
    v=end[rawid];add('A','endpoint review',v['source_doi'],v['locator'],v['reason'])
   aliases={key(n),key(r[3]),key(str(r[3])+' ion'),key(str(r[3])+' '+str(r[4] or ''))}
   if key(n)=='indigotrisulfonate':aliases.add('indigotrisulfonicacid')
   if tag in ('MLee','Lee'): 
    for nn,val,refno,pg,tb in lee:
     if nn in aliases and same(k,val):
      dr=overrides.get(refno,refs.get('Lee'+refno,{}).get('doi',''))
      add('B','Lee 2015 SI',dr,f'{tb}, PDF p.{pg}, ref. ({refno})',f'Compound name and reported k={val:g}; dataset DOI 10.1021/acs.est.5b00902')
   if n.lower() in ['1,4-dimethoxybenzene','1,3,5-trimethoxybenzene','indigotrisulfonate']:
    add('A','Muñoz & von Sonntag 2000','10.1039/a909668j','Table 1 and abstract',f'Direct original-paper confirmation of k={k:g}; original reference [11] points to a different article.')
   if key(n)=='2propanol' and same(k,1.9):add('B','Reisz et al.; comparator in introduction',overrides['48'],'Reaction of 2-propanol with ozone in aqueous media, introduction, pH 2–6','1.9 ± 0.2; explicit attribution to Hoigné & Bader 1983.')
   if key(r[3])=='sorbicacid' and (same(k,math.sqrt(9.6e5*2e6)) or same(k,math.sqrt(3.2e5*4.4e5))):
    add('C','reconstructed geometric mean','10.1021/es0625327 | 10.1021/acs.est.4c07119','Onstad 2007; Wang SI Tables S4/S5 (PDF pp. 28–29 and literature compilation)',('sqrt(960000 × 2000000); pH 8 and 7' if int(row['formal_charge'])==-1 else 'sqrt(320000 × 440000); pH 3 and 2.3')+'; matches released target. Original aggregation procedure unrecorded.')
    flags.append('mixed-condition geometric mean; not a single measured intrinsic rate')
  else:
   a=additional[id]; tag='Wang 2026';data=dict(upstream=tag,upstream_id='Wang477-'+a['wang_id'],source_row='',source_state=a['endpoint'],raw_name=a['compound'],raw_k=a['wang_k'],raw_pH=a['selected_pH'],raw_refs='',raw_pKa='',edited=a['selection_note'])
   add('A','source-verified addition',a['kinetic_doi'],a['source_locator'],a['selection_note'])
  for i,keyz,zk,doi,ph in z:
   if keyz==ik and same(k,zk,.000001):
    add('B','Zhong SI, O3_data',str(doi or '').replace('https://','').replace('http://','').replace('doi.org/',''),f'O3_data Excel row {i}',f'Full species InChIKey and log k match; pH {ph}; dataset DOI 10.1021/acs.est.1c04883')
  wc=[]
  for w in wang:
   if w['species_inchikey']!=ik:continue
   wc.append(w['wang_id'])
   for zi in re.findall(r'\d+',w['included_source_rows']):
    j=int(zi); wr=wraw[j-1]
    if same(k,wr[1]):
     ref=str(wr[6] or '').split('Get rights')[0].strip();add('B','Wang 2026 crosswalk',ref,f'Source data row {j}; Dataset information row {w["dataset_sheet_row"]}',f'Same species and source-row k; pH {wr[3]}; T {wr[4]}; {wr[5]}. Dataset DOI 10.1016/j.watres.2026.127073')
  if wc and not any(z[2].startswith('Source data row') for z in sources):flags.append('same species in Wang 477; numeric source-row match absent')
  if key(n)=='nitrobenzene':flags.append('Lee SI 0.09 versus Wang 477 1.2; held target = 0.09')
  for item in read(p/'manual_evidence.csv'):
   if key(n)==key(item['name']) and same(k,item['rate']):
    add(item['grade'],'primary paper',item['doi'],item['locator'],item['detail'])
    if item['grade']=='X' or 'conflict' in item['locator'] or 'lacks' in item['locator']:flags.append(item['detail']+' '+item['locator'])
  if id in ('release-398','release-32'):flags.append('same exact molecular species; Mixed3 includes a reference to Wang 2025; shared measurement contribution possible, aggregate weights unavailable')
  best='X' if 'X' in priority else min(priority or ['E']); bestdoi=join(a[1] for a in sources if a[0]==best)
  audit.append(dict(record_id=id,compound=n,evidence_level=best,**data,final_k=k,logk=float(row['logk']),parent_id=row['parent_id'],species_inchikey=ik,formal_charge=int(row['formal_charge']),fold=int(manifest[id]['outer_fold']),smiles=row['smiles'],best_doi=bestdoi,locator=join(a[2] for a in sources if a[0]==best),flags=join(flags),Wang477_ids=join(wc)))
 assert len(audit)==413 and len({a['record_id'] for a in audit})==413
 groups=collections.defaultdict(list);coll=collections.defaultdict(list)
 for a in audit:
  m=Chem.MolFromSmiles(a['smiles']);tt=Chem.MolToSmiles(std.TautomerEnumerator().Canonicalize(m));can=Chem.MolToSmiles(m);formula=rdMolDescriptors.CalcMolFormula(m)
  for ty,val in [('parent',a['parent_id']),('full_InChIKey',a['species_inchikey']),('canonical_isomeric_SMILES',can),('canonical_tautomer',tt),('isomer_formula_rate',formula+' / '+format(a['logk'],'.6f'))]:groups[ty,val].append(a)
 dups=[];dpairs=[]
 for (ty,val),g in groups.items():
  if len(g)<2:continue
  dups.append(dict(comparison=ty,key=val,count=len(g),distinct_full_keys=len({i['species_inchikey'] for i in g}),distinct_rates=len({round(i['logk'],7) for i in g}),folds=join(i['fold'] for i in g),records=join(i['record_id'] for i in g),compounds=join(i['compound'] for i in g),rates=join(format(i['final_k'],'.8g') for i in g),interpretation={'parent':'Grouped in one fold; related states or stereoisomers','full_InChIKey':'Inspect protonation/tautomer and repeated endpoint','canonical_isomeric_SMILES':'Identical graph; verify repeated measurement','canonical_tautomer':'Potential tautomer/charge representation overlap','isomer_formula_rate':'Review only; constitutional or stereoisomers can share a rate'}[ty]))
  if ty=='parent':assert len({i['fold'] for i in g})==1
 registry=[dict(reference_id=i,original_citation=ledger_refs.get(i,''),**{k:refs.get(str(i),{}).get(k,'') for k in ('doi','title','match','candidate')},records=join(a['record_id'] for a in audit if i in [int(q) for q in re.findall(r'\d+',str(a['raw_refs']))])) for i in range(1,104)]
 for r in raw:
  cr=cross[int(r['row_id'])];r.update(source_row=cr['source_excel_row'],source_label=cr['source_label'],source_record=cr['source_record'],refs=cr['original_kinetic_reference_ids'])
 for nm,items in [('training_audit',audit),('evidence',evidence),('duplicate_groups',dups),('references',registry),('original_432',raw)]:
  with (p/(nm+'.csv')).open('w',newline='',encoding='utf-8-sig') as file:
   wr=csv.DictWriter(file,fieldnames=items[0]);wr.writeheader();wr.writerows(items)
 print('evidence',collections.Counter(a['evidence_level'] for a in audit),'dups',collections.Counter(x['comparison'] for x in dups),'explicit',len(evidence))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('model_dir',type=Path);parser.add_argument('source_dir',type=Path);args=parser.parse_args();main(args.model_dir,args.source_dir)

