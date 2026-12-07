"""Export one traceable disposition for every unadmitted candidate in the 402 screen."""
from pathlib import Path
import json, re
import pandas as pd
F=Path(__file__).resolve().parent; P=F.parent/'JHM_CEJ_DB_expansion'
w=pd.read_csv(P/'screening_review.csv')
w=w[w.status.eq('new_parent_candidate') & ~w.review_outcome.eq('included_verified_additions')].copy()
add=pd.read_csv(F/'verified_additions.csv').set_index('wang_id')
spec={}
def mark(ids,why,access,note):
 for i in ids:
  if i in spec:raise ValueError(i)
  spec[i]=(why,access,note)
mark([13],'pH_or_state','original numerical result','BCA study reports 4.8e5 at pH 2 and 6.0e5 at pH 8. The compiled mean 5.4e5 combines conditions; no isolated neutral-state rate established here.')
mark([18],'missing_point','primary paper and author thesis searched','Cyclohexene-specific point 2.2e6 could not be localized in the cited Peter and von Gunten experimental results. Confirm original provenance.')
mark([27],'identity','structure and historical parent ledger','Correct P-C vinylphosphonate parent already occurs in historical DB. Wang P-O-vinyl structure creates a spurious new parent.')
mark([36,38,39,41,65],'pH_or_state','original Table 1','Zoumpouli et al. measure buffered pH 7 rates. Separate species constants or a verified single-state approximation for these ionizable compounds have not been established.')
mark([42],'bound','original results Table 4.1, experimental ozone column','Hexachlorobutadiene <0.1; no appreciable degradation. The compiled 0.1 is the limit.')
mark([50,51,52,53],'pH_or_state','original abstract and compiled condition rows','Limonene SOA acids were reacted at acidic/basic pH. Exact structure-state correspondence at each pH remains unresolved; limonic acid has two carboxyls.')
mark([82],'method','original abstract, aqueous kinetic model','9.9e6 is the aqueous coefficient inferred by a gas-to-liquid uptake resistance model. Held separately from direct liquid-phase kinetic assays and aqueous pH-series fits.')
mark([86],'bound','original abstract, stopped-flow series','Tetramethylethene >1e6. The compiled point loses the strict lower-bound sign.')
mark([120,123],'pH_or_state','original species-series abstract, Ling et al.','Monoprotonated macrostate; a unique microscopic structure-specific coefficient was not demonstrated.')
mark([132],'identity','original amino-acid table, released structure','Arginine is named but SMILES lacks the guanidino group. Arginine already exists in the historical DB.')
mark([141],'conflict','two cited primary publication records; input source sheet','Wang sources list 9.3e4 and 2.4e5 for neutral ethylamine by different methods; mixed arithmetic average 1.67e5 does not identify a single measured value. Kept pending reconciliation.')
mark([142],'pH_or_state','original Tables I-II, pH-series model','Doubly deprotonated glutamate structure requires side-chain and alpha-ammonium assignment. The single-site apparent pH fit alone does not independently resolve both.')
mark([149,150],'pH_or_state','original Table III and its pKa footnotes','Pryor et al. fitted free-amine coefficients using the pKa of methionine for the oxidized derivatives. An independently verified pKa and correspondence with the encoded amino-acid form were unavailable.')
mark([159,168,460],'pH_or_state','Lim et al. original abstract','Original labels are apparent rates at pH 7. The compilation assigns them directly to a single neutral structure.')
mark([165,411],'pH_or_state','original beta-blocker kinetics study','The same rounded value is assigned to neutral and cationic propranolol in the compilation. Separate estimates for both specified states were not verified.')
mark([176],'pH_or_state','original paper abstract; input structure','EDTA(-3) can carry site-specific protonation. No original assignment linking the rate to the supplied COOH/tertiary-amine drawing was verified.')
mark([177],'pending_primary','original citation and secondary re-tabulation','Secondary re-tabulation gives methyldichloramine <0.01. Original numerical table is still needed; a point at 0.01 is unsupported.')
mark([195],'identity','Pryor original table and input SMILES','Named glutamic acid (+1) but supplied SMILES has two carboxylates and one ammonium, net -1. No validated cationic point.')
mark([200],'missing_point','Pryor original Table III and fitted coefficients','A resolved point of 0.01 for the protonated propylamine intercept was not established; do not equate an unresolved low intercept to a measured rate.')
mark([208],'pH_or_state','both primary papers; cyclophosphamide abstract / oxidation methods','Direct ozone in buffered ultrapure water at pH 8.10 is 3.3 +/- 0.2; natural water gives 2.9 +/- 0.3. The 2.64 pooled label and a species-resolved neutral rate are not established.')
mark([216,217],'missing_point','Huber et al., original paper abstract','A separately measured 0.8 point for this contrast agent was not found in the cited original; do not transfer the iopromide limit to another compound.')
mark([218],'bound','Huber et al., original abstract','Iopromide is reported as <0.8, not a point.')
mark([223,228,229],'pH_or_state','Pryor et al. Tables II-III, Fig. 4','Histidine / acetylhistidine ring and side-chain equilibria are discussed. Mapping the fitted coefficients to these exact protomers and tautomers was not resolved.')
mark([266],'pH_or_state','Onstad et al., original abstract','High-pH coefficient approximately 2.5e6. The particular uracil protomer and un-ionized sulfate shown in the candidate are not individually established.')
mark([267],'pH_or_state','original abstract, substrate list','3.7e3 is described among neutral compounds, whereas the supplied graph is anionic. The charge convention for the heterocycle versus the carboxyl group needs the original pH-specific assignment.')
mark([299,301],'pH_or_state','Acero et al., Methods and experimental ozone column, 20 C','DEA 0.18 and DIA 3.1 measured at pH 2 with radical scavenger. The publication table alone does not identify neutral-species constants for these ionizable triazines.')
mark([300],'bound','Acero et al., experimental ozone table and Results','DEDIA <0.1 at 20 C; the compiled 0.1 is an upper limit.')
mark([371,372],'bound','Chen et al., original Table 2','Dinitrotoluene <14, not a point.')
mark([379],'bound','primary abstract','Methotrexate reported as >3.6e3, not a measured 1e4 neutral-species rate.')
mark([381],'missing_point','Legube et al. Part I, primary abstract','Cited work describes naphthalene ozonation. A 1-methylnaphthalene-specific numerical measurement was not confirmed.')
mark([405],'identity','primary beta-blocker paper; structure record','Supplied structure is a sulfonate ester bearing an extra nitrogen heterocycle, not the named naphthalenesulfonic acid.')
mark([432],'conflict','Pryor et al., original Table III','Fitted methionine sulfoxide intercept 94 +/- 215 spans zero. No resolved positive species constant.')
mark([439],'identity','structure and original reference record','Named butyrate; supplied graph O=C([O-])CCCO is a hydroxybutyrate. A separate parent identification and uncensored source row are required.')
mark([449,455],'pH_or_state','original abstract and secondary re-tabulation','Carbonyl hydration in water and the measured rate assigned to the unhydrated drawing were not resolved from original data.')
mark([450],'missing_point','Reisz et al., original abstract; independently re-cited at 20 C','Activation energy and pre-exponential factor verified. The 20 C point of 46 is re-cited by later authors; the original individual measurement was not accessible. No Arrhenius reconstruction used.')
mark([452],'pH_or_state','original abstract and secondary re-tabulation','Supplied monoanion of a dicarboxylic acid; secondary entry says glutarate ion. Exact degree of deprotonation and primary point need confirmation.')
mark([454],'identity','structure and original reference record','Wang glyoxylate(-2) SMILES encodes a five-carbon glutarate dianion. The cited acid and the supplied parent differ.')
mark([465],'conflict','Pryor et al., original Table III','Pivalate is reported only approximately, near 0.002 from two pH levels. No robust exact point was admitted.')
mark([466],'bound','Pryor et al., original Table III','Pivalic acid <0.001; the exact number in Wang removes the inequality.')
mark([475],'conflict','Pryor et al., Table IV; Wang source rows 520–521','Pryor reports sucrose 0.5 +/- 0.1 at pH 2.1; Wang transcribes 0.05 for that study and 0.01 for the other. The second primary row was unavailable; no pooled or preferred value.')
bound_suspects={14:'<0.04',31:'<0.02',357:'<3000',368:'much less than 3',375:'<0.9',384:'<0.05',388:'<0.06',433:'<3e-5',434:'<=3e-5',436:'<=0.02',440:'<=0.006',441:'<0.005',442:'<=0.1',444:'<=0.1',453:'<0.008',457:'<4',462:'<=0.8',463:'<=0.04',471:'<0.0004',474:'<3'}
for i,k in bound_suspects.items():mark([i],'pending_primary','primary publication record/abstract; secondary re-tabulation',f'Later tabulation (von Sonntag and von Gunten, chapters 6, 7 or 10) gives {k}. No original numerical table to validate an uncensored point.')
records=[]
for r in w.itertuples():
 i=r.wang_id; label='held'; primary=str(r.source_dois).split('Get rights')[0].strip()
 if i in add.index:
  z=add.loc[i]; reason='accepted'; access='original numerical result and independent structure identity'; note=z.source_locator+'. '+z.selection_note; label='included';doi=z.kinetic_doi
 else:
  doi=primary
  if i in spec:reason,access,note=spec[i]
  else:
   if not any(x in primary for x in ['90098-2','90099-4','90155-J']):raise ValueError(('Unreviewed',i,primary))
   reason='pending_primary';access='original publication record/abstract; individual original table unavailable'
   note=f'An uncensored primary measurement with conditions and structure could not be verified for {r.species.strip()}. Obtain the original compound-level table and its footnotes before admission.'
  z=None
 records.append(dict(wang_id=i,species_as_compiled=r.species,smiles_as_compiled=r.smiles,k_as_compiled=r.kabs,
  decision=label,reason_class=reason,evidence_checked=access,row_assessment=note,cited_dois=r.source_dois,reviewed_dois=doi,
  original_url=' | '.join('https://doi.org/'+d.strip() for d in doi.split('|')),source_sheet_rows=r.included_source_rows,
  verified_compound=z.compound if z is not None else '',verified_smiles=z.smiles if z is not None else '',accepted_k=z.k_M_inv_s_inv if z is not None else None))
a=pd.DataFrame(records);assert len(a)==111 and a.wang_id.is_unique and set(a.query("decision=='included'").wang_id)==set(add.index)
a.to_csv(F/'candidate_review_111.csv',index=False,encoding='utf-8-sig')
print(a.reason_class.value_counts())

