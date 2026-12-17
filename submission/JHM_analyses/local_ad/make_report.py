# -*- coding: utf-8 -*-
"""Build a standalone Korean analysis report from the generated audit tables."""
from pathlib import Path
import base64
import html
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
ext=pd.read_csv(H/'external_25.csv',dtype={'condition':str})
summary=pd.read_csv(H/'flag_performance.csv')
disc=pd.read_csv(H/'discrimination.csv').query('error_factor==100').set_index('method')
colors=['#697a8d','#138077','#3668a2','#b26332']
fig,axes=plt.subplots(1,2,figsize=(9.6,3.7),layout='constrained',gridspec_kw={'width_ratios':[1,1.08]})
ax=axes[0]
keys=['parent','old_joint','q3','whole_site3']
labels=['Whole parent','Existing joint score','Fukui-centered','All sites in one analog']
for y,(key,label,color) in enumerate(zip(keys,labels,colors)):
    r=disc.loc[key]
    ax.errorbar(r.auc,y,xerr=[[r.auc-r.auc_lo],[r.auc_hi-r.auc]],fmt='o',color=color,capsize=3,lw=1.8)
ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.axvline(.5,color='#81909b',ls='--',lw=1)
ax.set(xlim=(.39,.82),xlabel='ROC AUC (parent-cluster 95% interval)',title='Held-out discrimination')
ax=axes[1];labels=['Existing','Fukui-centered','Either rule','All sites in\none analog']
fs=['legacy_flag','q3_flag10','legacy_plus_local','whole_site3_flag10']
d=summary.query("unit=='OOF species' and error_factor==100").set_index('flag').loc[fs]
y=np.arange(4)
ax.barh(y,d.detected,color='#176d66',label='Error >100-fold')
ax.barh(y,d.false_positives,left=d.detected,color='#d7e0e7',label='Error ≤100-fold')
for j,(_,r) in enumerate(d.iterrows()):
    ax.text(r.flagged+2,j,str(int(r.detected))+' / '+str(int(r.flagged)),va='center',fontsize=9)
ax.set_yticks(y,labels);ax.set_xlim(0,193);ax.invert_yaxis();ax.set(xlabel='Flagged records (of 413)',title='Composition of warning sets')
ax.legend(fontsize=8,loc='upper right')
for ax in axes:
    ax.grid(axis='x',color='#b8c3c7',alpha=.3);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
fig.savefig(H/'heldout_AD.png',dpi=220,bbox_inches='tight')
plt.close(fig)
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(c))+'</th>' for c in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def grouped(flag):
    a=summary.query("unit=='OOF species' and error_factor==100").set_index('flag').loc[flag]
    e=summary.query("unit=='external condition' and error_factor==100").set_index('flag').loc[flag]
    return [f'{a.flagged:.0f}/413',f'{a.detected:.0f}/48',f'{a.precision:.1%}',f'{a.mae_flagged:.2f} / {a.mae_unflagged:.2f}',f'{e.flagged:.0f}/25',f'{e.detected:.0f}/4']
names=['기존 모체 + 설명변수','국소 f⁻ 중심','기존 또는 국소','같은 분자 내 모든 부위']
perf=table(['경고 기준','내부 경고','내부 탐지','경고 중 큰 오차','MAE 경고 / 통과¹','외부 경고','외부 탐지'],[[n]+grouped(k) for n,k in zip(names,fs)])
extlist=table(['연구','화합물','조건²','관측 k','예측 k','예측/관측','국소³','동시 지지³','기여종 동시 지지³'],
    [[r.study,r.compound,r.condition,format(r.observed,'.4g'),format(r.predicted,'.4g'),f'{r.ratio:.2f}',
        int(r.q3_flag10_folds),int(r.whole_site3_flag10_folds),int(r.contributor_whole_site3_folds)] for r in ext.itertuples()])
auc_table=table(['점수','ROC AUC','모체 부트스트랩 95% 구간','평균 정밀도(AP)'],[[n,f'{disc.loc[k].auc:.3f}',f'{disc.loc[k].auc_lo:.3f}–{disc.loc[k].auc_hi:.3f}',f'{disc.loc[k].ap:.3f}'] for n,k in [
 ('표준화 모체 전체, 최근접','parent'),('전하 보존 화학종 전체, 최근접','species'),('기존 구조·설명변수 지지 백분위의 최솟값','old_joint'),('국소 f⁻ 중심, 반경 2','q2'),('국소 f⁻ 중심, 반경 3 (주 분석)','q3'),('국소 f⁻ 중심, 반경 4','q4'),('국소 f⁻ 중심, 최근접 1개','q3top1'),('부위 유형별 다른 근접 모체 허용','chem3'),('같은 분자 내 모든 부위','whole_site3'),('원자 유형별 백분위 보정','class_q3')]])
image=base64.b64encode((H/'heldout_AD.png').read_bytes()).decode()
parts=['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>오존 반응속도 모델의 반응부위 적용영역</title><style>
*{box-sizing:border-box}body{font:16px/1.65 "Malgun Gothic","Apple SD Gothic Neo",sans-serif;color:#172a35;background:#f2f5f6;margin:0}main{max-width:1120px;margin:28px auto;padding:40px 48px;background:white;border:1px solid #d8e0e4}h1{font-size:30px;line-height:1.3;margin:0 0 12px}h2{font-size:21px;color:#16575b;border-top:1px solid #d8e3e5;padding-top:20px;margin-top:32px}p{max-width:88ch}th,td{text-align:left;border-bottom:1px solid #dee6e8;padding:6px 9px;white-space:nowrap}th{background:#edf4f4;font-size:.91em}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.90em}.scroll{overflow-x:auto}img{max-width:100%;height:auto}.note{font-size:.9em;color:#4b626c}details{margin:14px 0}a{color:#075a65}@media(max-width:700px){main{margin:0;padding:20px}h1{font-size:23px}}@media print{body,main{background:white;border:0;padding:0;margin:0}.scroll{overflow:visible}th,td{white-space:normal}h2{break-after:avoid}tr{break-inside:avoid}}
</style><main><h1>오존 반응속도 모델의 반응부위 적용영역</h1>
<p>413건·335모체의 고정된 5개 모체분할에서, 국소 화학구조가 속도 예측의 큰 오차를 식별하는지 평가했다. 교정 full GINE의 기존 예측을 사용했다. 주모델의 평균 시험 폴드 R²는 0.692이다.</p>
<h2>큰 오차의 탐지</h2><p>큰 오차는 |log₁₀(예측 k / 관측 k)| &gt; 2로 정의했다. 내부 48/413건, 외부 4/25조건이 해당한다. 저유사도를 기존 경고에 더하면 내부 탐지가 8건에서 15건으로 증가했다. 통과한 353건에는 여전히 큰 오차가 33건 있었다.</p>''',perf,
'''<p class="note">¹ MAE 단위는 log₁₀ k. 외부 25조건은 4개 연구·11모체·18화학종에 걸치며 같은 모체의 pH 조건을 포함한다. 외부 5개 훈련 집합 중 3개 이상에서 경고한 조건을 집계했다. 내부 OOF의 각 관측값은 해당 모체를 배제한 단일 폴드에서 평가했다.</p>''',
f'<img alt="100배 초과 오차 판별의 ROC AUC와 경고 집단 구성" src="data:image/png;base64,{image}">',
'''<h2>현재 Tanimoto의 구현</h2>
<p>RDKit Morgan 이진 비트 지문을 사용한다. 반경은 2결합(ECFP4에 해당), 길이는 2,048비트이며 입체화학 플래그는 꺼져 있다. 기본 원자 연결성 불변량과 결합 유형을 사용한다. 입력은 ChargeParent 표준화를 거친 모체의 비입체 SMILES다. 시험 모체와 각 훈련 모체 간 켜진 비트의 교집합 크기를 합집합 크기로 나눈 값 중 최댓값이 보고된다. 자기 모체는 모든 화학종과 함께 제외한다. 413개 OOF 점수와 외부 18종 × 5폴드의 점수가 배포 코드 결과와 10⁻¹² 이내에서 일치했다.</p>
<p>기존 구조 하한은 훈련 모체별 leave-one-parent-out 최근접 유사도의 5백분위(0.183–0.215)이다. 별도의 화학종 기준은 훈련 자료로 표준화한 9개 분자 설명변수 공간에서 다섯 번째로 가까운 서로 다른 모체까지의 거리이며 훈련 상한은 95백분위다. 두 기준 중 하나를 벗어나면 경고한다. 0.30, 0.50, 0.70은 기존 보고용 구간의 경계다.</p>
<h2>오시벤존과 옥토크릴렌이 달라지는 이유</h2>
<p>오시벤존 중성형과 음이온은 기존 기준에서 같은 모체로 처리되어 모두 0.375–0.400이다. 전하를 보존한 화학종 전체의 최근접 유사도도 음이온에서 0.364–0.389였다. 음이온의 최대 f⁻ 중심은 페놀레이트 산소였다. 해당 중심 주변은 폴드 0에서 트리클로산 음이온(0.556), 세 번째 모체인 2,4-디클로로페놀 음이온(0.421)과 일치했다. 세 번째 이웃 점수는 다섯 폴드 모두 0.421로, 폴드별 훈련 기준 분포의 71–76백분위였다. 이 중심만으로는 268.46배 과대예측에 경고가 발생하지 않았다.</p>
<p>반면 페놀레이트, 카보닐, 아릴 에터, 같은 유형의 f⁻ 중심을 동시에 가진 적격 훈련 화학종은 다섯 폴드 모두 0개였다. 조합이 생소하다는 증거이며 이것이 268배 오차의 원인인지는 이 자료로 확인할 수 없다. 옥토크릴렌의 최대 f⁻는 니트릴 N이었다. 제3 모체 국소 점수는 0–0.043으로 5개 폴드 모두에서 경고했다. f⁻ 최대 원자는 계산으로 정한 후보이며 실제 오존 공격 위치는 실험적으로 확인되지 않았다.</p>
<h2>검증 방법과 민감도</h2>
<p>전하를 보존한 화학종에서 원자별 응축 Fukui f⁻가 최대인 중원자를 선택했다(10⁻⁶ 이내 동률 포함). 후보 중심과 원소, 형식전하 및 방향족 여부가 같은 훈련 중심을 비교했다. 반경 3결합 안에서 중심까지 거리 d, 원자 환경의 Morgan 반경 r, 환경 식별자의 집합을 만들고 d+r≤3인 항목들로 이진 Tanimoto를 계산했다. 이 국소 지문은 2,048비트로 접지 않는다. 후보 중심이 여러 개면 가장 낮은 점수를 사용한다. 중복 화학종이 이웃 수를 부풀리지 않도록 서로 다른 훈련 모체 중 세 번째로 가까운 모체를 택했다.</p>
<p>각 훈련 모체의 모든 화학종을 이웃에서 제외하고 점수를 구한 뒤, 모체 내 최솟값의 분포에서 하위 10% 경계를 구했다(0.055–0.077). 비교 가능한 훈련 모체가 3개 미만이면 별도로 경고했다. 경계에 같은 값은 통과한다. 5% 또는 20% 경계에서도 외부 국소 경고는 옥토크릴렌 1조건이었다. 두 항목 간 유사도는 해당 두 입력만 사용하며 실제 이웃 선정 및 경계 계산에는 해당 폴드 훈련 모체만 들어간다. 외부 잔차를 이미 본 뒤 설계한 사후 진단이다.</p>
<p>구조 조합 분석에서는 최대 f⁻ 중심과 SMARTS로 검출한 모든 부위를 같은 훈련 화학종 하나에서 지지하도록 요구했다. 일치하는 각 부위의 유사도 중 최솟값으로 정한 뒤 서로 다른 모체 중 세 번째 값을 사용했다. 유형이 빠지면 0이다. 모든 폴드에서 훈련 10백분위가 0이므로 관측된 경고는 전부 ‘일치 모체 3개 미만’ 규칙에서 나왔다. 이 규칙은 구조적 조합의 희소성을 측정한다.</p>
''',auc_table,
'''<p>내부 100배 초과 오차에 대해 국소 f⁻ 점수와 모체 전체 점수의 AUC 차이는 +0.038(짝지은 95% 구간 −0.050~+0.132)이었다. 각 시험 폴드 내에서 모체 단위로 3,000회 재표집했다. 실제 경고 건수를 같게 맞추면(총 30건, 동점은 분할 가중), 국소 점수가 포착한 큰 오차는 9건, 기존 구조·설명변수 통합 순위는 6건이었다. 경고 또는 큰 오차가 한 번 이상 있었던 모체 단위로도 기존 규칙은 44개 중 6개, 기존 또는 국소는 13개를 포착했다. 폴드 재학습에 따른 불확실성은 이 구간에 포함되지 않는다.</p>
<h2>외부 25조건의 화합물별 결과</h2>''',extlist,
'''<p class="note">² 숫자는 pH별 속도, neutral/anion은 종별 속도다. k 단위는 M⁻¹ s⁻¹. ³ 수치는 5개 중 경고한 폴드 수다. 기존 기준은 전부 0이었다. ‘동시 지지’는 혼합 조건에서 중성형·음이온 중 하나라도 경고하면 표시했다. ‘기여종 동시 지지’는 pH, pKa와 동결 예측을 사용해 겉보기 속도의 10% 이상을 기여하는 종에 한정했다. 단일종 시험은 해당 종만 사용했다.</p>
<p>모든 혼합 구성종을 검사하면 엄격한 조합 기준은 외부 13/25조건을 경고하고 큰 오차 4개를 모두 포착한다. 기여종만 검사하면 8/25조건을 경고하며 두 큰 오차(오시벤존 음이온·옥토크릴렌)만 포착한다. 두 N-아세틸 조건은 각각 1/5폴드에서만 기여종이 경고했다. 파라벤 4종·12조건은 두 규칙에서 모두 통과했지만 pH 2에서는 23.90–38.19배 과대예측됐다.</p>
<h2>투고 원고에서 지지되는 해석</h2><p>국소 유사도는 훈련자료에서 유사한 반응성 중심을 가진 모체가 얼마나 있는지 보여주는 보조 진단으로 제시할 수 있다. 큰 오차 100배 기준에서 국소 스크린을 통과한 기록에도 39건의 실패가 남았다. 조합 기준의 경고군에서도 17/155건(11.0%)만 큰 오차였으며 내부 전체는 48/413건(11.6%)이었다. 외부의 네 큰 오차를 본 뒤 개발한 조합 규칙을 정확도 보장이나 독립적으로 검증된 배제 기준으로 쓰기에는 근거가 부족하다.</p>
<p class="note">기존 코드와 자료는 Code_Data_413.zip, 결과를 구성하는 입력은 split_manifest.csv, oof_predictions.csv, ad_species_fold.csv, ad_train_reference.csv, frozen_external_conditions.csv 및 화학종별 전자구조 자료다. 국소 반경·이웃 수·훈련분위수별 점수 및 증인 모체의 SMILES와 원자 번호는 동봉 CSV에서 확인할 수 있다. <a href="https://www.rdkit.org/docs/source/rdkit.Chem.rdFingerprintGenerator.html">RDKit Morgan 지문 생성기 문서</a></p></main></html>''']
(H/'AD_분석보고서.html').write_text(''.join(parts),encoding='utf8')

