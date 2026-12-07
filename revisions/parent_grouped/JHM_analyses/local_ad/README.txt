오존 반응속도 예측의 반응부위 적용영역 분석

AD_분석보고서.html을 브라우저에서 열면 계산 방법, 413건의 미학습 오차 검증, 외부 25조건, 해석을 확인할 수 있다. 그림은 HTML에 내장되어 있다.

자료 및 모형
기존 Code_Data_413.zip에 들어 있는 413건(335모체), 5개 모체 분할, 교정 full GINE의 시드 17/53 예측을 사용했다. 외부 4개 연구 25조건은 18개 화학종·11모체에 해당한다. 모형을 재훈련하거나 속도 예측을 보정하지 않았다. 원고에 제시된 AD와 비교하기 위해 수행한 후향 분석이다.

파일
external_25.csv — 외부 25조건별 관측값, 동결 예측, 예측/관측 비, 5개 중 경고한 폴드 수. ratio가 1보다 크면 과대예측이다. neutral/anion은 종별 속도, 숫자는 pH를 뜻한다.
heldout_errors.csv — 각 미학습 관측값의 모체 ID, 폴드, 실측 logk, 예측 logk, 오차, 모든 AD 점수와 판정.
support_scores.csv — OOF 413행과 외부 18종×5폴드를 합친 결과. parent·species는 전체 모체·화학종 지문이다. q2/q3/q4는 Fukui 중심 기준의 반경 2/3/4 제3모체 유사도이다. q3top1은 반경 3 최근접 1개다. chem3는 부위 유형별 다른 화학종 매칭을 허용한다. whole_site3는 한 훈련 화학종이 모든 부위를 함께 지지해야 한다. class_q3는 후보 원자 유형의 훈련 모체가 20개 이상이면 그 유형 내 순위로 보정한 민감도 분석이다.
flag_performance.csv — >10배와 >100배 오차에 대한 경고 수, 탐지, 누락, 정밀도, 재현율 및 경고/통과군 MAE. 모체 수준 수치는 해당 모체에서 어느 조건이든 경고/큰 오차가 있었는지로 집계한다. external parent에서 한 모체의 경고 조건과 큰 오차 조건이 서로 다를 수 있다.
discrimination.csv, paired_auc_differences.csv — 연속 점수 판별력과 짝지은 차이. 각 시험 폴드 안에서 모체 단위로 3,000회 재표집한 백분위 구간.
training_thresholds.csv, training_parent_reference.csv — 훈련 모체 전체를 차례로 제외하고 얻은 참조 점수와 훈련 분위수. q3_flag10은 국소 점수가 하위 10% 경계 미만이거나 양의 유사도를 갖는 적격 모체가 3개 미만일 때 참이다. 숫자 5/10/20은 훈련 백분위다. whole_site3의 모든 폴드에서 10백분위는 0으로, 관측된 경고는 적격 모체 수 부족에서 발생한다.
site_neighbors.csv, combined_site_neighbors.csv — 질의 중심 및 최근접/제2/제3 훈련 모체. 국소 점수가 양수인 이웃이 없는 경우 해당 순위에 훈련 모체가 공란이다. combined_site_neighbors.csv에는 모든 부위를 한 화학종에서 함께 지지하는 모체의 수가 있다.
equal_alert_budget.csv — 시험 폴드마다 주 국소기준과 동일한 경고 건수를 배정한 진단용 비교. 동점은 균등 부분 가중한다. 실제 배포 판정은 훈련 경계만 사용한다.
input_index.csv, site_index.csv, atom_candidates.csv, encoding.json, site_cache.npz — 보존된 화학종 구조·원자 인덱스·SMARTS·훈련 기준 재계산용 행렬. 원자 번호는 0부터 시작하며, 내부 분자는 배포 SDF 중원자 순서, 외부 분자는 제공된 SMILES를 RDKit이 읽은 중원자 순서와 일치한다.
external_conditions.csv, external_conditions_folds.csv, external_species_summary.csv — 모든 보조 규칙, 외부 조건별/폴드별/화학종별 세부 결과.
heldout_AD.png — 내부 100배 초과 오차에 대한 판별력과 경고 집단 구성.
verification.json — 실제 배포 ZIP으로 별도 임시 폴더에서 재실행한 결과와 입력 SHA-256 지문.

재현
별도 폴더에 기존 Code_Data_413.zip을 해제해 세 하위 프로젝트가 나란히 있도록 둔다. 이전 배포본의 README_EN.txt에 명시된 conda 환경과 Open Babel 데이터 경로를 사용한다. 아래 <final_DB>는 압축을 푼 JHM_CEJ_final_DB 폴더의 실제 경로다. 이 분석 패키지의 폴더에서 순서대로 실행한다.

python local_sites.py "<final_DB>"
python evaluate_support.py "<final_DB>"
python evaluate_errors.py "<final_DB>"
python make_report.py

외부 검증 자료에서 오차를 확인한 후 설계한 진단이므로 전향적 검증으로 해석할 수 없다. 지문과 훈련 경계는 속도 관측값을 사용하지 않는다. apply 단계에서는 해당 테스트 모체의 어느 화학종도 이웃이 될 수 없다. 개별 부위가 다른 훈련 분자에 각각 존재하는 것과 여러 부위가 한 훈련 화학종에 공존하는 것은 서로 다른 정보다. 혼합물 외부 경고에서 10% 기여종 민감도 분석은 동결된 예측속도와 pH·pKa로 기여율을 구한다.

전체 재현 검증
python verify_release.py "<Code_Data_413.zip 실제 경로>"

응축 f⁻ 최대 원자는 비교를 위한 계산 후보이며 실제 오존 반응부위를 측정한 값은 아니다. 기본 Morgan 반경 2/2,048비트와 국소 지문의 정의는 보고서에 나뉘어 설명되어 있다.
