402건 증보 DB
============

기존 389개 관측값, 313개 모체를 기준으로 원 실험과 구조를 대조한 13개 관측값, 11개 모체를 추가했다. 분석 DB는 총 402건, 324개 모체다. 402건의 모델 성능은 이 작업에서 추정하지 않았다.

ozone_DB_402.csv의 record_id가 release-로 시작하는 행은 기존 389건이며 원본 432건의 0부터 시작하는 ID를 보존한다. 원래 실험 인용번호와 자료 매핑은 original_*.csv에서 확인한다. 추가 행 W26-의 숫자는 Wang의 Dataset information 시트에 있는 화학종 번호다. logk는 k(M⁻¹ s⁻¹)의 상용로그다. Wang의 모체 ID 및 학습·시험 구분은 분할에 사용하지 않았다.

verified_additions.csv에는 새 화학종별 SMILES, 속도상수, 원 논문 DOI와 근거 위치, 확인한 실험 조건, 모체 PubChem CID가 있다. Wang의 조건과 실제 채택한 조건은 별도 열로 구분했다. pH 또는 온도 공란은 확인한 값이 없다는 뜻이다. 두 항생제의 속도상수는 원 연구가 pH 의존성에서 구한 양이온형 및 음이온형 값이다. 전하 0인 중간 상태는 미세 화학종 간 구분 문제가 남아 이번 증보본에서 보류했다. Norfloxacin (+1)은 COOH와 piperazinium으로 배정했다. 온도 자료가 있는 isoprene, methacrolein 및 methyl vinyl ketone은 동일 연구의 25 °C 측정값을 사용했다. 중성 furan 알코올 및 냄새물질에는 측정 pH를 표시했다. Geosmin과 2-MIB의 입력은 PubChem 표준 입체 구조이며 원 실험 표준물질의 광학 순도까지 확인된 것은 아니다.

screening_review.csv는 477행 전체의 구조 중복 검사와 후속 검토 기록이다. 자동 분류는 공개 SMILES를 대상으로 한다. 이름·전하 오류로 인해 자동 분류가 바뀌는 사례는 review_outcome 및 review_detail 열이 우선한다. 124행(105개 모체)은 원본 432건에 없는 구조로 1차 검색됐으며 전부 채택 가능하다는 의미가 아니다. 동일 표준 InChIKey는 호변이성질체 등의 표준화 효과를 포함할 수 있다. 13개의 신규 화학종은 모델 성능을 보지 않고 원문·구조 확인이 가능한 일부 연구에서 선정했다. 기존 외부 검증 7개 모체 및 기존 432건 모체와 추가분 사이의 교집합은 0이다.

wang_source.xlsx 원본은 아래 커밋에서 받았다. Source data 시트의 included 행 505개 및 excluded 행 17개와 최종 Dataset information 시트의 477개 화학종 행은 구분해야 한다. 포함 표시가 붙은 시트 행을 종명으로 연결할 수 없는 3-buten-2-ol은 따로 표시했다.
https://github.com/ML-oxi/ML-O3-reaction-kinetics/tree/ef5acf20b45de7ad6c132970cc858db14e30ee0f
SHA256 d8898ef4d14c8aae9b588bca69740eb410f9260d4549eeaaeedd5176e95556ae

모델 입력용 추가 파일은 added_features/ 아래에 있다. 각 SDF의 원자 순서에 대응하는 GFN2-xTB HOMO와 Fukui 값 및 좌표는 quantum.json, 재계산 오차는 replay.csv에 있다. 기존 MolecularPredic 환경과 JHM_CEJ_species_recovery가 있는 프로젝트 폴더에서 screen_wang.py, build_pilot.py, prepare_features.py <xtb 6.7.1 실행파일>을 사용한다. prepare_features.py는 기존 code/revision/external_ph.py의 분자 구조 및 계산 절차를 사용한다. 
