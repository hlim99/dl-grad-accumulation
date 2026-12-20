# 기울기 누적으로 32장 배치 학습 재현하기

딥러닝 기말 개인 프로젝트 · 컴퓨터공학과 202321860 임효빈

손글씨 숫자(`load_digits`) 분류 신경망에서, 한 번에 8장만 처리할 때 32장 평균 손실로 한 번 갱신하는 학습(A)을 재현할 수 있는지 실험합니다.

| 실험 | 한 번에 읽는 사진 | 가중치 갱신 시점 |
|---|---|---|
| A · 기준 | 32장 | 32장 평균 손실로 한 번 |
| B · 작은 배치 | 8장 | 8장 평균 손실로 매번 |
| C · 기울기 누적 | 8장 | 8장씩 네 번 모은 뒤 한 번 (손실 ÷ 4) |
| 영상 실험 | 4장 | 4장씩 여덟 번 모은 뒤 한 번 (손실 ÷ 8), 처음 32장만 |

## 필요한 패키지

Python 3.9 이상, `torch`(CPU 버전 가능), `scikit-learn`, `numpy`

```bash
pip install -r requirements.txt
```

## 실행 방법 (저장소 폴더에서)

```bash
python train_abc.py      # A·B·C 5에포크 → 결과표, results/abc_results.json
python exp_4images.py    # 4장 조건, 처음 32장 → 갱신 횟수, A 대비 최대 차이
python verify_extra.py   # 보고서의 추가 수치(표 3, float64 비교 등)
```

실행 환경 기록:

```bash
python -c "import sys, torch, sklearn, numpy; print(sys.version, torch.__version__, sklearn.__version__, numpy.__version__)"
```

## 파일 구성

| 파일 | 내용 |
|---|---|
| `common.py` | 데이터 분할, 모델, 초기 가중치, 테스트 평가 |
| `train_abc.py` | A·B·C 학습 루프, 첫 32장 후 W 비교, `optimizer.step()` 횟수 |
| `report.py` | 결과표 출력과 저장 |
| `exp_4images.py` | 4장 조건 실험 (`MICRO_BATCH = 4`, `ACCUM_STEPS = 8`) |
| `verify_extra.py` | 추가 수치 재계산 |
| `init_weights.pt` | 공통 초기 가중치. 없으면 첫 실행 때 `torch.manual_seed(42)`로 생성 |

## 설정 요약

- 픽셀 ÷ 16, 64차원 / `train_size=1280, stratify=y, random_state=42` → 테스트 517장
- `Linear(64,32) → ReLU → Linear(32,10)`, 평균 교차 엔트로피, `SGD(lr=0.1, momentum=0)`, 5에포크
- 같은 초기 가중치, 분할 직후 순서 고정(섞지 않음), CPU 스레드 1개

## 실행 결과

작성 환경(Linux, Python 3.13, torch 2.16 CPU, scikit-learn 1.9.1)에서 얻은 값입니다.

| 방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 | 정답 수 / 517 | 정확도 |
|---|---|---|---|---|
| A | 0 | 200 | 457 | 88.39% |
| B | 1.152e-02 | 800 | 493 | 95.36% |
| C | 7.451e-09 | 200 | 457 | 88.39% |

4장 조건: 갱신 1회, A 대비 최대 차이 7.451e-09. 차이는 첫 선형층 W만 비교한 값입니다.
A와 C는 수학적으로 같은 갱신이지만 연산 순서가 달라 작은 부동소수점 차이가 남습니다.
다른 운영체제·버전에서는 작은 차이의 정확한 값이 달라질 수 있습니다.
