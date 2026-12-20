# 기울기 누적으로 32장 배치 학습 재현하기

딥러닝 기말 개인 프로젝트 · 컴퓨터공학과 202321860 임효빈

손글씨 숫자(`load_digits`) 분류 신경망에서, 한 번에 8장만 처리할 때 32장 평균 손실로 한 번 갱신하는 학습(A)을 재현할 수 있는지 실험합니다.

| 실험 | 한 번에 읽는 사진 | 가중치 갱신 시점 |
|---|---|---|
| A · 기준 | 32장 | 32장 평균 손실로 한 번 |
| B · 작은 배치 | 8장 | 8장 평균 손실로 매번 |
| C · 기울기 누적 | 8장 | 8장씩 네 번 모은 뒤 한 번 (손실 ÷ 4) |
| 영상 실험 | 4장 | 4장씩 여덟 번 모은 뒤 한 번 (손실 ÷ 8), 처음 32장만 |

## 설치와 실행

Python 3.9 이상, `torch`(CPU 가능), `scikit-learn`, `numpy`. 그림은 `matplotlib` 추가.

Windows PowerShell (저장소 폴더, `.venv` 가상환경):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_abc.py      # A·B·C → 결과표, results/abc_results.json
.\.venv\Scripts\python.exe exp_4images.py    # 4장 조건, 처음 32장
.\.venv\Scripts\python.exe verify_extra.py   # 보고서 추가 수치(표 3, float64 등)
.\.venv\Scripts\python.exe plot_fig1.py      # 보고서 그림 1 (matplotlib 필요)
```

가상환경을 켠 터미널이나 macOS·Linux에서는 `python train_abc.py`처럼 실행합니다.
일반 `python`이 다른 환경을 가리킬 수 있으니 버전을 먼저 확인하세요.

```powershell
.\.venv\Scripts\python.exe -c "import sys, torch, sklearn, numpy; print(sys.version, torch.__version__, sklearn.__version__, numpy.__version__)"
```

## 파일

| 파일 | 내용 |
|---|---|
| `common.py` | 데이터 분할, 모델, 초기 가중치, 평가 |
| `train_abc.py` · `report.py` | A·B·C 학습, 첫 32장 후 W 비교, `step()` 횟수 · 결과표 저장 |
| `exp_4images.py` | 4장 조건 (`MICRO_BATCH = 4`, `ACCUM_STEPS = 8`) |
| `verify_extra.py` · `plot_fig1.py` | 추가 수치 재계산 · 그림 1 |

설정: 픽셀 ÷ 16, `train_size=1280, stratify=y, random_state=42`(테스트 517장), `Linear(64,32) → ReLU → Linear(32,10)`, 평균 교차 엔트로피, `SGD(lr=0.1, momentum=0)`, 5에포크, 같은 초기 가중치, 순서 고정, CPU 스레드 1개.

## 실행 결과

Windows, Python 3.14.7, torch 2.16.0+cpu, scikit-learn 1.10.0, NumPy 2.5.5, 보고서 작성에 쓴 `init_weights.pt` 기준입니다.

| 방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 | 정답 수 / 517 | 정확도 |
|---|---|---|---|---|
| A | 0 | 200 | 457 | 88.39% |
| B | 1.152e-02 | 800 | 493 | 95.36% |
| C | 7.451e-09 | 200 | 457 | 88.39% |

4장 조건: 갱신 1회, 최대 차이 7.451e-09. 차이는 첫 선형층 W만 비교한 값입니다.
A와 C는 수학적으로 같은 갱신이지만 연산 순서가 달라 작은 부동소수점 차이가 남습니다.

`init_weights.pt`는 저장소에 없어 첫 실행 때 seed 42로 만들어집니다. 이 경우 위 표는 같았지만, 둘째 층 초기값이 1e-8 수준으로 달라 작은 차이 값(예: 학습 중 A·C 최대 차이 8.941e-08 → 1.192e-07)은 달라질 수 있습니다.
