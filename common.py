"""공통 설정 — 세 실험(A·B·C)과 4장 실험이 모두 이 파일을 함께 씁니다.

- 데이터: scikit-learn load_digits(), 픽셀 / 16, 64차원 벡터
- 분할: train_size=1280, stratify=y, random_state=42 (나머지 517장은 테스트)
- 모델: Linear(64, 32) → ReLU → Linear(32, 10)
- 손실·최적화: 평균 교차 엔트로피, SGD(lr=0.1, momentum=0)
- 초기 가중치: init_weights.pt 하나를 모든 실험이 불러와 같은 상태에서 시작
"""
import os

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
LR = 0.1
EPOCHS = 5
TARGET_BATCH = 32  # A가 한 번에 갱신하는 사진 수(재현 목표)

HERE = os.path.dirname(os.path.abspath(__file__))
INIT_PATH = os.path.join(HERE, "init_weights.pt")

# CPU 스레드를 하나로 고정해 실행할 때마다 같은 순서로 더하게 합니다.
torch.set_num_threads(1)


def load_data():
    """분할 직후의 순서를 그대로 고정해 돌려줍니다(섞지 않음)."""
    digits = load_digits()
    X = digits.images.reshape(len(digits.images), 64) / 16.0  # 8×8 → 64, 0~1
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, train_size=1280, stratify=y, random_state=42
    )
    X_tr = torch.tensor(X_tr, dtype=torch.float32)
    X_te = torch.tensor(X_te, dtype=torch.float32)
    y_tr = torch.tensor(y_tr, dtype=torch.long)
    y_te = torch.tensor(y_te, dtype=torch.long)
    return X_tr, y_tr, X_te, y_te


def make_model():
    return nn.Sequential(
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10),  # 10개 점수를 그대로 CrossEntropyLoss에 넣습니다
    )


def init_weights():
    """저장된 초기 가중치를 불러옵니다. 파일이 없으면 한 번 만들어 저장합니다."""
    if not os.path.exists(INIT_PATH):
        torch.manual_seed(SEED)
        torch.save(make_model().state_dict(), INIT_PATH)
        print(f"[알림] 초기 가중치를 새로 저장했습니다: {INIT_PATH}")
    return torch.load(INIT_PATH)


def fresh_model():
    """저장해 둔 같은 초기 가중치에서 시작하는 새 모델."""
    model = make_model()
    model.load_state_dict(init_weights())
    return model


def first_W(model):
    """첫 번째 선형 층 가중치 W(32×64)의 복사본."""
    return model[0].weight.detach().clone()


@torch.no_grad()
def evaluate(model, X_te, y_te):
    """같은 517장 테스트 샘플, 같은 규칙(argmax)으로 평가합니다."""
    model.eval()
    pred = model(X_te).argmax(dim=1)
    correct = (pred == y_te).sum().item()
    model.train()
    return correct, correct / len(y_te)
