"""보고서의 추가 수치(표 3, float64 비교 등)를 다시 계산합니다.

실행:  python verify_extra.py
모든 조건은 init_weights.pt의 같은 초기 가중치와 같은 처음 32장에서 따로 시작합니다.
"""
import numpy as np
import torch
import torch.nn as nn

from common import LR, TARGET_BATCH, first_W, fresh_model, load_data

X_tr, y_tr, _, _ = load_data()
X32, y32 = X_tr[:TARGET_BATCH], y_tr[:TARGET_BATCH]
loss_fn = nn.CrossEntropyLoss()


def run(mb, acc, div, dtype=torch.float32, zero_each=False):
    """mb장씩 읽고 acc묶음마다 갱신, 손실을 div로 나눔(None이면 안 나눔)."""
    model = fresh_model().to(dtype)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    steps = 0
    opt.zero_grad()
    for i, s in enumerate(range(0, TARGET_BATCH, mb)):
        if zero_each:
            opt.zero_grad()
        loss = loss_fn(model(X32[s:s + mb].to(dtype)), y32[s:s + mb])
        if div is not None:
            loss = loss / div
        loss.backward()
        if (i + 1) % acc == 0:
            opt.step()
            steps += 1
            opt.zero_grad()
    return steps, first_W(model)


W0 = fresh_model()[0].weight.detach()
_, W_A = run(32, 1, 1)
print(f"A의 첫 갱신 변화량 최대: {(W_A - W0).abs().max().item():.3e}")

cases = [
    ("8x4, /4 (C)", 8, 4, 4, False),
    ("4x8, /8 (correct)", 4, 8, 8, False),
    ("4x4, /4 (ACCUM_STEPS unchanged)", 4, 4, 4, False),
    ("4x8, /4 (divisor unchanged)", 4, 8, 4, False),
    ("4x8, no divide", 4, 8, None, False),
    ("4x1, /1 (B style)", 4, 1, 1, False),
    ("8x4, no divide", 8, 4, None, False),
    ("4x8, /8, zero_grad every batch", 4, 8, 8, True),
]
print("\n설정 | step | A 대비 W 최대 차이")
for name, mb, acc, div, z in cases:
    steps, W = run(mb, acc, div, zero_each=z)
    print(f"{name:34s} | {steps} | {(W_A - W).abs().max().item():.3e}")

# C와 A가 다른 원소: 개수, 최대 차이 위치의 값, 원소별 float32 간격(ULP) 수
_, W_C = run(8, 4, 4)
a, c = W_A.numpy(), W_C.numpy()
diff = np.abs(a - c)
idx = np.flatnonzero(diff)
k = int(np.argmax(diff))
ulps = diff.flat[idx] / np.spacing(np.maximum(np.abs(a.flat[idx]), np.abs(c.flat[idx])))
print(f"\nA와 C가 다른 원소: {idx.size} / {diff.size}")
print(f"최대 차이 {diff.flat[k]:.3e}, 그 위치의 값 A={a.flat[k]:.9g} C={c.flat[k]:.9g}")
u, n = np.unique(np.round(ulps, 3), return_counts=True)
print("다른 원소별 ULP 차이(값: 개수):", {float(x): int(m) for x, m in zip(u, n)})

# float64: 같은 초기 가중치를 float64로 바꾸고 입력도 float64로
_, W_A64 = run(32, 1, 1, torch.float64)
for mb, acc in ((8, 4), (4, 8)):
    _, W64 = run(mb, acc, acc, torch.float64)
    print(f"float64 {mb}x{acc}: A 대비 최대 차이 {(W_A64 - W64).abs().max().item():.3e}")
