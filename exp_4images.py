"""발표 영상의 조건 변경 실험: 장비가 한 번에 4장만 처리한다고 가정합니다.

실행:  python exp_4images.py

저장해 둔 같은 초기 가중치에서 처음 32장만 처리하고,
A(32장 한 번 갱신)와 비교해 갱신 횟수와 W의 최대 차이를 출력합니다.
"""
import torch
import torch.nn as nn

from common import LR, TARGET_BATCH, first_W, fresh_model, load_data

MICRO_BATCH = 4   # 한 번에 읽는 사진 수        (C 설정은 8)
ACCUM_STEPS = 8   # 기울기를 모을 묶음 수       (C 설정은 4)


def main():
    X_tr, y_tr, _, _ = load_data()
    X32, y32 = X_tr[:TARGET_BATCH], y_tr[:TARGET_BATCH]   # 처음 32장만
    loss_fn = nn.CrossEntropyLoss()

    # 기준 A: 같은 32장의 평균 손실로 한 번 갱신
    model_A = fresh_model()
    opt_A = torch.optim.SGD(model_A.parameters(), lr=LR, momentum=0)
    opt_A.zero_grad()
    loss_fn(model_A(X32), y32).backward()
    opt_A.step()
    W_A = first_W(model_A)

    # 실험: MICRO_BATCH장씩 읽고 ACCUM_STEPS 묶음마다 한 번 갱신
    model = fresh_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    step_count = 0
    optimizer.zero_grad()
    for i, start in enumerate(range(0, TARGET_BATCH, MICRO_BATCH)):
        xb = X32[start:start + MICRO_BATCH]
        yb = y32[start:start + MICRO_BATCH]
        loss = loss_fn(model(xb), yb)      # 이 묶음의 평균 손실
        loss = loss / ACCUM_STEPS          # ★ 각 묶음의 비중 조정
        loss.backward()                    # 기울기 누적
        if (i + 1) % ACCUM_STEPS == 0:
            optimizer.step()               # 가중치 갱신
            step_count += 1
            optimizer.zero_grad()          # 기울기 비우기

    n_batches = (TARGET_BATCH + MICRO_BATCH - 1) // MICRO_BATCH
    diff = (W_A - first_W(model)).abs().max().item()
    print(f"설정: 한 번에 {MICRO_BATCH}장 × {ACCUM_STEPS}묶음 누적 (손실 나누기는 39줄 코드 참고)")
    print(f"처리한 사진: {TARGET_BATCH}장 ({n_batches}묶음)")
    print(f"optimizer.step() 실행 횟수: {step_count}")
    print(f"A 대비 W 최대 차이: {diff:.3e}")
    if MICRO_BATCH * ACCUM_STEPS != TARGET_BATCH:
        print(f"[주의] {MICRO_BATCH} × {ACCUM_STEPS} = {MICRO_BATCH * ACCUM_STEPS}장으로 32장과 다릅니다.")


if __name__ == "__main__":
    main()
