"""A·B·C 세 방법을 같은 초기 가중치·같은 데이터 순서로 학습하고 비교합니다.

실행:  python train_abc.py

  A · 기준       : 32장 평균 손실로 한 번 갱신
  B · 작은 배치  : 8장 평균 손실로 매번 갱신
  C · 기울기 누적: 8장씩 네 번 기울기를 모은 뒤 한 번 갱신
                   (각 묶음의 평균 손실을 4로 나눠 32장 평균과 같은 비중)
"""
import torch
import torch.nn as nn

from common import (EPOCHS, LR, TARGET_BATCH, evaluate, first_W, fresh_model,
                    load_data)
from report import report

# 방법 이름: (한 번에 읽는 사진 수, 기울기를 모을 묶음 수)
METHODS = {
    "A": (32, 1),
    "B": (8, 1),
    "C": (8, 4),
}


def train(micro_batch, accum_steps, X_tr, y_tr):
    model = fresh_model()                      # 매번 같은 초기 가중치에서 시작
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    loss_fn = nn.CrossEntropyLoss()            # 묶음 안의 평균 손실

    step_count = 0                             # optimizer.step() 실행 횟수
    W_first32 = None                           # 첫 32장을 다 처리한 순간의 W
    W_trace = []                               # 32장마다 W 기록(변화 과정 비교용)

    optimizer.zero_grad()
    for epoch in range(EPOCHS):
        # 분할 직후의 순서를 그대로 사용(섞지 않음) → A의 첫 32장 = B·C의 첫 네 묶음
        for i, start in enumerate(range(0, len(X_tr), micro_batch)):
            xb = X_tr[start:start + micro_batch]
            yb = y_tr[start:start + micro_batch]

            logits = model(xb)                 # 입력 → Linear → ReLU → Linear → 점수 10개
            loss = loss_fn(logits, yb)         # 이 묶음의 평균 손실
            loss = loss / accum_steps          # ★ 32장 평균과 같은 비중으로 맞춤 (A·B는 1로 나눔)
            loss.backward()                    # 기울기를 .grad에 "더함"(누적)

            if (i + 1) % accum_steps == 0:     # 모을 만큼 모았을 때만
                optimizer.step()               # 가중치 갱신
                step_count += 1
                optimizer.zero_grad()          # 다음 누적을 위해 기울기 비우기

            seen = start + micro_batch         # 이번 에포크에서 처리한 사진 수
            if seen % TARGET_BATCH == 0:       # 32장마다 W 기록
                W_trace.append(first_W(model))
                if epoch == 0 and seen == TARGET_BATCH:
                    W_first32 = first_W(model)

    return model, step_count, W_first32, W_trace


def main():
    X_tr, y_tr, X_te, y_te = load_data()
    print(f"학습 {len(X_tr)}장 / 테스트 {len(X_te)}장, 에포크 {EPOCHS}, lr {LR}")

    results = {}
    for name, (mb, acc) in METHODS.items():
        model, steps, W32, trace = train(mb, acc, X_tr, y_tr)
        correct, acc_ = evaluate(model, X_te, y_te)  # 같은 517장, 같은 규칙으로 평가
        results[name] = dict(steps=steps, W32=W32, trace=trace, correct=correct, acc=acc_)

    W_A = results["A"]["W32"]
    for r in results.values():
        r["diff32"] = (W_A - r["W32"]).abs().max().item()  # 첫 32장 후 A와의 최대 차이

    report(results, METHODS, len(y_te))  # 결과표 출력과 저장 (report.py)


if __name__ == "__main__":
    main()
