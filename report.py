"""train_abc.py의 결과를 표로 출력하고 results/abc_results.json에 저장합니다."""
import json
import os


def report(results, methods, test_size):
    print()
    print("방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 횟수 | 정답 수 / 517 | 정확도")
    print("-" * 72)
    summary = {}
    for name, r in results.items():
        print(f"  {name}  | {r['diff32']:24.3e} | {r['steps']:11d} | {r['correct']:7d} / {test_size} | {r['acc']*100:6.2f}%")
        summary[name] = dict(micro_batch=methods[name][0], accum_steps=methods[name][1],
                             max_diff_after_first32=r["diff32"], steps=r["steps"],
                             correct=r["correct"], test_size=test_size, accuracy=r["acc"])

    # 추가 관찰: 32장마다 기록한 W를 A와 비교(변화 과정이 같은가?)
    print()
    print("[추가] 32장마다 A와 비교한 W의 최대 차이 (총 %d개 시점)" % len(results["A"]["trace"]))
    for name in ("B", "C"):
        d = [(a - b).abs().max().item() for a, b in zip(results["A"]["trace"], results[name]["trace"])]
        print(f"  A vs {name}: 전체 과정 중 최대 {max(d):.3e}, 5에포크 후 {d[-1]:.3e}")
        summary[name]["max_diff_whole_training"] = max(d)
        summary[name]["diff_after_training"] = d[-1]
        summary[name]["diff_trace"] = d

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "abc_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n결과를 results/abc_results.json에 저장했습니다.")
