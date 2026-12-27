"""커트라인 모델 버전 비교 (v1~v4) + 참고 모델.

- v1 = backup_20261223/, v2 = backup_20261224/, v3 = backup_20261224_v3/, v4 = 현재 vault_model.py
- 2026년 2~N회차: 각 버전의 원래 함수로 워크포워드 (t회차 = 2025 전체 + 2026 1~t-1회차)
  · 옛 버전에는 그 버전이 쓰던 '부분 수집' 정의(0 < 당첨수 < 정원)의 자료를 넣어 원래 수치를 그대로 재현한다.
- 2025년 14~35회차: 2025 의 이전 회차만으로 적합 (완전 과거 적합).
  · v4 는 fit(..., year=2025) 를 그대로 쓴다.
  · v1~v3 은 2025 만으로 예측하는 기능이 없어, 그 버전의 특성·사전분포·가중치를 그대로 가져와 같은 식으로 적합하는 하니스로 잰다.
- 지표: 평균 |log오차|, RMSE, 로그 커트라인 NLL(낮을수록 좋음), 50%·80% 구간 포함 수
- 주의: 2026 1~7회차와 2025 는 모형 구조·규칙을 정할 때 이미 본 자료다. 독립 검증이 아니며 6회 차이는 우연일 수 있다.

사용법: py compare_models.py
"""
import importlib.util, math, statistics as st, sys, warnings
from pathlib import Path
import numpy as np
import vault_model as vm
import product_model as pm

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROWS = vm.load()
LEGACY = [dict(r, partial=0 < r["n"] < vm.FULL[r["year"]]) for r in ROWS]     # 옛 버전의 부분 수집 정의
C25 = {r["rnd"]: r["cut"] for r in ROWS if r["year"] == 2025}
C26 = {r["rnd"]: r["cut"] for r in ROWS if r["year"] == 2026}
KNOWN = max(C26)
T26 = list(range(2, KNOWN + 1))
T25 = [t for t in range(14, vm.LAST_ROUND + 1) if t in C25]


def _load(folder):
    p = HERE / folder / "vault_model.py"
    if not p.exists():
        return None
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # 백업 폴더에 캐시 파일을 만들지 않는다
    try:
        spec = importlib.util.spec_from_file_location("vault_model_" + folder, p)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        sys.dont_write_bytecode = keep
    return m


V1, V2, V3 = _load("backup_20261223"), _load("backup_20261224"), _load("backup_20261224_v3")


# ---------------------------------------------------------------- 2026 워크포워드 (각 버전의 원래 함수)
def pred26(ver, t):
    """(예측, log 오차폭)"""
    if ver == "v4":
        p, _, _, sd = vm.predict_final(ROWS, t)
        return p, sd
    if ver == "v1":
        p, _, sd = V1.predict_auto(LEGACY, t)
        return p, sd
    p, _, _, sd = (V2 if ver == "v2" else V3).predict_final(LEGACY, t)
    return p, sd


# ---------------------------------------------------------------- 2025 워크포워드 (그 해 이전 회차만)
def _prior_fit(mod, train, x0):
    """v2·v3 의 사전분포 가중 최소제곱을 주어진 학습 자료에 그대로 적용."""
    X = np.array([mod.features(r["year"], r["rnd"]) for r in train])
    y = np.array([math.log(r["cut"]) for r in train])
    w = np.array([mod.PARTIAL_W if r["partial"] else 1.0 for r in train])
    mu, prec = mod._prior()
    A, b, s = X.T @ (X * w[:, None]), X.T @ (w * y), 0.13
    for _ in range(4):
        cov = np.linalg.inv(A / s ** 2 + np.diag(prec))
        beta = cov @ (b / s ** 2 + prec * mu)
        eff = np.trace(cov @ A) / s ** 2
        res = y - X @ beta
        s = max(mod.NOISE_FLOOR, math.sqrt(float(w @ res ** 2) / max(w.sum() - eff, 5.0)))
    x0 = np.array(x0)
    return math.exp(x0 @ beta), max(mod.SIGMA_FLOOR, math.sqrt(s ** 2 + x0 @ cov @ x0))


def walk25(ver):
    """[(회차, 예측, 실제, 오차폭)] — 2025 14~35회차, 각 회차는 2025 의 이전 회차만으로 적합."""
    if ver == "v4":
        return vm.walk_2025(ROWS)
    r25 = [r for r in LEGACY if r["year"] == 2025]
    out, errs = [], []
    for t in range(8, vm.LAST_ROUND + 1):
        if t not in C25:
            continue
        train = [r for r in r25 if r["rnd"] < t]
        if ver == "v1":                                   # v1: 사전분포 없는 최소제곱, 오차폭 = 지금까지의 오차 RMS (2개 미만이면 0.6)
            X = np.array([V1.features(2025, r["rnd"], False) for r in train])
            y = np.array([math.log(r["cut"]) for r in train])
            sw = np.sqrt(np.array([V1.PARTIAL_W if r["partial"] else 1.0 for r in train]))
            beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
            p = math.exp(np.array(V1.features(2025, t, False)) @ beta)
            sd = math.sqrt(sum(e * e for e in errs) / len(errs)) if len(errs) >= 2 else 0.6
            errs.append(math.log(p / C25[t]))
        else:
            mod = V2 if ver == "v2" else V3
            p, sd = _prior_fit(mod, train, mod.features(2025, t))
        if t >= 14:
            out.append((t, p, C25[t], sd))
    return out


# ---------------------------------------------------------------- 설계행렬 진단
def design(ver, t=None):
    t = t or KNOWN + 1
    if ver == "v4":
        d = vm.design_diag(ROWS, t)
        return d["cols"], d["rank_X"], d["free"], d["rank_free"], d["cond"], d["cond_scaled"]
    mod = V2 if ver == "v2" else V3
    train = [r for r in LEGACY if r["year"] == 2025 or r["rnd"] < t]
    X = np.array([mod.features(r["year"], r["rnd"]) for r in train])
    w = np.array([1.0 if r["year"] == 2026 else (mod.PARTIAL_W if r["partial"] else 1.0) for r in train])
    s = mod.fit(LEGACY, t)[2]
    M = X.T @ (X * w[:, None]) / s ** 2 + np.diag(mod._prior()[1])
    d = np.sqrt(np.diag(M))
    rk = int(np.linalg.matrix_rank(X))
    return X.shape[1], rk, X.shape[1], rk, float(np.linalg.cond(M)), float(np.linalg.cond(M / np.outer(d, d)))


# ---------------------------------------------------------------- 참고 모델 (2026 2~N회차, 오차폭 없음)
def _sk_models():
    from sklearn.linear_model import Ridge, HuberRegressor
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

    def train_set(t):
        tr = [r for r in ROWS if r["year"] == 2025 or r["rnd"] < t]
        X = np.array([vm.features(r["year"], r["rnd"]) for r in tr])
        y = np.array([math.log(r["cut"]) for r in tr])
        w = np.array([1.0 if r["year"] == 2026 else (vm.PARTIAL_W if r["partial"] else 1.0) for r in tr])
        return X, y, w, np.array([vm.features(2026, t)])

    def sk(fn):
        def f(t):
            X, y, w, x0 = train_set(t)
            m = fn(); m.fit(X, y, sample_weight=w)
            return math.exp(m.predict(x0)[0])
        return f
    return {"릿지 회귀 (α=1)": sk(lambda: Ridge(alpha=1.0)),
            "후버 회귀 (이상치 강건)": sk(lambda: HuberRegressor(alpha=0.01, max_iter=5000)),
            "랜덤포레스트": sk(lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0)),
            "그래디언트 부스팅": sk(lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0))}


def reference_models():
    def pair(t):
        pr = vm.pair_ratio([r for r in ROWS if r["year"] == 2025 or r["rnd"] < t], t)
        return None if pr is None else pr["by_median"]
    ms = {"기준: 직전 회차 그대로": lambda t: C26[t - 1],
          "기준: 2026 평균": lambda t: math.exp(st.mean(math.log(C26[s]) for s in range(1, t))),
          "v4 통합 모델만": lambda t: vm.predict_auto(ROWS, t)[0],
          "v4 회차 매칭만": lambda t: vm.round_match(ROWS, t),
          "v4 상품별 모델": lambda t: pm.predict(ROWS, t)[0],
          "참고 진단선 (전날 × 2025 상품쌍 중앙 비율)": pair}
    try:
        ms.update(_sk_models())
    except Exception as e:                       # scikit-learn 이 없으면 참고 모델만 건너뛴다
        print(f"  (scikit-learn 참고 모델 생략: {e})")
    return ms


def row(name, recs):
    m = vm.metrics([(p, a, s) for _, p, a, s in recs])
    return f"| {name} | {m['mae']:.5f} | {m['rmse']:.5f} | {m['nll']:+.5f} | {m['in50']}/{m['n']} | {m['in80']}/{m['n']} |"


def main():
    vers = [v for v, m in (("v1", V1), ("v2", V2), ("v3", V3), ("v4", vm)) if m is not None]
    label = {"v1": "v1 (backup_20261223)", "v2": "v2 (backup_20261224)", "v3": "v3 (backup_20261224_v3)", "v4": "v4 (현재)"}
    tg = [t for t in T26 if (t - 1) % 7 in vm.TARGET]

    print(f"## 2026년 {T26[0]}~{T26[-1]}회차 워크포워드 ({len(T26)}회, 각 버전의 원래 함수)  ★ = 목표 상품\n")
    print("| 버전 | 평균 \\|log오차\\| | RMSE | NLL | 50% 구간 | 80% 구간 | " + " | ".join(f"{t}회{'★' if t in tg else ''}" for t in T26) + f" | {KNOWN+1}회 예측 |")
    print("|---|---|---|---|---|---|" + "---|" * (len(T26) + 1))
    rec26 = {}
    for v in vers:
        rec26[v] = [(t, *pred26(v, t)) for t in T26]
        recs = [(t, p, C26[t], s) for t, p, s in rec26[v]]
        m = vm.metrics([(p, a, s) for _, p, a, s in recs])
        cells = " | ".join(f"{p:,.0f}" for _, p, _ in rec26[v])
        nxt = pred26(v, KNOWN + 1)[0]
        print(f"| {label[v]} | {m['mae']:.5f} | {m['rmse']:.5f} | {m['nll']:+.5f} | {m['in50']}/{m['n']} | {m['in80']}/{m['n']} | {cells} | {nxt:,.0f} |")
    print("| 실제 | | | | | | " + " | ".join(f"{C26[t]:,}" for t in T26) + " | |")
    print("\n목표 상품 회차만 (" + ", ".join(map(str, tg)) + "회):\n")
    print("| 버전 | 평균 \\|log오차\\| | RMSE | NLL | 50% 구간 | 80% 구간 |")
    print("|---|---|---|---|---|---|")
    for v in vers:
        print(row(label[v], [(t, p, C26[t], s) for t, p, s in rec26[v] if t in tg]))

    print(f"\n## 2025년 {T25[0]}~{T25[-1]}회차 워크포워드 ({len(T25)}회, 2025 의 이전 회차만으로 적합)\n")
    print("| 버전 | 평균 \\|log오차\\| | RMSE | NLL | 50% 구간 | 80% 구간 |")
    print("|---|---|---|---|---|---|")
    for v in vers:
        print(row(label[v] + ("" if v == "v4" else " 구조·하니스"), walk25(v)))
    print("\n- v2 와 v3 은 2025 쪽 특성이 같아 수치가 같다 (v3 의 '2026 초반' 항은 2026 전용).")
    print("- v4 가 v3 과 다른 점은 2025 7회차(당첨 수 공란)의 가중치 1 → 0.5 뿐이다.")

    print(f"\n## 설계행렬 진단 (2026년 {KNOWN+1}회차 예측용 적합)\n")
    print("| 버전 | 열 수 | 계수(rank) | 자유 모수 | 자유 모수 기준 계수 | 사후 정밀도 조건수 | 척도 보정 조건수 |")
    print("|---|---|---|---|---|---|---|")
    for v in [x for x in vers if x != "v1"]:
        c, rk, fr, rkf, cd, cs = design(v)
        print(f"| {label[v]} | {c} | {rk} | {fr} | {rkf} | {cd:.3e} | {cs:.1f} |")
    print("\n- v3 까지: 수량 열 = log2 × 2026 환불 편차 열, 2026 수준 열 = 2026 상품 편차 7개 열의 합 → 정확히 겹침.")
    print("- v4: 수량 열을 없애 환불 편차의 사전평균·분산으로 옮기고, 코드 5를 뺀 6개 편차의 합을 0 으로 묶음.")
    print("  남는 계수 부족(자유 모수 − 계수)은 2026 관측보다 2026 전용 모수가 많아서 생기며, 사전분포가 정한다 (의도된 구조).")

    print(f"\n## 참고 모델 (2026년 {T26[0]}~{T26[-1]}회차, 오차폭이 없어 평균 |log오차|·RMSE 만)\n")
    print("| 모델 | 평균 \\|log오차\\| | RMSE | 회차 수 | " + " | ".join(f"{t}회" for t in T26) + f" | {KNOWN+1}회 예측 |")
    print("|---|---|---|---|" + "---|" * (len(T26) + 1))
    res = []
    for name, f in reference_models().items():
        preds = {t: f(t) for t in T26 + [KNOWN + 1]}
        e = {t: math.log(preds[t] / C26[t]) for t in T26 if preds[t]}
        if not e:
            continue
        res.append((st.mean(abs(v) for v in e.values()), name, e, preds))
    for mae, name, e, preds in sorted(res):
        nxt = f"{preds[KNOWN+1]:,.0f}" if preds[KNOWN + 1] else "-"
        print(f"| {name} | {mae:.4f} | {math.sqrt(st.mean(v * v for v in e.values())):.4f} | {len(e)} | "
              + " | ".join(f"{abs(e[t]):.2f}" if t in e else "-" for t in T26) + f" | {nxt} |")
    print("\n- 회차 수가 다른 모델끼리는 평균을 직접 비교하면 안 된다. 6회 안팎이라 0.05 차이는 우연일 수 있다.")


if __name__ == "__main__":
    main()
