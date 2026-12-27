"""골드리치의 비밀금고 커트라인 예측 모델 (v4, 2026-12-24 개정. 이전 판: backup_20261223/ v1, backup_20261224/ v2, backup_20261224_v3/ v3).

log(커트라인) = 연도 수준 + 상품 효과 + 기울기 × log(회차) + 공휴일 + 2026 편차
를 '사전분포가 있는 가중 최소제곱'(릿지와 같은 꼴)으로 적합한다.

v3 → v4 (Codex 감사 + EDA 반영)
- [누수 차단] data_before 가 예측 회차보다 크면 ValueError. (예: 2회차 예측에 data_before=8 을 주면 미래 회차가 섞였음)
- [빈 이력] 2026 자료가 없을 때(1회차) predict_auto / predict_final 이 오류 없이 None 을 돌려준다.
- [부분 수집] 2025 7회차는 당첨 수가 공란(구간 중간값 29,500)인데 가중치 1 을 받고 있었다 → partial = (당첨수 < 정원) 으로 고쳐 0.5.
- [회차 매칭] 대상이 코드 5(2026 명예의 훈장 ≠ 2025 황금 태엽)면 쓰지 않는다 (통합 모델만).
  티켓 부족 회차(1~3)는 '늦은 회차가 하나라도 생기면 통째로 버리던' 방식 대신 정밀도 가중 평균으로 서서히 줄인다.
  가중치는 기존 상수만으로 정한다: 회차 비율 잡음 분산 2·NOISE_FLOOR², 초반 편향 분산 PRIOR_EARLY 표준편차².
- [공선성 정리] 설계행렬에서 정확히 겹치던 두 가지를 없앴다.
  · 수량 탄력성 열 = log2 × '2026 환불 편차' 열  →  수량 열을 없애고, 2026 환불 편차의 사전평균을 0.5·log(수량비),
    사전분산을 0.15² + (0.3·log(수량비))² 로 둔다 (같은 사전정보, 모수 1개).
  · 2026 수준 열 = 2026 상품 편차 7개 열의 합  →  코드 5(다른 상품)를 뺀 6개 편차의 (사전평균 대비) 합을 0 으로 묶는다.
  2026 관측이 적어 편차·초반 항이 사전분포에 기대는 것은 의도된 구조라 그대로 둔다 (design_diag 로 계수·조건수 확인).
- [2025 워크포워드] fit(..., year=2025) 는 2025 의 이전 회차만으로 적합한다 (검증용).
- [참고 진단선] 직전 회차 → 대상 회차 '같은 상품 쌍'의 2025 비율 × 직전 실제 커트라인. 예측에는 섞지 않는다.
- 지표: 평균 |log오차|, RMSE, 로그 커트라인 NLL(낮을수록 좋음), 50%·80% 구간 포함 수.

주의: 2026 1~7회차는 모형 구조를 고르는 데 이미 쓰인 자료라 아래 '검증' 수치는 독립 검증이 아니다.

사용법: py vault_model.py
"""
import csv, math, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np

VERSION = "v4"
DATA = Path(__file__).resolve().parent.parent / "data" / "cutlines.csv"
OUT = Path(__file__).resolve().parent / "predictions.csv"
PARTIAL_W = 0.5          # 당첨번호가 정원보다 적게 수집된(또는 구간값뿐인) 2025 회차의 가중치
PRIZE_2026 = ["열쇠", "솔 에르다", "EXP 교환권", "환생의 불꽃", "블랙 큐브", "명예의 훈장", "화이트 에디셔널 큐브"]
PRIZE_2025 = ["열쇠", "솔 에르다", "EXP 교환권", "환생의 불꽃", "블랙 큐브", "황금 태엽", "화이트 에디셔널 큐브"]
TARGET = {0, 1, 4, 6}    # 목표 상품: 열쇠, 솔 에르다, 블랙 큐브, 화이트 에디셔널 큐브
LAST_ROUND = 35
FULL = {2025: 500, 2026: 1000}

# 공식 공지의 회차별 당첨 수량 (상품코드 0~6). 코드 5는 연도별로 다른 상품이라 비교하지 않음
QTY = {2025: [1, 20, 9999, 50, 80, 10, 40], 2026: [1, 15, 9999, 100, 60, 500, 30]}
START = {2025: date(2025, 7, 17), 2026: date(2026, 12, 17)}
HOLIDAYS = {date(2025, 8, 15), date(2026, 12, 25), date(2027, 1, 1)}
# 요일은 두 해 모두 1회차=목요일이라 상품코드와 완전히 겹친다 → 요일 효과는 상품 효과에 이미 포함됨

# 사전분포 (평균, 표준편차). log 단위
PRIOR_QTY = (0.5, 0.3)        # 나머지 상품의 수량 탄력성 (2026 상품 편차의 사전평균·분산으로 들어감)
PRIOR_HOLIDAY = (0.05, 0.10)  # 공휴일 당일·전날 효과
SD_SLOPE26 = 0.10             # 2026 기울기가 2025와 달라질 수 있는 폭
SD_PROD26 = 0.15              # 2026 상품 효과가 2025와 달라질 수 있는 폭
SD_CODE5_26 = 1.0             # 명예의 훈장은 황금 태엽과 다른 상품 → 사실상 따로 추정
NOISE_FLOOR = 0.12            # 회차 고유 잡음(log) 추정값의 하한
SIGMA_FLOOR = 0.20            # 예측 오차폭(log)의 하한
TICKET_SHORT = {1, 2, 3}      # 2026 티켓 부족으로 참여가 적었던 회차 (사용자 제보. 1~7회차를 본 뒤 정한 값)
PRIOR_EARLY = (0.0, 0.30)     # '2026 초반' 효과 사전분포

COLS = (["2025 수준", "2026 수준"] + [f"상품{c}" for c in range(1, 7)]
        + ["기울기 목표", "기울기 나머지", "공휴일", "2026 기울기편차 목표", "2026 기울기편차 나머지"]
        + [f"2026 편차 상품{c}" for c in range(7)] + ["2026 초반(티켓부족)"])
I_SLOPE_T, I_SLOPE_N, I_HOL, I_DSLOPE_T, I_DSLOPE_N, I_DEV0, I_EARLY = 8, 9, 10, 11, 12, 13, 20
NP_ = len(COLS)               # 21
DEV_SUM0 = [0, 1, 2, 3, 4, 6]  # (사전평균 대비) 합을 0 으로 묶는 2026 상품 편차. 코드 5는 다른 상품이라 제외


def load():
    rows = []
    for r in csv.DictReader(open(DATA, encoding="utf-8-sig")):
        if not r["커트라인"]:
            continue
        y, rd, n = int(r["연도"]), int(r["회차"]), int(r["당첨수"] or 0)
        rows.append(dict(year=y, rnd=rd, code=(rd - 1) % 7, cut=int(r["커트라인"]), n=n,
                         partial=n < FULL[y]))        # 공란(n=0)도 부분 수집으로 본다
    return rows


def rdate(year, rnd):
    return START[year] + timedelta(days=rnd - 1)


def is_holiday(year, rnd):
    d = rdate(year, rnd)
    return d in HOLIDAYS or d + timedelta(days=1) in HOLIDAYS


def qty_log(code):
    """2026/2025 당첨 수량비의 log. 목표 상품과 코드 5는 0 (적용하지 않음)."""
    return 0.0 if (code in TARGET or code == 5) else math.log(QTY[2026][code] / QTY[2025][code])


def features(year, rnd):
    code, y26 = (rnd - 1) % 7, year == 2026
    tgt, g = code in TARGET, math.log(rnd)
    x = [0.0 if y26 else 1.0, 1.0 if y26 else 0.0]
    x += [1.0 if code == c else 0.0 for c in range(1, 7)]           # 상품 효과 (0=열쇠 기준, 두 해 공통)
    x += [g if tgt else 0.0, 0.0 if tgt else g]                     # log(회차) 기울기 2개
    x += [1.0 if is_holiday(year, rnd) else 0.0]
    x += [g if (y26 and tgt) else 0.0, g if (y26 and not tgt) else 0.0]   # 2026 기울기 편차
    x += [1.0 if (y26 and code == c) else 0.0 for c in range(7)]          # 2026 상품별 편차 (수량 효과 포함)
    x += [1.0 if (y26 and rnd in TICKET_SHORT) else 0.0]                  # 2026 초반 티켓 부족
    return x


def _prior():
    mu, prec = np.zeros(NP_), np.full(NP_, 1e-8)
    def put(i, m, sd):
        mu[i], prec[i] = m, 1.0 / sd ** 2
    put(I_HOL, *PRIOR_HOLIDAY)
    put(I_DSLOPE_T, 0.0, SD_SLOPE26); put(I_DSLOPE_N, 0.0, SD_SLOPE26)
    for c in range(7):
        if c == 5:
            put(I_DEV0 + c, 0.0, SD_CODE5_26)
        else:
            q = qty_log(c)       # 수량이 바뀐 상품(환불)은 탄력성 사전정보를 편차의 평균·분산으로 옮긴다
            put(I_DEV0 + c, PRIOR_QTY[0] * q, math.sqrt(SD_PROD26 ** 2 + (PRIOR_QTY[1] * q) ** 2))
    put(I_EARLY, *PRIOR_EARLY)
    return mu, prec


def _free_basis():
    """제약 Σ_{c∈DEV_SUM0}(편차_c − 사전평균_c) = 0 을 만족하는 방향의 정규직교 기저 (21×20)."""
    c = np.zeros(NP_)
    c[[I_DEV0 + k for k in DEV_SUM0]] = 1.0
    q, _ = np.linalg.qr(np.c_[c / np.linalg.norm(c), np.eye(NP_)])
    return q[:, 1:NP_]


Z = _free_basis()


def _train(rows, target_rnd, year):
    if year == 2026:
        tr = [r for r in rows if r["year"] == 2025 or (r["year"] == 2026 and r["rnd"] < target_rnd)]
        return tr if any(r["year"] == 2026 for r in tr) else None
    tr = [r for r in rows if r["year"] == year and r["rnd"] < target_rnd]     # 2025 워크포워드: 그 해 이전 회차만
    return tr if len(tr) >= 2 else None


def fit(rows, target_rnd, W=1.0, year=2026):
    """year=2026: 2025 전체 + 2026년 target_rnd 이전 회차 / year=2025: 2025년 target_rnd 이전 회차만.
    반환: (계수, 계수 공분산, 회차 잡음 s) 또는 None."""
    train = _train(rows, target_rnd, year)
    if train is None:
        return None
    X = np.array([features(r["year"], r["rnd"]) for r in train])
    y = np.array([math.log(r["cut"]) for r in train])
    w = np.array([(W if r["year"] == 2026 else (PARTIAL_W if r["partial"] else 1.0)) for r in train])
    mu, prec = _prior()
    A, b, s = X.T @ (X * w[:, None]), X.T @ (w * (y - X @ mu)), 0.13
    for _ in range(4):                       # 잡음 s와 계수를 번갈아 갱신
        covz = np.linalg.inv(Z.T @ (A / s ** 2 + np.diag(prec)) @ Z)
        beta = mu + Z @ (covz @ (Z.T @ b / s ** 2))
        eff = np.trace(covz @ (Z.T @ A @ Z)) / s ** 2     # 실질 파라미터 수
        res = y - X @ beta
        s = max(NOISE_FLOOR, math.sqrt(float(w @ res ** 2) / max(w.sum() - eff, 5.0)))
    return beta, Z @ covz @ Z.T, s


def design_diag(rows, target_rnd, year=2026):
    """설계행렬 계수(rank)와 사후 정밀도 행렬의 조건수 (제약 방향을 뺀 20차원 기준)."""
    train = _train(rows, target_rnd, year)
    X = np.array([features(r["year"], r["rnd"]) for r in train])
    w = np.array([(1.0 if r["year"] == 2026 else (PARTIAL_W if r["partial"] else 1.0)) for r in train])
    s = fit(rows, target_rnd, 1.0, year)[2]
    M = Z.T @ ((X.T @ (X * w[:, None])) / s ** 2 + np.diag(_prior()[1])) @ Z
    d = np.sqrt(np.diag(M))
    return dict(n=len(train), cols=X.shape[1], rank_X=int(np.linalg.matrix_rank(X)), free=Z.shape[1],
                rank_free=int(np.linalg.matrix_rank(X @ Z)), cond=float(np.linalg.cond(M)),
                cond_scaled=float(np.linalg.cond(M / np.outer(d, d))))


def _guard(target_rnd, data_before):
    if data_before is not None and data_before > target_rnd:
        raise ValueError(f"data_before={data_before} 가 예측 회차 {target_rnd} 보다 큽니다 (미래 회차가 섞임).")


def fit_predict(rows, target_rnd, W=1.0, data_before=None, year=2026):
    """target_rnd 예측. data_before(≤ target_rnd)를 주면 그 회차 이전 자료만 써서 더 먼 회차를 예측한다.
    반환: (예측, 예측분포 log 표준편차) 또는 None."""
    _guard(target_rnd, data_before)
    f = fit(rows, target_rnd if data_before is None else data_before, W, year)
    if f is None:
        return None
    beta, cov, s = f
    x0 = np.array(features(year, target_rnd))
    return math.exp(x0 @ beta), math.sqrt(s ** 2 + x0 @ cov @ x0)


def predict_auto(rows, t, data_before=None, year=2026):
    """통합 모델의 t회차 예측. 반환: (예측, 1, log 오차폭). 자료가 없으면 (None, 1, None)."""
    f = fit_predict(rows, t, 1.0, data_before, year)
    if f is None:
        return None, 1, None
    return f[0], 1, max(SIGMA_FLOOR, f[1])


def holiday_effect(rows, before=LAST_ROUND + 1):
    """현재 자료로 추정한 공휴일·전날 효과(log)."""
    f = fit(rows, before)
    return PRIOR_HOLIDAY[0] if f is None else float(f[0][I_HOL])


def round_match(rows, t, data_before=None):
    """회차 매칭: 2025 같은 회차 커트라인 × (이전 2026 회차들의 2026/2025 비율 평균).
    수량(나머지 상품)·공휴일 차이는 통합 모델과 같은 값으로 보정. 쓸 수 없으면 None
    (2025에 그 회차가 없음 / 대상이 코드 5 = 2026 명예의 훈장은 2025 황금 태엽과 다른 상품)."""
    _guard(t, data_before)
    if (t - 1) % 7 == 5:
        return None
    before = t if data_before is None else data_before
    c25 = {r["rnd"]: r["cut"] for r in rows if r["year"] == 2025}
    c26 = {r["rnd"]: r["cut"] for r in rows if r["year"] == 2026 and r["rnd"] < before}
    if t not in c25:
        return None
    hol = holiday_effect(rows, before)
    def adj(r):
        return PRIOR_QTY[0] * qty_log((r - 1) % 7) + hol * (is_holiday(2026, r) - is_holiday(2025, r))
    use = [s for s in c26 if s in c25 and (s - 1) % 7 != 5]      # 코드 5(태엽→훈장)는 비율 계산에서도 뺀다
    if not use:
        return None
    lr = {s: math.log(c26[s] / c25[s]) - adj(s) for s in use}
    early = [s for s in use if s in TICKET_SHORT]
    late = [s for s in use if s not in TICKET_SHORT]
    if early and late:
        # 늦은 회차 평균 ~ N(μ, σ²/n_l), 초반 회차 평균 ~ N(μ, σ²/n_e + τ²) (초반 공통 편향 τ) → 정밀도 가중
        var_r, tau2 = 2 * NOISE_FLOOR ** 2, PRIOR_EARLY[1] ** 2
        pe, pl = 1.0 / (var_r / len(early) + tau2), len(late) / var_r
        m = (pe * np.mean([lr[s] for s in early]) + pl * np.mean([lr[s] for s in late])) / (pe + pl)
    else:
        m = float(np.mean(list(lr.values())))
    return c25[t] * math.exp(m + adj(t))


def predict_final(rows, t, data_before=None):
    """최종 예측 = 통합 모델과 회차 매칭의 1:1 기하평균 (가중치는 고정, 튜닝하지 않음).
    회차 매칭을 쓸 수 없으면 통합 모델만. 오차폭은 통합 모델의 예측분포 폭.
    반환: (최종, 통합, 회차매칭 또는 None, log 오차폭). 2026 자료가 없으면 (None, None, None, None)."""
    _guard(t, data_before)
    a, _, sd = predict_auto(rows, t, data_before)
    if a is None:
        return None, None, None, None
    b = round_match(rows, t, data_before)
    return (a if b is None else math.sqrt(a * b)), a, b, sd


def pair_ratio(rows, t):
    """참고 진단선: 2025 에서 (t-1 상품 → t 상품) 쌍의 전날 대비 비율 × 2026 직전 실제 커트라인.
    예측에 섞지 않는다. 직전 실제값이 없거나 어느 한쪽이 코드 5(연도별 다른 상품)면 None."""
    if (t - 1) % 7 == 5 or (t - 2) % 7 == 5:
        return None
    c25 = {r["rnd"]: r["cut"] for r in rows if r["year"] == 2025}
    c26 = {r["rnd"]: r["cut"] for r in rows if r["year"] == 2026}
    if t - 1 not in c26:
        return None
    rs = [(u, c25[u] / c25[u - 1]) for u in range(((t - 1) % 7) + 1, LAST_ROUND + 1, 7) if u in c25 and u - 1 in c25]
    if not rs:
        return None
    v = np.array([r for _, r in rs])
    med, geo = float(np.median(v)), float(np.exp(np.log(v).mean()))
    return dict(prev=c26[t - 1], pairs=rs, median=med, geomean=geo, lo=float(v.min()), hi=float(v.max()),
                by_median=c26[t - 1] * med, by_geomean=c26[t - 1] * geo)


def metrics(recs):
    """recs: [(예측, 실제, log 오차폭)]. 평균 |log오차|, RMSE, 로그 커트라인 NLL, 50%·80% 구간 포함 수."""
    e = np.array([math.log(p / a) for p, a, _ in recs])
    sd = np.array([s for _, _, s in recs])
    nll = 0.5 * np.log(2 * math.pi * sd ** 2) + 0.5 * (e / sd) ** 2
    z = np.abs(e / sd)
    return dict(n=len(recs), mae=float(np.abs(e).mean()), rmse=float(math.sqrt((e ** 2).mean())), nll=float(nll.mean()),
                in50=int((z <= 0.674).sum()), in80=int((z <= 1.282).sum()))


def fmt_metrics(m):
    return (f"평균 |log오차| {m['mae']:.4f} · RMSE {m['rmse']:.4f} · NLL {m['nll']:+.4f} · "
            f"50% 구간 {m['in50']}/{m['n']} · 80% 구간 {m['in80']}/{m['n']}")


def walk_2025(rows, lo=14, hi=LAST_ROUND):
    """2025 워크포워드: 각 회차를 2025 의 이전 회차만으로 예측 (통합 모델). [(회차, 예측, 실제, 오차폭)]"""
    c25 = {r["rnd"]: r["cut"] for r in rows if r["year"] == 2025}
    out = []
    for t in range(lo, hi + 1):
        if t in c25:
            p, _, sd = predict_auto(rows, t, year=2025)
            if p is not None:
                out.append((t, p, c25[t], sd))
    return out


def main():
    rows = load()
    actual26 = {r["rnd"]: r["cut"] for r in rows if r["year"] == 2026}
    known = max(actual26)
    star = lambda t: "★" if (t - 1) % 7 in TARGET else " "
    fm = lambda v: "       -" if v is None else f"{v:>8,.0f}"
    out = [[1, f"{rdate(2026, 1):%Y-%m-%d}", PRIZE_2026[0], "Y", "검증", "", "", "", "", "", "", "", actual26.get(1, ""), ""]]

    print(f"[검증] 2026년 2~{known}회차 워크포워드 (각 회차를 그 이전 회차까지만 써서 예측)  ★=목표 상품")
    print("  ※ 이 회차들은 모형 구조를 정할 때 이미 본 자료라 독립 검증이 아닙니다.")
    print("회차 날짜   상품           최종예측     실제   |log오차|  오차폭  오차/오차폭   (통합 / 회차매칭)")
    recs = []
    for t in range(2, known + 1):
        p, pa, pb, sd = predict_final(rows, t)
        a = actual26[t]; e = math.log(p / a)
        recs.append((t, p, a, sd))
        print(f"{t:>3}{star(t)} {rdate(2026, t):%m/%d}  {PRIZE_2026[(t-1)%7]:<12} {p:>8,.0f} {a:>8,}    {abs(e):.3f}    {sd:.2f}    {e/sd:+.2f}     ({fm(pa)} /{fm(pb)})")
        out.append([t, f"{rdate(2026, t):%Y-%m-%d}", PRIZE_2026[(t - 1) % 7], "Y" if star(t) == "★" else "", "검증",
                    round(p), round(p * math.exp(-0.674 * sd)), round(p * math.exp(0.674 * sd)),
                    round(p * math.exp(-1.282 * sd)), round(p * math.exp(1.282 * sd)),
                    round(pa), "" if pb is None else round(pb), a, f"{abs(e):.4f}"])
    print("전체      : " + fmt_metrics(metrics([(p, a, s) for _, p, a, s in recs])))
    tg = [(p, a, s) for t, p, a, s in recs if (t - 1) % 7 in TARGET]
    if tg:
        print("목표 상품 : " + fmt_metrics(metrics(tg)))

    w25 = walk_2025(rows)
    print(f"\n[검증] 2025년 14~{LAST_ROUND}회차 워크포워드 (통합 모델, 2025 의 이전 회차만으로 적합, {len(w25)}회)")
    print("  ※ 2025 는 모형 구조를 고르는 데 쓴 자료라 독립 성능이 아닙니다.")
    print("전체      : " + fmt_metrics(metrics([(p, a, s) for _, p, a, s in w25])))

    beta, cov, s = fit(rows, known + 1)
    sdv = np.sqrt(np.diag(cov))
    print(f"\n[통합 모델 적합 결과] 2026년 1~{known}회차까지 사용, 회차 고유 잡음 s={s:.3f}")
    for i in (I_SLOPE_T, I_SLOPE_N, I_HOL, I_DSLOPE_T, I_DSLOPE_N, I_EARLY):
        print(f"  {COLS[i]:<18} {beta[i]:+.3f} ± {sdv[i]:.3f}")
    print(f"  공휴일·전날 효과 = {math.exp(beta[I_HOL])-1:+.1%}  (사전 +5% ± 10%)")
    print("  2026 상품 편차: " + ", ".join(f"{PRIZE_2026[c]} {beta[I_DEV0+c]:+.2f}" for c in range(7))
          + f"  (환불은 수량 효과 사전평균 {PRIOR_QTY[0]*qty_log(3):+.2f} 포함)")
    d = design_diag(rows, known + 1)
    print(f"  설계행렬: 관측 {d['n']}개, 열 {d['cols']}개 중 계수 {d['rank_X']} / 제약 반영 뒤 자유 모수 {d['free']}개 중 계수 {d['rank_free']} "
          f"(남는 {d['free']-d['rank_free']}개는 사전분포로 정해지는 2026 편차·초반 항), 사후 정밀도 조건수 {d['cond']:.2e} (척도 보정 {d['cond_scaled']:.1f})")

    nxt = known + 1
    part = [r["rnd"] for r in rows if r["year"] == 2025 and r["partial"]]
    global PARTIAL_W
    keep, sens = PARTIAL_W, []
    for wv in (0.0, 0.5, 1.0):
        PARTIAL_W = wv
        sens.append(predict_final(rows, nxt)[0])
    PARTIAL_W = keep
    print(f"  부분 수집·구간값 회차(2025 {', '.join(map(str, part))}회, 커트라인이 하한이거나 구간 중간값): 가중치 0 / 0.5 / 1 일 때 "
          f"{nxt}회차 예측 {sens[0]:,.0f} / {sens[1]:,.0f} / {sens[2]:,.0f}")
    pr = pair_ratio(rows, nxt)
    print(f"\n[참고 진단선] {nxt}회차 — 예측에는 섞지 않음")
    if pr is None:
        print("  상품 쌍 비율: 해당 없음 (직전 실제값 없음 또는 코드 5 포함)")
    else:
        print(f"  2025 {PRIZE_2025[(nxt-2)%7]} → {PRIZE_2025[(nxt-1)%7]} 전날 대비 비율: "
              + ", ".join(f"{u}회 {r:.2f}" for u, r in pr["pairs"])
              + f" → 중앙 {pr['median']:.2f}, 기하평균 {pr['geomean']:.2f} (범위 {pr['lo']:.2f}~{pr['hi']:.2f})")
        print(f"  직전 실제 {pr['prev']:,} × 중앙 {pr['median']:.2f} = {pr['by_median']:,.0f}  /  × 기하평균 {pr['geomean']:.2f} = {pr['by_geomean']:,.0f}"
              f"  (범위 {pr['prev']*pr['lo']:,.0f}~{pr['prev']*pr['hi']:,.0f})")

    print(f"\n[예측] 2026년 {known+1}~{LAST_ROUND}회차 목표 상품 (현재 {known}회차까지의 자료 기준, 새 결과가 들어오면 다시 계산)")
    print("회차 날짜   상품                  최종예측     50% 구간            80% 구간         오차폭  (통합 / 회차매칭)   비고")
    for t in range(known + 1, LAST_ROUND + 1):
        p, pa, pb, sd = predict_final(rows, t, data_before=known + 1)
        lo5, hi5 = p * math.exp(-0.674 * sd), p * math.exp(0.674 * sd)
        lo8, hi8 = p * math.exp(-1.282 * sd), p * math.exp(1.282 * sd)
        out.append([t, f"{rdate(2026, t):%Y-%m-%d}", PRIZE_2026[(t - 1) % 7], "Y" if star(t) == "★" else "", "예측",
                    round(p), round(lo5), round(hi5), round(lo8), round(hi8),
                    round(pa), "" if pb is None else round(pb), "", ""])
        if star(t) == "★":
            note = "공휴일·전날" if is_holiday(2026, t) else ""
            print(f"{t:>3}  {rdate(2026, t):%m/%d}  {PRIZE_2026[(t-1)%7]:<14} {p:>8,.0f}   {lo5:>7,.0f} ~ {hi5:>7,.0f}   {lo8:>7,.0f} ~ {hi8:>7,.0f}   {sd:.2f}  ({fm(pa)} /{fm(pb)})  {note}")

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["회차", "날짜", "상품", "목표", "구분", "최종예측", "50%하한", "50%상한", "80%하한", "80%상한",
                     "통합모델", "회차매칭", "실제", "abs_log_err"])
        wr.writerows(out)
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
