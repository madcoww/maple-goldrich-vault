"""번호 인기 모형 ρ(x) (v5.1, 2026-12-30 개정. 이전 판: backup_20261230_v5/ (v5), backup_20261227_v4/ (v4)).

같은 위치(커트라인 대비)라도 번호의 숫자 구성에 따라 사람이 몰리는 정도가 다르다.
  ρ(x) = 그 번호에 몰리는 인원 / 같은 위치 평균 인원      (1 = 평균, 작을수록 한산)
  내 당첨확률 P0(x) = exp(-ρ(x) · λ)                     (λ = 그 위치의 평균 응모 인원, λ>1 가정)

v5 모형 — 바닥이 있는 혼합 + 정확 포아송 식
  ρ(x) = π + (1 − π) · exp(η(x))
    한 번호에 몰리는 인원의 포아송 강도를 '번호 무늬와 무관한 성분' π·λ 와 '무늬를 따르는 성분' (1−π)·exp(η)·λ 의 합으로 둔다.
    π 는 이 강도 합에서 바닥을 정하는 모수다. 당첨 목록에서 직접 잰 '무작위 응모자의 비율'이 아니라, 단독 당첨 비율이
    가장 잘 맞도록 고른 값이다. 이 식에서는 아무리 한산한 번호도 ρ 가 π 아래로 내려가지 않는다.
  η(x) = HT[백,십] + TU[십,일] + REP[반복 구조 12범주] + TH[천,백]
  단독 당첨 기대 = e_x · ρ · exp(−(ρ − 1) · λ_x)            (ρλ·e^(−ρλ) 를 위치 평균 λ·e^(−λ) 로 나눈 정확한 식)
    '정확'은 v4 의 1차 근사식과 구분하는 말이다. 적합할 때 λ 는 0.05 단위로 묶어 집계하므로, 묶은 λ 에서의 포아송 식이다.
  e_x = 회차별 국소선형 평활로 구한 위치 밀도, λ_x = λe^-λ = e_x 의 λ>1 해

v4 와 달라진 점
  - 1차 근사식(ln 비율 ≈ −(λ−1)θ, ρ = 1 + 0.9θ) → 위의 정확한 식과 바닥 π
  - 천×백 자리 표 TH 추가. 천 단위 무늬가 위치 밀도에 흡수되지 않도록 적합용 위치 밀도는 넓게 평활한다 (BW_FIT)
  - 쏠림 배수 상향: 이전 최대 1.20 → 1.50, 같은 상품 지난번 1.12 → 1.20, 직전 회차 1.06 → 1.05

v5 와 달라진 점 (v5.1) — 반복 구조 범주 10 → 12개. 그 밖의 식·설정값(π, 릿지, 띠폭, 쏠림 배수)은 v5 그대로다
  - 끝 세 자리가 0X0 꼴(백=0·일=0)인 번호를 '일=백 1쌍'·'떨어진 반복 2쌍 이상' 범주에서 떼어 따로 둔다 (범주 10·11).
  - 까닭: v5 는 0X0 에 HT[0,X] + TU[X,0] + REP[일=백] 을 그대로 더해 ρ 를 바닥 근처(0.78~0.80)로 보았지만, 실제로는
    평균 번호와 비슷하게 몰렸다. v5 의 0X0 예측 단독 수 대비 관측은 2025 워크포워드 0.57 (90/156.7), 2026 8~13회 0.50 (40/80.7).
    떼어 낸 범주의 계수는 0 근처(−0.15)로 적합된다. 0 이 되풀이되는 것은 '떨어진 반복'의 한산함을 갖지 않는다는 뜻이다.
  - 효과는 작다. 순차 검증 단독번호 로그손실: 2025 14~35회 0.080101 → 0.080077, 2026 2~7회 0.138882 → 0.138823,
    2026 8~13회 0.119837 → 0.119812 (6회 모두 낮아짐). 8~13회의 상위 1% 관측÷예측은 0.72 → 0.76 으로 거의 그대로다.
    추천 15장이 실제 단독번호와 더 많이 겹친다는 증거는 없다 (2026 8~13회 4 → 5개, 구분되지 않음).
  - 구조를 고르는 데는 2025 14~35회와 2026 2~7회만 썼다 (2026 8회차 이후는 고른 뒤 채점만).

설정값을 정한 방법 (2025 와 2026 1~7회차만 사용. 2026 8회차 이후 자료로는 조정하지 않았다)
  한 해로 적합해 다른 해를 채점하는 것을 두 방향으로 했다. 규칙: 가장 덜 몰린다고 본 상위 1% 번호의
  관측÷예측이 두 방향 모두 0.85 이상인 구성 중에서 표본 밖 로그가능도 합이 가장 큰 것.
    표 3개(HT+TU+REP) π=0.6      로그가능도 4,526  관측÷예측 0.91 / 0.93   ← 대조 구성 (fit_rho(..., use_th=False, pi=0.6))
    + TH, π=0.6                  5,122             0.76 / 0.69   (낙관 재발)
    + TH, π=0.6 + 교차 적합 보정   5,018~5,156       0.77~0.86 / 0.65~0.79   (두 기울기·포화 보정 모두 미달)
    + TH, π=0.7                  5,137             0.84 / 0.82
    + TH, π=0.75                 5,045             0.91 / 0.88   ← 채택
    + TH, π=0.8                  4,828             1.00 / 0.98
  그래서 별도의 꼬리 보정 없이 바닥 π 를 0.75 로 둔다.
  위 수치는 2025 의 부분 수집 3회(4·8·32회)까지 넣은 31회차 기준이다. 운영 적합과 같은 완전 수집 28회차 기준으로 다시 계산하면
  채택 구성은 4,702 / 0.95 / 0.89, 대조 구성은 4,206 / 0.94 / 0.94 이고, 같은 규칙으로 같은 구성이 선택된다.
  여기서 '상위 1%' 는 λ 수준별로 관측 합에 맞춘 뒤 기대밀도 질량 기준 하위 1% 다 (compare_winprob 의 사후 보정비와 정의가 다르다).

무누수 규칙
  fit_rho(2026, t) 는 2025 회차 + 2026 의 t 이전 회차만 쓴다.
  fit_rho(2025, t) 는 2025 의 t 이전 회차만 쓴다 (2025 워크포워드 검증용).
  계수를 파일로 저장하지 않고 호출할 때마다 자료에서 적합한다 (같은 회차 집합은 메모리에 캐시).

포함 기준 — 당첨번호가 정원(2025 500개, 2026 1,000개)만큼 다 모인 회차만 쓴다
  부분 수집 회차(2025 4·8·32회: 475·482·495개)는 목록의 최댓값을 커트라인으로 보고 빠진 번호를 '단독 아님'으로
  취급하게 되어 치우친다. 그래서 ρ 적합과 위치 분포 계산에서 뺀다 (커트라인 회귀에서는 가중치 0.5 로 쓴다).

캐시 — 자료 파일의 (수정 시각, 크기) 를 캐시 열쇠에 넣는다. 같은 프로세스 안에서 wins*.json 이 바뀌면 다시 읽고 다시 적합한다.

한계: P0 는 관측되지 않는다. 검증된 것은 '단독 당첨 비율'이고 P0 는 포아송 구조 가정으로 환산한 값이다.
"""
import json, math
from functools import lru_cache
from pathlib import Path
import numpy as np

VERSION = "v5.1"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FULL = {2025: 500, 2026: 1000}  # 회차당 당첨 정원. 이만큼 다 모인 회차만 적합·분포 계산에 쓴다

PI = 0.75                       # 바닥 모수: 포아송 강도 합에서 무늬와 무관한 성분의 몫 (직접 잰 참가자 비율이 아님)
USE_TH = True                   # 천×백 자리 표 사용
RIDGE = 20.0                    # 모든 계수의 릿지
ALT = dict(use_th=False, pi=0.6)  # 대조 구성 (표 3개, 바닥 0.6). compare_winprob 에서 나란히 본다
BW_FIT = 1500.0                 # 적합용 위치 밀도 띠폭(정수 개수). 천 단위 무늬를 위치 밀도가 먹지 않게 넓게 잡는다
BW_EVAL = 400.0                 # 사후 진단용 위치 밀도 띠폭 (compare_winprob 의 '사후 위치 기대')
STEP = 50                       # 평활 묶음 크기
E_MIN, E_MAX = 2e-4, 0.36       # 평활 밀도 범위 (E_MAX 는 1/e 바로 아래)
U_STEP, U_LEVELS = 0.05, 240    # (λ−1) 을 0.05 단위로 묶어 집계
MIN_ROUNDS = 3                  # 이보다 적은 회차로는 적합하지 않고 ρ=1 을 돌려준다
X_MIN = 1000                    # 1000 미만 번호는 적합·추천에서 제외

PAIRS = [(0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (2, 4)]     # 떨어진 자리 쌍 (10^k 자리 번호)
REP_NAMES = ["기준(모두 다름 등)", "일=백 1쌍 (0 아님)", "일=천 1쌍", "일=만 1쌍", "십=천 1쌍", "십=만 1쌍", "백=만 1쌍",
             "떨어진 반복 2쌍 이상 (일=백=0 제외)", "백=천 붙음", "그 밖의 붙은 반복",
             "일=백=0 1쌍 (0X0)", "떨어진 반복 2쌍 이상 중 일=백=0"]      # 10·11 은 v5.1 에서 1·7 에서 떼어 낸 범주
N_REP = len(REP_NAMES)

# 쏠림 구간: 기준 커트라인의 0.90~1.00배에 ρ 배수.
# 한 해로 추정한 배수(이전 최대 1.43~1.57, 같은 상품 1.12~1.23, 직전 1.04~1.07)를 다른 해에 써도 구간 안 로그손실이 낮아졌다.
HERD_ZONE = (0.90, 1.00)
HERD_MULT = {"prev_max": 1.50, "same_prod": 1.20, "prev_cut": 1.05}
MEME_LAST4 = (2580, 1004, 8282, 4860, 1234, 4321, 0, 7777)

# 계수 배치: HT 100 + TU 100 + REP 12 + TH 100 (TH 를 쓰지 않는 구성에서는 TH 칸이 0 으로 남는다)
O_HT, O_TU, O_REP = 0, 100, 200
O_TH = O_REP + N_REP
N_PAR = O_TH + 100


# ---------------------------------------------------------------- 자료
def _sig(year):
    """자료 파일의 (수정 시각, 크기). 캐시 열쇠에 넣어 파일이 바뀌면 다시 읽게 한다."""
    st = (DATA_DIR / f"wins{year}.json").stat()
    return st.st_mtime_ns, st.st_size


@lru_cache(maxsize=None)
def _load_wins(year, sig):
    g = json.load(open(DATA_DIR / f"wins{year}.json", encoding="utf-8"))["gold"]
    return {i + 1: np.array(sorted(w), dtype=np.int64) for i, w in enumerate(g) if w}


def load_wins(year):
    """{회차: 정렬된 당첨번호 배열}. 번호가 없는 회차는 뺀다. (부분 수집 회차도 들어 있다)"""
    return _load_wins(year, _sig(year))


def complete_rounds(year):
    """당첨번호가 정원만큼 다 모인 회차 목록."""
    return [r for r, w in sorted(load_wins(year).items()) if len(w) >= FULL[year]]


def partial_rounds(year):
    """번호는 있지만 정원에 못 미치는 회차 목록 (ρ 적합·위치 분포에서 제외)."""
    return [r for r, w in sorted(load_wins(year).items()) if len(w) < FULL[year]]


_F_GRID = np.linspace(1e-6, 1 / math.e, 6000)


def _lam_of_f_scalar(f):
    lo, hi = 1.0, 40.0
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if m * math.exp(-m) > f else (lo, m)
    return lo


_L_GRID = np.array([_lam_of_f_scalar(f) for f in _F_GRID])


def lam_high(f):
    """λe^-λ = f 의 λ ≥ 1 해 (배열 가능). f ≥ 1/e 이면 1."""
    return np.interp(np.clip(f, _F_GRID[0], _F_GRID[-1]), _F_GRID, _L_GRID)


def _smooth_density(win, c, bw):
    """정수 1..n(=STEP 의 배수) 에 대한 위치 밀도. 국소선형이라 커트라인 끝에서도 기울기를 따라간다."""
    nb = c // STEP
    k = win[1:nb * STEP + 1].reshape(nb, STEP).sum(1) / STEP
    xc = (np.arange(nb) + 0.5) * STEP
    out = np.zeros(nb)
    span = int(4 * bw / STEP)
    for j in range(nb):
        lo, hi = max(0, j - span), min(nb, j + span + 1)
        d = xc[lo:hi] - xc[j]
        w = np.exp(-0.5 * (d / bw) ** 2)
        X = np.c_[np.ones(hi - lo), d]
        A = X.T @ (X * w[:, None])
        out[j] = np.linalg.solve(A + 1e-9 * np.eye(2), X.T @ (w * k[lo:hi]))[0]
    return np.clip(out, E_MIN, E_MAX), nb


# ---------------------------------------------------------------- 번호 특성
def cat_of(xs):
    """반복 구조 범주 0~11 (REP_NAMES). 붙은 자리 반복이 있으면 8(백=천) 또는 9, 없으면 떨어진 자리 쌍 개수로 나눈다.
    그중 일=백 반복이 0 인 번호(끝 세 자리 0X0)는 '일=백 1쌍'(1) → 10, '떨어진 반복 2쌍 이상'(7) → 11 로 떼어 낸다 (v5.1)."""
    xs = np.atleast_1d(np.asarray(xs, dtype=np.int64))
    nd = np.where(xs > 0, np.floor(np.log10(np.maximum(xs, 1))).astype(int) + 1, 1)
    d = [(xs // 10 ** k) % 10 for k in range(7)]
    adj_any = np.zeros(len(xs), bool)
    for k in range(6):
        adj_any |= (nd > k + 1) & (d[k] == d[k + 1])
    adj2 = (nd > 3) & (d[2] == d[3])
    cnt = np.zeros(len(xs), int)
    first = np.full(len(xs), -1)
    for i, (a, b) in enumerate(PAIRS):
        m = (nd > b) & (d[a] == d[b])
        first = np.where(m & (first < 0), i, first)
        cnt += m
    cat = np.where(adj_any, np.where(adj2, 8, 9), np.where(cnt == 0, 0, np.where(cnt == 1, 1 + first, 7)))
    zero = (d[0] == 0) & (d[2] == 0)                                 # 일=백 반복이 0 (끝 세 자리 0X0)
    cat = np.where(zero & (cat == 1), 10, np.where(zero & (cat == 7), 11, cat))
    return np.where(xs < X_MIN, 0, cat)


def is_excluded(xs):
    """두 해 모두에서 사람이 몰린 것이 확인된 무늬만 뺀다. (5·10·50·100의 배수, 소수, 전날 당첨번호는 빼지 않는다)"""
    xs = np.atleast_1d(np.asarray(xs, dtype=np.int64))
    l3, l4 = xs % 1000, xs % 10000
    d0, d1, d2, d3 = xs % 10, (xs // 10) % 10, (xs // 100) % 10, (xs // 1000) % 10
    ex = xs < X_MIN
    ex |= (d0 == d1) & (d1 == d2)                                    # 끝 3자리 이상 같은 숫자 (모든 자리 같은 수 포함)
    ex |= ((d1 == d0 - 1) & (d2 == d0 - 2)) | ((d1 == d0 + 1) & (d2 == d0 + 2))   # 끝 3자리 연속 오름/내림
    ex |= (d3 == d2) & (d1 == d0) & (d2 != d1)                       # 끝 4자리 AABB
    mm, dd = l4 // 100, l4 % 100
    ex |= (mm >= 1) & (mm <= 12) & (dd >= 1) & (dd <= 31)            # 끝 4자리가 날짜(MMDD)
    ex |= (l3 >= 1) & (l3 <= 15)                                     # 천 단위 바로 위
    ex |= l3 == 0                                                    # 1,000의 배수
    ex |= np.isin(l4, MEME_LAST4)                                    # 키패드·밈
    return ex


def herding_mult(xs, prev_max=None, same_prod=None, prev_cut=None):
    """쏠림 구간의 ρ 배수 (겹치면 가장 큰 값). 기준값이 None 이면 그 항은 건너뛴다."""
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    m = np.ones(len(xs))
    for name, a in (("prev_max", prev_max), ("same_prod", same_prod), ("prev_cut", prev_cut)):
        if a:
            m = np.where((xs >= HERD_ZONE[0] * a) & (xs <= HERD_ZONE[1] * a), np.maximum(m, HERD_MULT[name]), m)
    return m


def anchors(cuts, t):
    """{회차: 커트라인}(같은 해) 에서 t 회차의 쏠림 기준값. t 이전 회차만 본다."""
    prev = {s: c for s, c in cuts.items() if s < t}
    return dict(prev_max=max(prev.values()) if prev else None, same_prod=prev.get(t - 7), prev_cut=prev.get(t - 1))


def _index(xs):
    """번호 → 계수 위치 4개 (HT, TU, REP, TH)."""
    xs = np.atleast_1d(np.asarray(xs, dtype=np.int64))
    d0, d1, d2, d3 = xs % 10, (xs // 10) % 10, (xs // 100) % 10, (xs // 1000) % 10
    return O_HT + d2 * 10 + d1, O_TU + d1 * 10 + d0, O_REP + cat_of(xs), O_TH + d3 * 10 + d2


# ---------------------------------------------------------------- 회차별 배열
def round_arrays(year, rnd, bw=BW_EVAL):
    """한 회차의 번호별 배열 (x ≥ 1000): 번호, 단독 당첨 여부, 위치 밀도 e, (λ−1). 그 회차 자신의 자료로 만든다.
    기본 띠폭은 사후 진단용(BW_EVAL). 적합에는 BW_FIT 을 쓴다."""
    return _round_arrays(year, rnd, _sig(year), float(bw))


@lru_cache(maxsize=None)
def _round_arrays(year, rnd, sig, bw):
    w = _load_wins(year, sig)[rnd]
    c = int(w[-1])
    win = np.zeros(c + 1)
    win[w] = 1
    sm, nb = _smooth_density(win, c, bw)
    n = nb * STEP
    x = np.arange(1, n + 1)
    o = win[1:n + 1]
    e = np.repeat(sm, STEP)
    e = np.clip(e * o.sum() / e.sum(), 1e-5, E_MAX)
    u = lam_high(e) - 1
    m = x >= X_MIN
    return x[m], o[m], e[m], u[m]


@lru_cache(maxsize=None)
def _round_cells(year, rnd, sig):
    """한 회차의 충분통계 (적합용, 띠폭 BW_FIT): 칸 = (λ−1) 수준 × 끝 네 자리 × 반복 범주. 반환: (칸 번호, 관측, 기대)."""
    x, o, e, u = _round_arrays(year, rnd, sig, BW_FIT)
    lv = np.clip(np.round(u / U_STEP).astype(np.int64), 0, U_LEVELS - 1)
    key = (lv * 10000 + x % 10000) * 100 + cat_of(x)
    uk, inv = np.unique(key, return_inverse=True)
    return uk, np.bincount(inv, weights=o), np.bincount(inv, weights=e)


def _cells(rounds, sig):
    """여러 회차의 충분통계를 합친다. 반환: dict(o, e, lam, cols)."""
    parts = [_round_cells(y, r, sig[y]) for y, r in rounds]
    uk, inv = np.unique(np.concatenate([p[0] for p in parts]), return_inverse=True)
    o = np.bincount(inv, weights=np.concatenate([p[1] for p in parts]))
    e = np.bincount(inv, weights=np.concatenate([p[2] for p in parts]))
    lv, e4, cat = uk // 1000000, (uk // 100) % 10000, uk % 100
    d0, d1, d2, d3 = e4 % 10, (e4 // 10) % 10, (e4 // 100) % 10, e4 // 1000
    cols = [O_HT + d2 * 10 + d1, O_TU + d1 * 10 + d0, O_REP + cat, O_TH + d3 * 10 + d2]
    return dict(o=o, e=e, lam=1.0 + lv * U_STEP, cols=cols)


# ---------------------------------------------------------------- 적합
def _newton(c, use_th, pi):
    """혼합 바닥 + 포아송 가능도의 피셔 채점(반복 가중 최소제곱). 반환: 계수 벡터.
    H 는 관측 헤시안이 아니라 피셔 정보(기대 정보)이고, 0.05 단위로 묶은 λ 칸에서 계산한다."""
    cols = c["cols"] if use_th else c["cols"][:3]
    lam, o, e = c["lam"], c["o"], c["e"]
    eta = np.zeros(N_PAR)
    rd = np.full(N_PAR, RIDGE)
    rd[O_REP] = 1e12                                   # 기준 범주는 0 으로 고정
    for _ in range(80):
        ex = np.exp(np.clip(sum(eta[k] for k in cols), -8, 8))
        rho = pi + (1 - pi) * ex
        g = (1 / rho - lam) * (1 - pi) * ex            # d ln(기대) / dη
        mu = e * np.exp(np.clip(np.log(rho) - (rho - 1) * lam, -30, 30))
        res, wv = (o - mu) * g, mu * g * g
        grad = sum(np.bincount(k, weights=res, minlength=N_PAR) for k in cols) - rd * eta
        H = np.zeros((N_PAR, N_PAR))
        for a in cols:
            for b in cols:
                H += np.bincount(a * N_PAR + b, weights=wv, minlength=N_PAR * N_PAR).reshape(N_PAR, N_PAR)
        step = np.clip(np.linalg.solve(H + np.diag(rd), grad), -0.5, 0.5)
        eta += step
        if np.abs(step).max() < 1e-6:
            break
    return eta


class RhoModel:
    def __init__(self, eta, pi, use_th, rounds, n_win):
        self.eta, self.pi, self.use_th = eta, pi, use_th  # 계수 벡터, 바닥, 천×백 표 사용 여부
        self.rounds, self.n_win = rounds, n_win          # 적합에 쓴 (연도, 회차) 목록, 당첨번호 수

    def eta_of(self, xs):
        i = _index(xs)
        h = self.eta[i[0]] + self.eta[i[1]] + self.eta[i[2]]
        return h + self.eta[i[3]] if self.use_th else h

    def rho(self, xs):
        return self.pi + (1 - self.pi) * np.exp(np.clip(self.eta_of(xs), -8, 8))


def training_rounds(year=2026, before_rnd=None, complete_only=True):
    """적합에 쓸 (연도, 회차) 목록. 2026 → 2025 + 2026 의 before_rnd 이전 / 2025 → 2025 의 before_rnd 이전.
    기본은 완전 수집 회차만. complete_only=False 는 부분 수집 회차까지 넣는 민감도 확인용."""
    lim = 10 ** 9 if before_rnd is None else before_rnd
    pick = complete_rounds if complete_only else (lambda y: sorted(load_wins(y)))
    out = []
    if year == 2026:
        out += [(2025, r) for r in pick(2025)]
    out += [(year, r) for r in pick(year) if r < lim]
    return tuple(out)


@lru_cache(maxsize=None)
def _fit(rounds, sigs, use_th, pi):
    if len(rounds) < MIN_ROUNDS:
        return RhoModel(np.zeros(N_PAR), pi, use_th, rounds, 0)
    c = _cells(rounds, dict(sigs))
    return RhoModel(_newton(c, use_th, pi), pi, use_th, rounds, int(c["o"].sum()))


def fit_rho(year=2026, before_rnd=None, complete_only=True, use_th=USE_TH, pi=PI):
    """ρ 모형. before_rnd 회차를 예측할 때는 그 이전 회차만 쓴다 (training_rounds 참조).
    use_th, pi 를 주면 다른 구성으로 적합한다 (대조용: **ALT)."""
    rounds = training_rounds(year, before_rnd, complete_only)
    return _fit(rounds, tuple((y, _sig(y)) for y in sorted({y for y, _ in rounds})), bool(use_th), float(pi))


if __name__ == "__main__":
    import time
    print(f"구조: ρ = {PI} + {1 - PI:.2f}·exp(η), η = HT + TU + REP" + (" + TH" if USE_TH else "") + f" | 릿지 {RIDGE:g} | 적합용 위치 밀도 띠폭 {BW_FIT:g}")
    for y in (2025, 2026):
        p = partial_rounds(y)
        print(f"{y}: 완전 수집 {len(complete_rounds(y))}회차 사용" + (f", 부분 수집 {', '.join(map(str, p))}회차 제외" if p else ", 부분 수집 없음"))
    last = max(load_wins(2026))
    xs = np.arange(10000, 60000)
    xs = xs[~is_excluded(xs)]
    for y, t in ((2026, last + 1), (2026, 8), (2025, 14)):
        for label, kw in (("채택 구성", {}), ("대조 구성", ALT)):
            t0 = time.time()
            m = fit_rho(y, t, **kw)
            r = m.rho(xs)
            print(f"fit_rho({y}, {t}) {label}: 회차 {len(m.rounds)}개, 당첨번호 {m.n_win:,}개 | 5자리 ρ 평균 {r.mean():.3f}, 최저 {r.min():.2f}, "
                  f"하위 1% {np.quantile(r, .01):.2f}, 하위 5% {np.quantile(r, .05):.2f}, 상위 5% {np.quantile(r, .95):.2f}  [{time.time() - t0:.0f}초]")
    print("제외 비율(10000~59999):", f"{is_excluded(np.arange(10000, 60000)).mean():.1%}")
