"""t회차 추천 15장과 당첨확률 추정 (v5.1, 2026-12-30. 이전 판: backup_20261230_v5/ (v5), backup_20261227_v4/ (v4)).

v4 → v5: 번호 인기 모형 ρ 와 쏠림 배수만 바뀌었다 (rho_model.py 설명 참조). 커트라인 예측, 위치 분포, 후보·선택 방식,
사전 기록 규칙은 v4 그대로다.
v5 → v5.1: 번호 인기 모형 ρ 의 반복 구조 범주만 10 → 12개로 바뀌었다 (끝 세 자리 0X0 을 따로 둔다. rho_model.py 설명 참조).
이 파일의 계산은 v5 그대로이고, 아래 설명에서 'v5' 라고 한 것은 v5.1 에도 그대로 해당한다.

사용법: py report.py [회차] [--freeze] [--force] [--settle]
  회차를 생략하면 2026년 다음 회차.
  --freeze  결과 발표 전에 예측과 추천 15장을 frozen_test.csv / frozen_picks.csv 에 기록
            · 같은 회차·모델이 이미 있으면 거부하고, --force 를 붙여야 추가된다 (--force 는 이 중복 검사만 건너뛴다)
            · 결과가 이미 나온 회차(cutlines.csv 또는 wins2026.json 에 있는 회차 이하)는 --force 로도 기록할 수 없다
  --settle  결과가 나온 회차의 frozen_picks.csv 에 실제 커트라인과 '커트라인 이내 개수'를 채운다 (실제 당첨 여부는 직접 적는다)

당첨확률 계산 — 모두 '포아송 구조 모형 추정치'다 (가정 기반, 관측 당첨률이 아님)
- 커트라인 c 는 모델 예측을 중심으로 한 로그정규분포 (폭 = 모델의 예측분포 폭, 하한 0.20). 분위수 1,024개로 계산 (난수 없음)
- 번호 x 가 커트라인 안쪽(x ≤ c)이면, 그 번호를 아무도 안 골랐을 확률 P0 = exp(−ρ(x)·λ(x/c)) 만큼 당첨
  · λ: 이전 회차에서 커트라인 대비 위치 구간별 '한 명만 고른 숫자 비율' f 를 재고 λe^-λ = f 의 λ>1 해로 역산
    (당첨 목록만으로는 '아무도 안 고름'과 '여럿이 고름'을 구분할 수 없다. λ>1 은 가정이며, 근거는 f 가 어느 구간에서도
     1/e 에 닿지 않는다는 점과 번호 인기 효과가 (λ−1) 에 비례해 커진다는 점이다)
  · ρ(x): 번호의 숫자 구성에 따른 인기 배수 (rho_model.py, 예측 회차 이전 자료로만 적합).
    v5 는 바닥이 있는 혼합 모형이라 아무리 한산한 번호도 평균의 π(=0.75)배 아래로는 내려가지 않는다.
- 15장 확률은 커트라인을 공유하므로 독립으로 곱하지 않고, c 분위수마다 같이 계산해 평균
- 후보: 커트라인 분포 0.5%~99.5% 범위의 모든 정수에서 과밀 무늬를 빼고, 20칸 구간마다 ρ 가 가장 낮은 2개
- 선택: 탐욕 선택 뒤 1개 교체 개선, 번호 사이 간격 20 이상 (이웃 번호는 함께 당첨·낙첨되는 경향이 있어 붙이면 손해),
  같은 끝 세 자리는 3장까지 (ρ 가 가장 낮게 추정된 끝자리는 운 좋게 낮게 나온 것일 수 있어 한 끝자리에 몰아 담지 않는다)
- 위치 분포와 ρ 는 당첨번호가 정원만큼 다 모인 회차로만 계산한다 (부분 수집 2025 4·8·32회 제외. rho_model.py 참조)
- 15장 확률은 '커트라인이 주어지면 번호끼리 독립' 이라는 가정으로 계산한 중심값이다. 가정을 풀었을 때의 범위와,
  고혼잡 구간(λ ≥ 6.5)에서 번호 인기 효과를 덜 믿었을 때의 값을 함께 출력한다.
- 한계: 내가 응모해서 결과가 바뀌는 효과는 무시. 가장 낮은 ρ 를 골라 쓰므로 추정 확률은 낙관적일 수 있다.
  실제 당첨 여부는 결과 뒤에 직접 확인해 frozen_picks.csv 에 적어야 검증된다.
"""
import csv, hashlib, importlib.util, math, sys
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
import numpy as np
import vault_model as vm
import product_model as pm
import rho_model as rm

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen_test.csv"
PICKS = HERE / "frozen_picks.csv"
MODEL_NAME = "최종" + rm.VERSION            # 최종v5.1 (frozen_*.csv 의 모델 칸에 그대로 적힌다. 이전 기록의 '최종v5' 는 v5 로 낸 것)
NOTE = "포아송 구조 모형 추정치 (가정 기반, 관측 당첨률 아님)"

N_Q = 1024                                  # 커트라인 분포 분위수 개수
EDGES = [0.50, 0.70, 0.80, 0.90, 0.93, 0.96, 0.98, 1.00]
F_MAX = 0.36                                # λe^-λ 의 최댓값(1/e) 바로 아래. 넘으면 잘라 내고 출력에 알린다
GAP = 20                                    # 추천 번호 사이 최소 간격
BLOCK = 20                                  # 후보를 뽑는 구간 크기
PER_BLOCK = 2                               # 구간마다 남기는 후보 수 (ρ 낮은 순)
Q_RANGE = (0.005, 0.995)                    # 후보 범위: 커트라인 분포의 이 분위수 사이
X_MAX = 9_999_999                           # 응모 가능한 가장 큰 번호
HIGH_LAM = 6.5                              # 이 이상을 '고혼잡 구간'으로 보고 민감도를 따로 낸다
HIGH_KEEP = (1.0, 0.74, 0.0)                # 고혼잡 구간에서 번호 인기 효과를 남기는 비율. 0.74 = 교차 연도 검증의 고혼잡 층에서
                                            # 관측 배수가 예측 배수의 로그 기준 74% 였던 경우 (관측 3.12 대 예측 4.71)
N_PICK = 15
MAX_SAME_END3 = 3                           # 같은 끝 세 자리는 최대 3장. None 이면 제한 없음.
                                            # v5 에서 번호가 더 흩어지지만 끝 세 자리 단위의 못 잡은 공통 요인이 남아 있어 유지한다
PRIOR25_ROUNDS = 0.5                        # (선택 사항) 2025 같은 주차 분포를 섞을 때의 무게 = 2026 회차 0.5개분
# 아래 두 값은 compare_winprob.py 의 표본 밖 단독번호 로그손실(낮을수록 좋음)로 정했다. 잠정 기본값이다.
#  · 분포표 (v5 ρ 기준): 2026 2~7회 all 0.14143 / tgt2 0.14420 / prior25 0.14078. 2025 는 전년 자료가 없어 all 0.08072 / tgt2 0.08115.
#    기본값을 정한 뒤의 2026 8~10회(과거 순차 재생)에서는 all 0.11117 / tgt2 0.11257 / prior25 0.11278 로 prior25 가 가장 높았다 (3회뿐).
#    근거가 약하므로 회차가 더 쌓이면 다시 정한다.
#  · 쏠림 배수: 쏠림 구간 안 로그손실이 구 배수(1.20/1.12/1.06) → 새 배수(1.50/1.20/1.05)로 2025 0.05157 → 0.05013,
#    2026 2~7회 0.07834 → 0.07068. 2026 8~10회에서는 0.10875 → 0.10929 로 차이가 거의 없었다.
DENSITY_VARIANT = "prior25"                 # prior25: 목표 상품 회차만(2개 이상일 때) + 2025 같은 주차 분포를 약한 사전정보로 / tgt2: 사전정보 없이 / all: 이전 회차 전부
USE_HERDING = True                          # 쏠림 구간 ρ 배수 적용 여부

_Z = np.array([NormalDist().inv_cdf((i + 0.5) / N_Q) for i in range(N_Q)])


# ---------------------------------------------------------------- 커트라인 예측
def cutline_forecast(rows, year, t):
    """(예측, 통합, 회차매칭, log 오차폭). 2026 은 최종 모델, 2025 는 그 해 이전 회차만 쓰는 통합 모델."""
    if year == 2026:
        return vm.predict_final(rows, t)
    p, _, sd = vm.predict_auto(rows, t, year=year)
    return p, p, None, sd


def cut_quantiles(p, sd):
    return p * np.exp(sd * _Z)


# ---------------------------------------------------------------- 위치 구간 분포
def rounds_for(t, wins, year=2026, variant=None):
    """t회차 분포표에 쓸 과거 회차. 항상 t 이전 회차만, 당첨번호가 정원만큼 다 모인 회차만.
    반환: (구간 분포용 회차, 이전 회차 전체)."""
    variant = variant or DENSITY_VARIANT
    prev = sorted(s for s in wins if s < t and len(wins[s]) >= rm.FULL[year])    # 부분 수집 회차는 뺀다
    if year == 2026:
        late = [s for s in prev if s not in vm.TICKET_SHORT]   # 티켓 부족 회차(참여 적음)는 분포가 달라 뺀다
        if len(late) >= 2:
            prev = late
    if variant == "all":
        return prev, prev
    tg = [s for s in prev if (s - 1) % 7 in vm.TARGET]
    band = tg if ((t - 1) % 7 in vm.TARGET and len(tg) >= 2) else prev     # 목표 상품은 커트라인 근처에 더 몰린다
    return band, prev


def band_counts(rounds, wins):
    """구간별 (단독 당첨 수, 정수 개수). 커트라인 자신은 정의상 당첨이라 뺀다."""
    win, tot = np.zeros(len(EDGES)), np.zeros(len(EDGES))
    for s in rounds:
        w = np.asarray(wins[s]); c = int(w[-1]); a = 0
        for k, hi in enumerate(EDGES):
            b = int(hi * c)
            tot[k] += b - a
            win[k] += ((w > a) & (w <= b)).sum()
            a = b
        win[-1] -= 1; tot[-1] -= 1
    return win, tot


def density_table(t, wins, year=2026, variant=None):
    """반환: dict(f, lam, band, prev, clipped, note). lam[k] = 구간 k 의 평균 응모 인원(λ>1 해)."""
    variant = variant or DENSITY_VARIANT
    band, prev = rounds_for(t, wins, year, variant)
    if not band:
        return None
    win, tot = band_counts(band, wins)
    note = ""
    if variant == "prior25" and year == 2026:
        w25 = rm.load_wins(2025)
        wk, tgt = (t - 1) // 7, (t - 1) % 7 in vm.TARGET
        pr = [s for s in rm.complete_rounds(2025) if (s - 1) // 7 == wk and ((s - 1) % 7 in vm.TARGET) == tgt]
        if pr:
            pw, pt = band_counts(pr, w25)
            k = PRIOR25_ROUNDS * (tot.sum() / len(band)) / pt.sum()      # 2025 를 '2026 회차 0.5개분' 크기로 줄여 더한다
            win, tot = win + k * pw, tot + k * pt
            note = f" + 2025 {', '.join(map(str, pr))}회차(무게 {PRIOR25_ROUNDS})"
    f = win / tot
    clipped = [k for k in range(len(EDGES)) if f[k] > F_MAX]
    lam = rm.lam_high(np.minimum(f, F_MAX))
    return dict(f=f, lam=lam, band=band, prev=prev, clipped=clipped, note=note)


def band_index(r):
    return np.minimum(np.searchsorted(EDGES, r, side="left"), len(EDGES) - 1)


# ---------------------------------------------------------------- 확률
def p_matrix(xs, rho_eff, cs, lam):
    """[커트라인 분위수 × 번호] 당첨확률 = exp(−ρ·λ(x/c)), x > c 이면 0."""
    xs = np.asarray(xs, dtype=float)
    r = xs[None, :] / cs[:, None]
    return np.where(r <= 1.0, np.exp(-np.asarray(rho_eff)[None, :] * lam[band_index(r)]), 0.0)


def evaluate(xs, rho_eff, cs, lam):
    """(1장 평균 당첨확률, 15장 중 1장 이상). 포아송 구조 모형 추정치."""
    P = p_matrix(xs, rho_eff, cs, lam)
    return float(P.mean()), float((1 - np.prod(1 - P, axis=1)).mean())


def dependence_range(P):
    """번호 간 의존을 풀었을 때 '1장 이상' 확률의 범위. 커트라인 분포와 번호별 확률은 그대로 둔다.
    커트라인마다 하한 = 가장 큰 번호별 확률 (번호들이 완전히 함께 움직임), 상한 = 확률의 합 (서로 겹치지 않음, 1 이하)."""
    return float(P.max(1).mean()), float(np.minimum(1.0, P.sum(1)).mean())


def high_lambda_sensitivity(xs, rho_eff, cs, lam, keeps=HIGH_KEEP):
    """고혼잡 구간(λ ≥ HIGH_LAM)에서만 번호 인기 효과 (ρ−1) 를 keep 배로 줄였을 때 같은 번호들의 '1장 이상' 확률.
    반환: ([확률...], 커트라인 안쪽 경우 중 고혼잡 비중, 번호별 확률 합에서 고혼잡이 차지하는 비중)."""
    xs = np.asarray(xs, dtype=float)
    rho_eff = np.asarray(rho_eff)
    r = xs[None, :] / cs[:, None]
    L = lam[band_index(r)]
    inside, high = r <= 1.0, (r <= 1.0) & (L >= HIGH_LAM)
    out = []
    for k in keeps:
        rr = np.where(high, 1.0 + k * (rho_eff[None, :] - 1.0), rho_eff[None, :])
        P = np.where(inside, np.exp(-rr * L), 0.0)
        out.append(float((1 - np.prod(1 - P, axis=1)).mean()))
    P = np.where(inside, np.exp(-rho_eff[None, :] * L), 0.0)
    return out, float(high.sum() / max(inside.sum(), 1)), float(P[high].sum() / max(P.sum(), 1e-300))


def random_eval(lo, hi, model, anc, cs, lam, n=N_PICK, seed=0, size=6000):
    """lo~hi 균등 무작위 1장 확률과 n장(근사 독립) 1장 이상 확률, 평균 ρ. 무작위 표본 size 개로 계산."""
    xs = np.random.default_rng(seed).integers(lo, hi + 1, size)
    q = p_matrix(xs, rho_eff_of(xs, model, anc), cs, lam).mean(1)
    return float(q.mean()), float((1 - (1 - q) ** n).mean()), float(model.rho(xs).mean())


# ---------------------------------------------------------------- 후보·선택
def rho_eff_of(xs, model, anc, herding=None):
    herding = USE_HERDING if herding is None else herding
    r = model.rho(xs)
    return r * rm.herding_mult(xs, **anc) if (herding and anc) else r


def candidates(p, sd, model, anc, herding=None):
    """커트라인 분포 0.5%~99.5% 범위의 모든 정수 → 과밀 무늬 제외 → 20칸 구간마다 ρ 낮은 2개."""
    lo = max(rm.X_MIN, int(p * math.exp(sd * NormalDist().inv_cdf(Q_RANGE[0]))))
    hi = min(X_MAX, int(math.ceil(p * math.exp(sd * NormalDist().inv_cdf(Q_RANGE[1])))))
    xs = np.arange(lo, hi + 1)
    xs = xs[~rm.is_excluded(xs)]
    re = rho_eff_of(xs, model, anc, herding)
    order = np.lexsort((re, (xs - lo) // BLOCK))             # 구간별로 ρ 오름차순
    xs, re = xs[order], re[order]
    blk = (xs - lo) // BLOCK
    rank = np.arange(len(xs)) - np.searchsorted(blk, blk, side="left")
    keep = rank < PER_BLOCK
    o = np.argsort(xs[keep])
    return xs[keep][o], re[keep][o], (lo, hi)


def _allowed(cand, chosen, gap, cap):
    """이미 고른 번호들과 간격 ≥ gap 이고, 같은 끝 세 자리가 cap 장을 넘지 않는 후보."""
    ok = np.ones(len(cand), bool)
    for o in chosen:
        ok &= np.abs(cand - cand[o]) >= gap
    if cap and chosen:
        e3, n = np.unique(cand[chosen] % 1000, return_counts=True)
        ok &= ~np.isin(cand % 1000, e3[n >= cap])
    return ok


def pick15(cand, rho_c, cs, lam, k=N_PICK, gap=GAP, cap=MAX_SAME_END3, swap=True):
    """'k장 중 1장 이상' 추정 확률을 최대로 하는 번호 (탐욕 + 1개 교체 개선, 간격 ≥ gap, 같은 끝 세 자리 ≤ cap)."""
    P = p_matrix(cand, rho_c, cs, lam)
    miss, chosen = np.ones(len(cs)), []
    for _ in range(k):
        gain = (miss[:, None] * P).mean(0)
        gain[~_allowed(cand, chosen, gap, cap)] = -1.0
        j = int(gain.argmax())
        if gain[j] < 0:
            break
        chosen.append(j); miss *= 1 - P[:, j]
    for _ in range(10 if swap else 0):                        # 1개씩 바꿔 보며 나아지는 동안 반복
        improved = False
        for i in range(len(chosen)):
            others = chosen[:i] + chosen[i + 1:]
            miss_o = np.prod(1 - P[:, others], axis=1)
            val = 1 - (miss_o[:, None] * (1 - P)).mean(0)
            val[~_allowed(cand, others, gap, cap)] = -1.0
            j = int(val.argmax())
            if j != chosen[i] and val[j] > val[chosen[i]] + 1e-12:
                chosen[i], improved = j, True
        if not improved:
            break
    idx = sorted(chosen, key=lambda j: cand[j])
    return [int(cand[j]) for j in idx], np.array([rho_c[j] for j in idx])


_V3 = []


def _load_v3():
    """구 v3 선택기 (backup_20261224_v3/report.py). 비교용이라 없으면 건너뛴다."""
    if not _V3:
        p, m = HERE / "backup_20261224_v3" / "report.py", None
        if p.exists():
            keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # 백업 폴더에 캐시 파일을 만들지 않는다
            try:
                spec = importlib.util.spec_from_file_location("report_v3", p)
                m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            except Exception:
                m = None
            finally:
                sys.dont_write_bytecode = keep
        _V3.append(m)
    return _V3[0]


_V4 = []


def _load_v4():
    """구 v4 선택기 (backup_20261227_v4 의 rho_model.py 와 report.py). 비교용이라 없으면 건너뛴다.
    반환: (v4 report 모듈, v4 rho_model 모듈) 또는 None. v4 모듈의 기록 함수(freeze·settle·main)는 부르지 않는다."""
    if not _V4:
        d, out = HERE / "backup_20261227_v4", None
        if (d / "report.py").exists() and (d / "rho_model.py").exists():
            keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # 백업 폴더에 캐시 파일을 만들지 않는다
            cur = sys.modules.get("rho_model")
            try:
                spec = importlib.util.spec_from_file_location("rho_model_v4", d / "rho_model.py")
                rm4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm4)
                rm4.DATA_DIR = rm.DATA_DIR                # 백업 폴더 기준 경로 대신 실제 자료 폴더를 읽게 한다
                sys.modules["rho_model"] = rm4            # 백업 report.py 의 'import rho_model' 이 v4 를 가리키게 한다
                spec = importlib.util.spec_from_file_location("report_v4", d / "report.py")
                rp4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp4)
                out = (rp4, rm4)
            except Exception:
                out = None
            finally:
                if cur is not None:
                    sys.modules["rho_model"] = cur
                else:
                    sys.modules.pop("rho_model", None)
                sys.dont_write_bytecode = keep
        _V4.append(out)
    return _V4[0]


def v4_recommend(rows, t, year=2026):
    """구 v4 선택기의 추천 묶음 (t 이전 회차만 쓴다). 없으면 None."""
    v4 = _load_v4()
    return None if v4 is None else v4[0].recommend(rows, t, year, with_v3=False)


def v3_rounds(rp3, t, w, year=2026):
    """구 v3 선택기가 분포표에 쓰는 회차. 2026 은 v3 원래 함수 그대로(티켓 부족 1~3회 제외 규칙 포함).
    그 규칙은 2026 전용이므로 다른 해에는 적용하지 않는다 (목표 상품 회차 3개 이상이면 그것만 쓰는 v3 규칙은 유지)."""
    if year == 2026:
        return rp3.rounds_for(t, w)
    prev = sorted(s for s in w if s < t)
    tg = [s for s in prev if (s - 1) % 7 in vm.TARGET]
    return (tg if ((t - 1) % 7 in vm.TARGET and len(tg) >= 3) else prev), prev


def v3_picks(t, wins, cs, year=2026):
    """구 v3 방식(250 간격·끝자리 2개 후보, 끝자리 보정표)으로 고른 15장. t 이전 회차만 쓴다."""
    rp3 = _load_v3()
    if rp3 is None:
        return None
    w = {s: [int(v) for v in ws] for s, ws in wins.items() if s < t}
    band, prev = v3_rounds(rp3, t, w, year)
    if not band:
        return None
    return rp3.pick15(cs, rp3.win_table(band, prev, w))


# ---------------------------------------------------------------- 추천 묶음
def recommend(rows, t, year=2026, variant=None, herding=None, with_v3=True, with_v4=False, rho_kw=None):
    """t회차 추천에 필요한 것을 한 번에 계산. 예측 회차 이전 자료만 쓴다. 자료가 모자라면 None.
    rho_kw 를 주면 ρ 모형을 다른 구성으로 적합한다 (대조용: rm.ALT)."""
    wins = rm.load_wins(year)
    p, pa, pb, sd = cutline_forecast(rows, year, t)
    tab = density_table(t, wins, year, variant)
    if p is None or tab is None:
        return None
    cuts = {r["rnd"]: r["cut"] for r in rows if r["year"] == year and r["rnd"] < t}
    anc = rm.anchors(cuts, t)
    model = rm.fit_rho(year, t, **(rho_kw or {}))
    cs = cut_quantiles(p, sd)
    cand, rho_c, rng = candidates(p, sd, model, anc, herding)
    picks, rho_p = pick15(cand, rho_c, cs, tab["lam"])
    out = dict(t=t, year=year, p=p, pa=pa, pb=pb, sd=sd, tab=tab, anc=anc, model=model, cs=cs, cand=cand, rho_c=rho_c,
               range=rng, picks=picks, rho_eff=rho_p, rho=model.rho(picks), wins=wins)
    out["m1"], out["m15"] = evaluate(picks, rho_p, cs, tab["lam"])
    if with_v3:
        out["v3"] = v3_picks(t, wins, cs, year)
    if with_v4:
        r4 = v4_recommend(rows, t, year)
        out["v4"] = None if r4 is None else r4["picks"]
        out["v4_m15"] = None if r4 is None else r4["m15"]
    return out


# ---------------------------------------------------------------- 기록
def data_sha():
    h = hashlib.sha256()
    for name in ("cutlines.csv", "wins2025.json", "wins2026.json"):
        h.update((vm.DATA.parent / name).read_bytes())
    return h.hexdigest()


def code_sha():
    """모델 코드 지문: vault_model.py, rho_model.py, report.py 를 이 순서로 이어 붙인 SHA-256."""
    h = hashlib.sha256()
    for name in ("vault_model.py", "rho_model.py", "report.py"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def completed_round():
    """결과가 이미 나온 마지막 2026 회차. cutlines.csv 와 wins2026.json 을 디스크에서 다시 읽어 둘 중 늦은 쪽을 쓴다."""
    cut = max((r["rnd"] for r in vm.load() if r["year"] == 2026), default=0)
    return max(cut, max(rm.load_wins(2026), default=0))


def _read(path):
    return list(csv.reader(open(path, encoding="utf-8-sig"))) if path.exists() else []


def _write(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)


PICK_COLS = ["회차", "날짜", "상품", "모델버전", "예측커트라인", "log오차폭", "50%하한", "50%상한", "80%하한", "80%상한",
             "추정15장확률_포아송", "평균rho", "시드", "데이터SHA256", "코드SHA256", "기록시각", "추천15개번호",
             "실제커트라인", "컷이내개수", "실제당첨여부"]


def freeze(rec, prize, force=False):
    """예측과 추천 15장을 기록. 기존 행은 건드리지 않는다.
    - 결과가 이미 나온 회차(커트라인 또는 당첨 목록이 있는 회차 이하)는 ValueError. force 로도 건너뛸 수 없다.
    - 같은 (회차, 모델) 이 이미 있으면 False 를 돌려주고 쓰지 않는다. force=True 는 이 중복 검사만 건너뛴다."""
    t, p, sd = rec["t"], rec["p"], rec["sd"]
    done = completed_round()
    if t <= done:
        raise ValueError(f"{t}회차는 이미 결과가 나온 회차입니다 (완료 {done}회차까지). 사전 기록을 남길 수 없습니다.")
    ft, fp = _read(FROZEN), _read(PICKS)
    if fp and fp[0] != PICK_COLS:
        raise ValueError("frozen_picks.csv 의 열 구성이 현재 판과 다릅니다. 파일을 옮겨 둔 뒤 다시 실행하세요.")
    dup = (any(r and r[0] == str(t) and r[2] == MODEL_NAME for r in ft[1:])
           or any(r and r[0] == str(t) and r[3] == MODEL_NAME for r in fp[1:]))
    if dup and not force:
        return False
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    if not ft:
        ft = [["회차", "상품", "모델", "예측", "50%하한", "50%상한", "추천15장_1장이상확률", "기록시각", "실제", "abs_log_err"]]
    ft.append([t, prize, MODEL_NAME, round(p), round(p * math.exp(-0.674 * sd)), round(p * math.exp(0.674 * sd)),
               f"{rec['m15']:.1%}", now, "", ""])
    if not fp:
        fp = [PICK_COLS]
    fp.append([t, f"{vm.rdate(2026, t):%Y-%m-%d}", prize, MODEL_NAME, round(p), f"{sd:.4f}",
               round(p * math.exp(-0.674 * sd)), round(p * math.exp(0.674 * sd)),
               round(p * math.exp(-1.282 * sd)), round(p * math.exp(1.282 * sd)),
               f"{rec['m15']:.4f}", f"{float(np.mean(rec['rho'])):.4f}", f"없음(분위수 {N_Q}개)", data_sha(), code_sha(), now,
               " ".join(map(str, rec["picks"])), "", "", ""])
    _write(FROZEN, ft); _write(PICKS, fp)
    return True


def settle(rows):
    """결과가 나온 회차의 frozen_picks.csv 에 실제 커트라인과 커트라인 이내 개수를 채운다."""
    fp = _read(PICKS)
    if not fp:
        return 0
    actual = {r["rnd"]: r["cut"] for r in rows if r["year"] == 2026}
    i_cut, i_in, i_pk, n = PICK_COLS.index("실제커트라인"), PICK_COLS.index("컷이내개수"), PICK_COLS.index("추천15개번호"), 0
    for r in fp[1:]:
        if r and not r[i_cut] and int(r[0]) in actual:
            c = actual[int(r[0])]
            r[i_cut], r[i_in] = c, sum(int(x) <= c for x in r[i_pk].split())
            n += 1
    if n:
        _write(PICKS, fp)
    return n


# ---------------------------------------------------------------- 출력
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    do_freeze, force = "--freeze" in sys.argv, "--force" in sys.argv
    rows = vm.load()
    if "--settle" in sys.argv:
        print(f"frozen_picks.csv: {settle(rows)}개 행에 실제 커트라인을 채웠습니다. (실제 당첨 여부는 직접 적어 주세요)")
        return
    done = completed_round()                 # 커트라인 또는 당첨 목록이 있는 마지막 회차
    t = int(args[0]) if args else done + 1
    if do_freeze and t <= done:
        sys.exit(f"{t}회차는 이미 결과가 나온 회차라 기록하지 않습니다 (완료 {done}회차까지, --force 로도 불가).")
    use = [r for r in rows if r["year"] == 2025 or r["rnd"] < t]      # t회차 이후 결과는 쓰지 않는다
    rec = recommend(use, t, with_v4=True)
    if rec is None:
        sys.exit(f"{t}회차는 이전 2026 자료가 없어 추천할 수 없습니다.")
    code = (t - 1) % 7
    prize = vm.PRIZE_2026[code]
    p, sd, tab, anc, model, cs = rec["p"], rec["sd"], rec["tab"], rec["anc"], rec["model"], rec["cs"]
    lo50, hi50 = p * math.exp(-0.674 * sd), p * math.exp(0.674 * sd)
    lo80, hi80 = p * math.exp(-1.282 * sd), p * math.exp(1.282 * sd)
    prev_max = max(r["cut"] for r in use if r["year"] == 2026)

    print(f"## {t}회차 ({vm.rdate(2026, t):%m/%d}, {prize}) 추천 — {MODEL_NAME}" + ("" if code in vm.TARGET else "  ※ 목표 상품이 아님") + "\n")
    print(f"- 커트라인 예측 {p:,.0f} (50% 구간 {lo50:,.0f}~{hi50:,.0f}, 80% 구간 {lo80:,.0f}~{hi80:,.0f}, log 오차폭 {sd:.3f})")
    print(f"  통합 모델 {rec['pa']:,.0f} / 회차 매칭 {'-' if rec['pb'] is None else format(rec['pb'], ',.0f')}"
          + ("  (공휴일·전날 회차)" if vm.is_holiday(2026, t) else ""))
    p2, s2 = pm.predict(use, t)
    if p2 is not None:
        print(f"  [참고] 상품별 모델 {p2:,.0f} (오차폭 {s2:.2f})")
    pr = vm.pair_ratio(use, t)
    if pr is not None:
        print(f"  [참고 진단선] 직전 실제 {pr['prev']:,} × 2025 {vm.PRIZE_2025[(t-2)%7]}→{vm.PRIZE_2025[code]} 전날 대비 비율 중앙 {pr['median']:.2f} = {pr['by_median']:,.0f}"
              f" (기하평균 {pr['geomean']:.2f} → {pr['by_geomean']:,.0f}, 범위 {pr['prev']*pr['lo']:,.0f}~{pr['prev']*pr['hi']:,.0f}) — 예측에 섞지 않음")
    print(f"- 위치 분포: 2026년 {', '.join(map(str, tab['band']))}회차{tab['note']} 기준. 구간별 단독 비율 f → 평균 응모 인원 λ")
    e0 = 0.0
    for k, e1 in enumerate(EDGES):
        print(f"    {e0:.2f}~{e1:.2f}: f {tab['f'][k]:.3f} → λ {tab['lam'][k]:.2f} (평균 번호 P0 {math.exp(-tab['lam'][k]):.3f})"
              + ("  ※ f 가 상한 0.36 을 넘어 잘라 냄" if k in tab["clipped"] else ""))
        e0 = e1
    print("    " + ("※ 상한(0.36) 을 넘은 구간이 있습니다. 표본이 작거나 모형이 맞지 않는다는 신호입니다." if tab["clipped"] else "상한(0.36) 을 넘어 잘라 낸 구간 없음"))
    n25 = sum(1 for y, _ in model.rounds if y == 2025)
    part = rm.partial_rounds(2025)
    print(f"- 번호 인기 모형 ρ = {model.pi:g} + {1 - model.pi:g}·exp(η), η = 백·십 + 십·일 + 반복 구조" + (" + 천·백" if model.use_th else "")
          + f" 표: 2025 {n25}회차 + 2026 {len(model.rounds) - n25}회차 (모두 {t}회차 이전), 당첨번호 {model.n_win:,}개로 적합"
          + (f". 당첨번호가 다 모인 회차만 사용 (부분 수집 2025 {'·'.join(map(str, part))}회 제외)" if part else ""))
    zone = lambda a: f"{rm.HERD_ZONE[0]*a:,.0f}~{a:,.0f}"
    print("- 쏠림 구간(ρ 배수" + (")" if USE_HERDING else ", 이번 판은 적용 안 함)") + ": "
          + ", ".join(f"{lab} {zone(anc[k])} ×{rm.HERD_MULT[k]:.2f}" for k, lab in (("prev_max", "이전 최대"), ("same_prod", "같은 상품 지난번"), ("prev_cut", "직전 회차")) if anc.get(k)))
    print(f"- 후보: {rec['range'][0]:,}~{rec['range'][1]:,} 의 모든 정수에서 과밀 무늬를 빼고 {BLOCK}칸마다 ρ 낮은 {PER_BLOCK}개 → {len(rec['cand']):,}개\n")

    a1, _, _ = random_eval(1, int(cs.max()), model, anc, cs, tab["lam"])
    sc = cs.max() / 9_999_999
    b1, b15, brho = random_eval(1, prev_max, model, anc, cs, tab["lam"])
    print("| 전략 | 1장 당첨확률 | 15장 중 1장 이상 | 평균 ρ |")
    print("|---|---|---|---|")
    print(f"| 무작위 1~9,999,999 | {a1*sc:.4%} | {1-(1-a1*sc)**15:.3%} | - |")
    print(f"| 무작위 1~{prev_max:,} (지난 당첨 구간) | {b1:.2%} | {b15:.1%} | {brho:.2f} |")
    if rec.get("v3"):
        v = np.array(rec["v3"])
        v1, v15 = evaluate(v, rho_eff_of(v, model, anc), cs, tab["lam"])
        print(f"| 구 v3 선택기 15장 (250 간격·끝자리 2개) | {v1:.2%} | {v15:.1%} | {model.rho(v).mean():.2f} |")
    if rec.get("v4"):
        v = np.array(rec["v4"])
        v1, v15 = evaluate(v, rho_eff_of(v, model, anc), cs, tab["lam"])
        print(f"| 구 v4 선택기 15장 (바닥 없는 ρ) | {v1:.2%} | {v15:.1%} | {model.rho(v).mean():.2f} |")
    print(f"| **{rm.VERSION} 추천 15장** | {rec['m1']:.2%} | {rec['m15']:.1%} | {np.mean(rec['rho']):.2f} |")
    print(f"\n※ 위 확률은 모두 {NOTE}. 구 선택기의 번호도 {rm.VERSION} 모형으로 평가한 값입니다.")
    print(f"※ 평균 ρ 는 1.00 이 '평균 번호'이고 낮을수록 덜 몰리는 번호입니다. {rm.VERSION} 의 ρ 는 {model.pi:g} 아래로 내려가지 않습니다.")
    if rec.get("v4"):
        same = sorted(set(rec["v4"]) & set(rec["picks"]))
        print(f"※ 구 v4 추천 15장: {', '.join(f'{x:,}' for x in rec['v4'])} (v4 자체 추정 {rec['v4_m15']:.1%}). {rm.VERSION} 추천과 같은 번호 {len(same)}개.")
    print("※ 가장 낮은 ρ 를 골라 쓰므로 추정 확률은 낙관적일 수 있습니다. 실제 당첨은 결과 뒤에 직접 확인해야 합니다.\n")
    Pp = p_matrix(rec["picks"], rec["rho_eff"], cs, tab["lam"])
    d_lo, d_hi = dependence_range(Pp)
    print(f"- 번호 간 의존 범위: 커트라인 분포와 번호별 확률은 그대로 두고 '번호끼리 독립' 가정만 풀면 {rm.VERSION} 15장은 {d_lo:.1%}~{d_hi:.1%} "
          f"(독립 가정 중심값 {rec['m15']:.1%}). 이웃·같은 끝자리의 양의 상관 가설을 두면 중심값보다 낮아질 수 있습니다 (15장 공동 결과 미관측).")
    hs, h_share, h_psum = high_lambda_sensitivity(rec["picks"], rec["rho_eff"], cs, tab["lam"])
    if h_share > 0:
        print(f"- 고혼잡 구간(λ ≥ {HIGH_LAM}) 민감도: 그 구간에서만 번호 인기 효과를 " + " / ".join(f"{k:.0%}" for k in HIGH_KEEP)
              + " 남기면 같은 15장이 " + " / ".join(f"{v:.1%}" for v in hs)
              + f". 커트라인 안쪽 경우의 {h_share:.1%}가 고혼잡 구간이고, 번호별 확률 합의 {h_psum:.1%}를 차지합니다.\n")
    else:
        print(f"- 고혼잡 구간(λ ≥ {HIGH_LAM}) 민감도: 이번 위치 분포표에는 고혼잡 구간이 없습니다 (가장 큰 λ {tab['lam'].max():.2f}). 해당 없음.\n")

    picks = np.array(rec["picks"])
    print(f"추천 번호: {', '.join(f'{x:,}' for x in picks)}\n")
    print("| 번호 | ρ | 쏠림 배수 | 커트라인 이내일 확률 | 당첨확률 추정 |")
    print("|---|---|---|---|---|")
    P = p_matrix(picks, rec["rho_eff"], cs, tab["lam"])
    for i, x in enumerate(picks):
        print(f"| {x:,} | {rec['rho'][i]:.2f} | ×{rec['rho_eff'][i]/rec['rho'][i]:.2f} | {(cs >= x).mean():.0%} | {P[:, i].mean():.2%} |")
    cnt = [int((picks < lo80).sum()), int(((picks >= lo80) & (picks < lo50)).sum()), int(((picks >= lo50) & (picks < p)).sum()),
           int(((picks >= p) & (picks < hi50)).sum()), int(((picks >= hi50) & (picks < hi80)).sum()), int((picks >= hi80).sum())]
    print(f"\n- 배치: 80% 하한 아래 {cnt[0]} · 80%~50% 하한 {cnt[1]} · 50% 하한~예측 {cnt[2]} · 예측~50% 상한 {cnt[3]} · 50%~80% 상한 {cnt[4]} · 80% 상한 위 {cnt[5]}")
    gaps = np.diff(np.sort(picks))
    herd_n = int((rec["rho_eff"] / rec["rho"] > 1.0001).sum())
    same3 = int(np.unique(picks % 1000, return_counts=True)[1].max())
    print(f"- 점검: 최소 간격 {int(gaps.min())} (기준 {GAP} 이상) · 과밀 무늬 {int(rm.is_excluded(picks).sum())}개 · 쏠림 구간 안 {herd_n}개 · "
          f"같은 끝 세 자리 최대 {same3}장 (기준 {MAX_SAME_END3} 이하) · 평균 ρ {np.mean(rec['rho']):.3f}")
    if MAX_SAME_END3:
        free, rf = pick15(rec["cand"], rec["rho_c"], cs, tab["lam"], cap=None)
        f15 = evaluate(free, rf, cs, tab["lam"])[1]
        print(f"  (끝 세 자리 제한이 없으면 추정 {f15:.1%}, 같은 끝자리 최대 {int(np.unique(np.array(free) % 1000, return_counts=True)[1].max())}장 → 제한의 비용 {(rec['m15'] - f15) * 100:+.1f}%p)")
    print(f"- {NOTE}: 15장 중 1장 이상 {rec['m15']:.1%}, 1장 평균 {rec['m1']:.2%}\n")

    if do_freeze:
        try:
            ok = freeze(rec, prize, force)
        except ValueError as e:
            sys.exit(f"→ 기록하지 않았습니다: {e}")
        if ok:
            print("→ frozen_test.csv, frozen_picks.csv 에 기록했습니다. 결과가 나오면 py report.py --settle 로 실제 커트라인을 채우고, 실제 당첨 여부는 직접 적어 주세요.")
        else:
            print(f"→ {t}회차 {MODEL_NAME} 기록이 이미 있어 기록하지 않았습니다. 다시 기록하려면 --force 를 붙이세요.")


if __name__ == "__main__":
    main()
