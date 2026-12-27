"""상품별 모델 (통합 모델과 병행하는 비교용, v4).

t회차(상품 p) 예측 = 2026년 같은 상품의 가장 최근 결과
                    × (t / 그 회차) ^ 기울기        ← log(회차) 추세
                    × 공휴일·전날 보정
- 기울기(목표 상품 / 나머지 2개)와 공휴일 효과는 통합 모델(vault_model.fit)이
  '2025 전체 + 2026년 t회차 이전'으로 추정한 값을 빌려 쓴다 → 미래 자료를 쓰지 않는다. (적합은 한 번만 한다)
- 2026년에 그 상품 결과가 아직 없으면 예측하지 않음 (None). 그래서 8회차부터 쓸 수 있다.
- 오차 폭(sigma): 2025년을 순서대로 따라가며 잰 '같은 상품의 직전 결과 → 다음 결과' 예측 오차 RMS (26쌍. 대부분 한 주 앞,
  회차가 빠진 EXP·환불 2쌍은 두 주 앞). 각 회차 t 를 예측할 때 기울기·공휴일 효과도 2025 의 t 이전 회차만으로 적합한다
  (v3 는 2025 전체와 그 시점 2026 으로 적합한 값이라 '표본 밖'이 아니었음).
- 출발 회차가 티켓 부족 회차(1~3)면 '2026 초반' 계수만큼 올려 주고, 그 계수의 분산을 더한다: sqrt(sigma² + 계수 분산).
- 마지막에 하한 0.20 을 적용한다.
"""
import math
from functools import lru_cache
import vault_model as vm
from vault_model import load, TARGET, is_holiday


def params(rows, t):
    """(목표 기울기, 나머지 기울기, 공휴일 효과, 계수, 공분산) — 2026년 t회차 이전 자료까지만 사용. 자료가 없으면 None."""
    f = vm.fit(rows, t)
    if f is None:
        return None
    beta, cov, _ = f
    return (beta[vm.I_SLOPE_T] + beta[vm.I_DSLOPE_T], beta[vm.I_SLOPE_N] + beta[vm.I_DSLOPE_N],
            beta[vm.I_HOL], beta, cov)


@lru_cache(maxsize=None)
def _sigma_2025(key):
    rows = [dict(year=2025, rnd=r, code=(r - 1) % 7, cut=c, partial=p) for r, c, p in key]
    errs = []
    for p in range(7):
        obs = sorted((r["rnd"], math.log(r["cut"])) for r in rows if r["code"] == p)
        for (s, ls), (t, lt) in zip(obs, obs[1:]):
            f = vm.fit(rows, t, year=2025)            # 2025 의 t 이전 회차만
            if f is None:
                continue
            beta = f[0]
            slope = beta[vm.I_SLOPE_T] if p in TARGET else beta[vm.I_SLOPE_N]
            pred = ls + slope * math.log(t / s) + beta[vm.I_HOL] * (is_holiday(2025, t) - is_holiday(2025, s))
            errs.append(lt - pred)
    return math.sqrt(sum(e * e for e in errs) / len(errs)), len(errs)


def sigma_2025(rows, with_n=False):
    """2025 순차 '같은 상품 한 주 앞' 예측의 log 오차 RMS (각 회차는 그 이전 2025 자료만으로 적합)."""
    key = tuple(sorted((r["rnd"], r["cut"], r["partial"]) for r in rows if r["year"] == 2025))
    s, n = _sigma_2025(key)
    return (s, n) if with_n else s


def predict(rows, t):
    """t회차 예측 (2026년 t-1회차까지만 사용). 반환: (예측, sigma) 또는 (None, None)."""
    p = (t - 1) % 7
    prev = [r for r in rows if r["year"] == 2026 and r["code"] == p and r["rnd"] < t]
    pr = params(rows, t) if prev else None
    if pr is None:
        return None, None
    s_tgt, s_non, hol, beta, cov = pr
    slope = s_tgt if p in TARGET else s_non
    s = max(prev, key=lambda r: r["rnd"])
    lp = math.log(s["cut"]) + slope * math.log(t / s["rnd"]) + hol * (is_holiday(2026, t) - is_holiday(2026, s["rnd"]))
    var = sigma_2025(rows) ** 2
    if s["rnd"] in vm.TICKET_SHORT:              # 티켓 부족 회차에서 출발하면 그만큼 올려 주고, 계수 불확실성을 더한다
        lp -= beta[vm.I_EARLY]
        var += cov[vm.I_EARLY, vm.I_EARLY]
    return math.exp(lp), max(vm.SIGMA_FLOOR, math.sqrt(var))


if __name__ == "__main__":
    rows = load()
    known = max(r["rnd"] for r in rows if r["year"] == 2026)
    s_tgt, s_non, hol, beta, cov = params(rows, known + 1)
    sg, n = sigma_2025(rows, with_n=True)
    print(f"log(회차) 기울기: 목표 상품 {s_tgt:+.3f}, 나머지 {s_non:+.3f} / 공휴일·전날 {math.exp(hol)-1:+.1%}")
    print(f"2025 순차 '같은 상품 직전 → 다음' 예측 log오차 RMS {sg:.4f} (n={n}, 각 회차는 그 이전 2025 자료만으로 적합) → 하한 {vm.SIGMA_FLOOR:.2f} 적용")
    print(f"2026 초반(티켓 부족) 계수 {beta[vm.I_EARLY]:+.3f} ± {math.sqrt(cov[vm.I_EARLY, vm.I_EARLY]):.3f}")
    for t in range(known + 1, known + 9):
        v, s = predict(rows, t)
        print(t, vm.PRIZE_2026[(t - 1) % 7], "-" if v is None else f"{v:,.0f} (오차폭 {s:.2f})")
