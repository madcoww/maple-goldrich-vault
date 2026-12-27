#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""골드리치의 비밀금고 — 추천 번호 15개 뽑기 (v5).

    python pick.py                  황금 금고 분산 추천 15개 (기본, 실행할 때마다 다른 번호)
    python pick.py --seed 42        같은 자료·같은 시드면 같은 15개
    python pick.py --exact          model/report.py v5 와 똑같은 고정 15개
    python pick.py --round 12       특정 회차
    python pick.py --plain          번호 15개만 한 줄에 하나씩
    python pick.py --vault dia      다이아 금고 (소표본 참고 예측. 위 옵션 모두 함께 쓸 수 있음)
    python pick.py --update         mesinsa.kr 에서 새 회차 결과를 받아 자료를 갱신한 뒤 추천
    python pick.py --update --no-pick   자료 갱신만 (GitHub Actions 용)

기본이 '분산 추천'인 까닭: 이 게임은 한 명만 고른 번호만 당첨된다. 공개된 도구가 모두에게 같은 15개를
내주면 그 번호들은 서로 겹쳐 전부 탈락한다. 그래서 v5 후보와 v5 확률식은 그대로 쓰되, 번호를 하나 고를
때마다 가장 좋은 후보 하나가 아니라 좋은 후보들(이득이 최고 후보의 절반 이상) 사이에서 확률적으로 고른다.

확률은 모두 포아송 구조 모형 추정치(가정 기반)이며 관측된 당첨률이 아니다.
"""
import argparse
import contextlib
import csv
import io
import json
import math
import os
import secrets
import statistics
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.dont_write_bytecode = True                    # model/ 폴더에 캐시 파일을 새로 만들지 않는다
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))

import numpy as np                                # noqa: E402
import vault_model as vm                          # noqa: E402
import rho_model as rm                            # noqa: E402
import report as rp                               # noqa: E402

YEAR = 2026
# 공식 규칙의 당첨 인원은 '최대' 정원이다 (황금 최대 1,000명, 다이아 최대 23명. 2025 다이아는 최대 22명).
# 이 도구는 원본에 번호가 정원만큼 모인 회차만 '수집 완료'로 본다. 공식 확정 당첨이 정원에 못 미친 회차와
# 아직 덜 모인 회차는 응답만으로 구분할 수 없어, 그런 회차는 자동으로 넣지 않고 사람이 확인하도록 경고한다.
FULL = rm.FULL[YEAR]                              # 황금 금고 회차당 정원 1,000 (수집 완료 판별 기준)
WINS = rm.DATA_DIR / f"wins{YEAR}.json"
CUTS = vm.DATA
API_URL = "https://mesinsa.kr/api/vault/wins"
USER_AGENT = "Mozilla/5.0 (compatible; vault-update/1.0)"
KST = timezone(timedelta(hours=9))
GRACE_DAYS = 14                                   # 마지막 회차 뒤 이 날짜가 지나면 갱신을 시도하지 않는다
SPREAD = 0.7                                      # 분산 폭. 한 장씩 고를 때 이득이 최고 후보의 e^-0.7(약 50%) 이상인 후보만 쓴다
WEEKDAY = "월화수목금토일"

# 다이아 금고: 7일짜리 라운드 5개, 라운드당 당첨 최대 23명(2025 는 최대 22명). 자료가 2025 5회 + 2026 진행분뿐인 소표본이다.
DIA_FULL = {2025: 22, YEAR: 23}
DIA_ROUNDS = 5
DIA_PRIZE = ["Lumiere Fleur (리미티드 라벨 모자)", "밤하늘 기본 액션 데미지 스킨 (유닛)", "Lumiere Branche (리미티드 라벨 무기)",
             "맑은 하늘 기본 액션 데미지 스킨 (유닛)", "VVIP 등장 이펙트 교환권"]
DIA_PRIOR_MULT = 1.55                             # 황금 금고의 2026/2025 커트라인 배율 (티켓이 모자랐던 1~3회를 뺀 기하평균 1.56)
DIA_SD = 0.35                                     # 다이아 커트라인 예측의 log 오차폭 (넓게 잡은 고정값)
DIA_HERD = 1.50                                   # 이전 다이아 커트라인 바로 아래(0.90~1.00배)의 ρ 배수
DIA_NOTE = "소표본 참고 예측 (다이아 자료는 2025 5회 + 2026 진행분뿐. 황금 금고 v5 숫자 편향 모형 ρ 를 옮겨 씀)"
VAULT_NAME = {"gold": "황금 금고", "dia": "다이아 금고"}


class PickError(Exception):
    """추천을 만들 수 없는 경우 (자료 부족 등)."""


class EventOver(PickError):
    """마지막 회차까지 결과가 모두 들어온 뒤."""


class UpdateError(Exception):
    """자료가 원본과 어긋나거나 갱신 도중 오류가 나 사람이 확인해야 하는 경우.
    dirty=False (기본): 파일은 실행 전 그대로다 (쓰기 전에 멈췄거나, 쓰다가 실패해 모두 되돌렸다).
    dirty=True: 되돌리기까지 실패해 파일이 실행 전과 다를 수 있다."""

    def __init__(self, msg, dirty=False):
        super().__init__(msg)
        self.dirty = dirty


# ---------------------------------------------------------------- 공통
def today_kst():
    """오늘 날짜(한국 시각). 시험용으로 환경 변수 VAULT_TODAY=YYYY-MM-DD 를 주면 그 날짜를 쓴다."""
    v = os.environ.get("VAULT_TODAY")
    return date.fromisoformat(v) if v else datetime.now(KST).date()


def intervals(p, sd):
    """(50% 하한, 50% 상한, 80% 하한, 80% 상한). report.py 와 같은 계수."""
    return p * math.exp(-0.674 * sd), p * math.exp(0.674 * sd), p * math.exp(-1.282 * sd), p * math.exp(1.282 * sd)


def zone_mult(xs, zones):
    """쏠림 구간의 ρ 배수 (겹치면 가장 큰 값). rho_model.herding_mult 와 같은 계산을 구간 목록으로 한다."""
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    m = np.ones(len(xs))
    for z in zones:
        m = np.where((xs >= z["lo"]) & (xs <= z["hi"]), np.maximum(m, z["mult"]), m)
    return m


def gold_zones(anc):
    lab = {"prev_max": "이전 최대 커트라인", "same_prod": "같은 상품 지난번 커트라인", "prev_cut": "직전 회차 커트라인"}
    return [dict(key=k, label=lab[k], lo=rm.HERD_ZONE[0] * anc[k], hi=rm.HERD_ZONE[1] * anc[k], mult=rm.HERD_MULT[k])
            for k in ("prev_max", "same_prod", "prev_cut") if anc.get(k)]


# ---------------------------------------------------------------- 황금 금고
def gold_round_info(t):
    code, d = (t - 1) % 7, vm.rdate(YEAR, t)
    return dict(round=t, start=d, end=d, prize=vm.PRIZE_2026[code], is_target=code in vm.TARGET, is_holiday=vm.is_holiday(YEAR, t))


def gold_build(t=None):
    """황금 금고 t회차 추천 묶음. t 를 안 주면 결과가 나온 마지막 회차의 다음 회차. 예측 회차 이전 자료만 쓴다.
    rec 는 model/report.py 의 recommend() 결과 그대로이고 쏠림 구간 목록(zones)만 덧붙인다."""
    rows = vm.load()
    done = rp.completed_round()
    if t is None:
        t = done + 1
        if t > vm.LAST_ROUND:
            raise EventOver(f"황금 금고가 끝났습니다 ({vm.LAST_ROUND}회차까지 결과 반영 완료). 더 뽑을 회차가 없습니다.")
    if not 2 <= t <= vm.LAST_ROUND:
        raise PickError(f"황금 금고 회차는 2~{vm.LAST_ROUND} 사이여야 합니다 (1회차는 이전 자료가 없어 추천할 수 없습니다).")
    use = [r for r in rows if r["year"] == 2025 or r["rnd"] < t]      # t회차 이후 결과는 쓰지 않는다
    rec = rp.recommend(use, t, with_v3=False)
    if rec is None:
        raise PickError(f"{t}회차는 이전 {YEAR} 자료가 없어 추천할 수 없습니다.")
    rec["zones"] = gold_zones(rec["anc"])
    wins = rm.load_wins(YEAR).get(t)
    today = (today_kst() - vm.START[YEAR]).days + 1
    return dict(vault="gold", t=t, done=done, rows=rows, use=use, rec=rec, info=gold_round_info(t),
                actual=next((r["cut"] for r in rows if r["year"] == YEAR and r["rnd"] == t), None),
                wins=wins if wins is not None and len(wins) >= FULL else None,
                stale=t == done + 1 and t < today <= vm.LAST_ROUND + 1)


# ---------------------------------------------------------------- 다이아 금고
def dia_wins(year):
    """{라운드: 정렬된 당첨번호 배열}. 정원(2025 22개, 2026 23개)이 다 찬 라운드만."""
    g = json.loads((rm.DATA_DIR / f"wins{year}.json").read_text(encoding="utf-8")).get("dia", [])
    return {i + 1: np.array(sorted(w), dtype=np.int64) for i, w in enumerate(g) if len(set(w)) == DIA_FULL[year]}


def dia_done():
    """결과가 나온 마지막 2026 다이아 라운드 (1라운드부터 이어지는 만큼)."""
    w, n = dia_wins(YEAR), 0
    while n + 1 in w:
        n += 1
    return n


def dia_round_info(t):
    s = vm.START[YEAR] + timedelta(days=7 * (t - 1))
    return dict(round=t, start=s, end=s + timedelta(days=6), prize=DIA_PRIZE[t - 1], is_target=True, is_holiday=False)


def dia_forecast(t, c25, c26):
    """다이아 t라운드 커트라인 예측 = 2025 같은 라운드 커트라인 × 배율.
    배율 = (t 이전 2026 라운드들의 2026/2025 비율)과 황금 금고 배율 1.55 를 한 번의 관측처럼 함께 넣은 기하평균.
    반환: (예측, 배율, 쓴 2026 라운드 수)."""
    obs = [math.log(c26[r] / c25[r]) for r in sorted(c26) if r < t and r in c25]
    mult = math.exp((sum(obs) + math.log(DIA_PRIOR_MULT)) / (len(obs) + 1))
    return c25[t] * mult, mult, len(obs)


def dia_gold_before(t, done):
    """다이아 t라운드의 번호 인기 ρ 를 맞출 때 쓰는 황금 금고 자료의 끝: 2025 전체 + 2026 의 이 회차 '미만'.
    - 이미 끝난 라운드(t ≤ done)를 다시 계산할 때: 그 라운드가 시작되기 전에 결과가 나온 회차까지만
      = 7·(t−1)+1 미만. 1라운드는 2026 황금 결과가 하나도 없던 때라 2025 자료만 쓴다.
    - 진행 중이거나 앞으로의 라운드: 지금 결과가 나온 황금 회차까지 (라운드가 끝나는 날의 회차 7·t 는 넘지 않는다).
    반환: (before, 'start' 또는 'now')."""
    if t <= done:
        return 7 * (t - 1) + 1, "start"
    return min(max(rm.complete_rounds(YEAR), default=0) + 1, 7 * t), "now"


class _Zoned:
    """ρ 에 쏠림 배수를 곱해 돌려주는 얇은 포장. report.candidates 를 고치지 않고 그대로 쓰기 위한 것."""

    def __init__(self, model, zones):
        self.model, self.zones = model, zones

    def rho(self, xs):
        return self.model.rho(xs) * zone_mult(xs, self.zones)


def dia_build(t=None):
    """다이아 금고 t라운드 추천 묶음 (소표본 참고용). 다이아 자료는 그 라운드 이전 것만 쓴다.
    - 커트라인: dia_forecast, log 오차폭은 DIA_SD 고정
    - 위치 분포: 2025 다섯 라운드 + 2026 의 이전 라운드를 합쳐 황금 금고와 같은 구간(EDGES)으로 센 단독 비율 → λ
    - 번호 인기 ρ: 황금 금고 v5 모형. 쓰는 황금 회차의 범위는 dia_gold_before 참조
      (끝난 라운드는 라운드 시작 전까지, 진행 중인 라운드는 지금 결과가 나온 회차까지)
    - 후보·선택: report.py 의 candidates·pick15 그대로 (과밀 무늬 제외, 간격 ≥ 20, 같은 끝 세 자리 ≤ 3)"""
    w25, w26 = dia_wins(2025), dia_wins(YEAR)
    done = dia_done()
    if t is None:
        t = done + 1
        if t > DIA_ROUNDS:
            raise EventOver(f"다이아 금고가 끝났습니다 ({DIA_ROUNDS}라운드까지 결과 반영 완료). 더 뽑을 라운드가 없습니다.")
    if not 1 <= t <= DIA_ROUNDS:
        raise PickError(f"다이아 금고 라운드는 1~{DIA_ROUNDS} 사이여야 합니다.")
    if t not in w25:
        raise PickError(f"2025 다이아 {t}라운드 자료가 없어 예측할 수 없습니다.")
    c25 = {r: int(w[-1]) for r, w in w25.items()}
    c26 = {r: int(w[-1]) for r, w in w26.items() if r < t}            # t라운드 이후 결과는 쓰지 않는다
    p, mult, n_obs = dia_forecast(t, c25, c26)
    hist = {(2025, r): w for r, w in w25.items()}
    hist.update({(YEAR, r): w for r, w in w26.items() if r < t})
    win, tot = rp.band_counts(sorted(hist), hist)
    f = win / tot
    lam = rm.lam_high(np.minimum(f, rp.F_MAX))
    zones = []
    if c26:
        anchors = {max(c26.values()): "이전 최대 커트라인"}
        if t - 1 in c26:
            anchors[c26[t - 1]] = "이전 라운드 커트라인"
        zones = [dict(key="prev", label=lab, lo=rm.HERD_ZONE[0] * a, hi=rm.HERD_ZONE[1] * a, mult=DIA_HERD)
                 for a, lab in sorted(anchors.items())]
    gold_before, gold_basis = dia_gold_before(t, done)
    model = rm.fit_rho(YEAR, gold_before)
    gold_used = dict(n25=sum(1 for y, _ in model.rounds if y == 2025), r26=sorted(r for y, r in model.rounds if y == YEAR),
                     before=gold_before, basis=gold_basis)
    cs = rp.cut_quantiles(p, DIA_SD)
    cand, rho_c, rng = rp.candidates(p, DIA_SD, _Zoned(model, zones), None)
    picks, rho_p = rp.pick15(cand, rho_c, cs, lam)
    m1, m15 = rp.evaluate(picks, rho_p, cs, lam)
    rec = dict(t=t, year=YEAR, p=p, pa=None, pb=None, sd=DIA_SD, tab=dict(f=f, lam=lam, win=win, tot=tot, rounds=sorted(hist)),
               zones=zones, model=model, cs=cs, cand=cand, rho_c=rho_c, range=rng, picks=picks, rho_eff=rho_p,
               rho=model.rho(picks), m1=m1, m15=m15, mult=mult, n_obs=n_obs, base25=c25[t], gold_used=gold_used)
    today = (today_kst() - vm.START[YEAR]).days // 7 + 1
    return dict(vault="dia", t=t, done=done, rec=rec, info=dia_round_info(t),
                actual=int(w26[t][-1]) if t in w26 else None, wins=w26.get(t),
                stale=t == done + 1 and t < today <= DIA_ROUNDS + 1)


def build(vault="gold", t=None):
    """추천 묶음. 반환: dict(vault, t, done, rec, info, actual, wins, stale, ...)."""
    return dia_build(t) if vault == "dia" else gold_build(t)


# ---------------------------------------------------------------- 분산 추천
def calm_pool(rec):
    """v5 후보 가운데 쏠림 구간(이전 커트라인 바로 아래) 밖에 있는 것만. 반환: (번호, ρ)."""
    calm = zone_mult(rec["cand"], rec["zones"]) == 1.0
    return rec["cand"][calm], rec["rho_c"][calm]


def diversified(rec, rng, spread=SPREAD, k=rp.N_PICK):
    """분산 추천. report.pick15 와 같은 목적함수('k장 중 1장 이상' 추정 확률)를 쓰되, 한 장씩 고를 때
    이득이 가장 큰 후보 하나가 아니라 이득이 최고 후보의 e^-spread 배 이상인 후보들 가운데에서
    1 + ln(이득/최고 이득)/spread 를 무게로 뽑는다 (최고 후보 1, 경계에서 0 으로 줄어드는 무게).
    여러 사람이 같은 방식으로 뽑을 때, 같은 품질 손실에서 번호가 겹칠 기대 횟수(무게 제곱합)가 가장 작아지는 꼴이다.
    간격 ≥ GAP, 같은 끝 세 자리 ≤ MAX_SAME_END3 은 그대로 지키고 쏠림 구간 후보는 아예 쓰지 않는다.
    반환: (번호 목록, 번호별 ρ, 'k장 중 1장 이상' 추정 확률)."""
    pool, rho = calm_pool(rec)
    cs = rec["cs"]
    P = rp.p_matrix(pool, rho, cs, rec["tab"]["lam"])
    miss, chosen = np.ones(len(cs)), []
    for _ in range(k):
        ok = rp._allowed(pool, chosen, rp.GAP, rp.MAX_SAME_END3)
        if not ok.any():
            break
        gain = np.where(ok, miss @ P / len(cs), 0.0)
        top = gain.max()
        if top > 0:
            w = np.where(ok, np.maximum(0.0, 1.0 + np.log(np.maximum(gain / top, 1e-300)) / spread), 0.0)
        else:                                     # 모든 후보가 커트라인 분포 밖일 때 (정상 범위에서는 생기지 않는다)
            w = ok.astype(float)
        j = int(rng.choice(len(pool), p=w / w.sum()))
        chosen.append(j)
        miss *= 1 - P[:, j]
    if len(chosen) < k:
        raise PickError("조건을 만족하는 후보가 모자라 15개를 채우지 못했습니다.")
    idx = sorted(chosen, key=lambda j: pool[j])
    picks = [int(pool[j]) for j in idx]
    bad = rule_violations(picks, rec)
    if bad:                                       # 여기 걸리면 코드 오류다. 잘못된 번호를 내보내지 않는다
        raise RuntimeError("분산 추천 규칙 위반: " + ", ".join(bad))
    return picks, np.array([rho[j] for j in idx]), float(1 - miss.mean())


def rule_violations(picks, rec):
    """분산 추천이 지켜야 할 네 가지 규칙 가운데 어긴 것의 목록 (없으면 빈 목록)."""
    xs = np.array(sorted(picks))
    bad = []
    if len(xs) > 1 and np.diff(xs).min() < rp.GAP:
        bad.append(f"간격 {rp.GAP} 미만")
    if rp.MAX_SAME_END3 and np.unique(xs % 1000, return_counts=True)[1].max() > rp.MAX_SAME_END3:
        bad.append(f"같은 끝 세 자리 {rp.MAX_SAME_END3}장 초과")
    if rm.is_excluded(xs).any():
        bad.append("과밀 무늬 포함")
    if (zone_mult(xs, rec["zones"]) != 1.0).any():
        bad.append("쏠림 구간 포함")
    return bad


def in_cut_prob(xs, cs):
    """번호별 '커트라인 이내' 확률 (커트라인 분포에서 번호 이상인 분위수의 비율)."""
    return (np.asarray(xs, dtype=float)[None, :] <= cs[:, None]).mean(0)


# ---------------------------------------------------------------- 출력
def header_lines(b):
    t, rec, info, dia = b["t"], b["rec"], b["info"], b["vault"] == "dia"
    d0, d1 = info["start"], info["end"]
    when = f"{d0:%m/%d}({WEEKDAY[d0.weekday()]})" + (f"~{d1:%m/%d}({WEEKDAY[d1.weekday()]})" if d1 != d0 else "")
    unit = "라운드" if dia else "회차"
    mark = "" if dia else (" ★ 목표 상품" if info["is_target"] else " (목표 상품 아님)")
    lo50, hi50, lo80, hi80 = intervals(rec["p"], rec["sd"])
    out = [f"골드리치의 비밀금고 [{VAULT_NAME[b['vault']]}] {t}{unit} · {when} · {info['prize']}{mark}",
           f"예측 커트라인 {rec['p']:,.0f}   (50% 구간 {lo50:,.0f}~{hi50:,.0f} · 80% 구간 {lo80:,.0f}~{hi80:,.0f})"]
    if dia:
        out.append(f"※ {DIA_NOTE}")
        out.append(f"   2025 {t}라운드 커트라인 {rec['base25']:,} × 배율 {rec['mult']:.2f} (2026 관측 {rec['n_obs']}개와 황금 금고 배율 {DIA_PRIOR_MULT}를 함께 넣은 기하평균)")
        out.append("   " + gold_basis_text(rec["gold_used"], t))
    if b["actual"] is not None:
        out.append(f"실제 커트라인 {b['actual']:,} · 이미 끝난 {unit}입니다. "
                   + ("라운드가 시작되기 전까지의 자료만으로 다시 계산한 결과입니다." if dia else "그 이전 자료만으로 다시 계산한 결과입니다."))
    elif t > b["done"] + 1:
        out.append(f"※ 자료는 {b['done']}{unit}까지입니다. 앞 {unit} 결과가 나오면 예측이 달라지니 그때 다시 실행하세요.")
    elif b["stale"]:
        out.append(f"※ 자료가 {b['done']}{unit}까지입니다. 새 결과가 나왔다면 python pick.py --update 로 받아 오세요.")
    return out


def gold_rounds_text(g):
    """ρ 적합에 쓴 황금 금고 자료를 글로: '2025 35회 + 2026 1~10회차'."""
    r26 = g["r26"]
    if not r26:
        return f"2025 {g['n25']}회"
    span = f"{r26[0]}~{r26[-1]}회차" if r26 == list(range(r26[0], r26[-1] + 1)) and len(r26) > 1 else ", ".join(map(str, r26)) + "회차"
    return f"2025 {g['n25']}회 + {YEAR} {span}"


def gold_basis_text(g, t):
    """다이아 추천이 어느 시점까지의 황금 금고 자료로 ρ 를 맞췄는지 한 줄."""
    head = f"번호 인기 ρ 는 황금 금고 {gold_rounds_text(g)} 당첨번호로 맞춤"
    if g["basis"] == "start":
        return head + (f" ({t}라운드 시작 전까지 결과가 나온 회차)" if g["r26"] else f" ({t}라운드 시작 전이라 {YEAR} 황금 결과는 없음)")
    return head + " (지금까지 결과가 나온 회차. 새 회차가 반영되면 추천이 달라질 수 있음)"


def past_result_line(b, picks):
    """끝난 회차라면 추천 번호가 실제로 어땠는지 한 줄."""
    if b["wins"] is None:
        return None
    hit = sorted(set(picks) & set(int(v) for v in b["wins"]))
    return (f"실제 결과: 15개 중 커트라인 이내 {sum(x <= b['actual'] for x in picks)}개, 단독 당첨 번호 {len(hit)}개"
            + (f" ({', '.join(f'{x:,}' for x in hit)})" if hit else ""))


def print_picks(b, picks, rho, m15, mode, seed):
    for line in header_lines(b):
        print(line)
    print()
    print("추천 15개 · " + ("모델 고정 최적" + (" (model/report.py v5 와 동일)" if b["vault"] == "gold" else "") if mode == "exact"
                         else f"분산 추천 (시드 {seed})"))
    for x in picks:
        print(x)
    print()
    cut_in = in_cut_prob(picks, b["rec"]["cs"])
    print(f"평균 ρ {np.mean(rho):.2f} (1.00 = 평균 번호, 낮을수록 덜 몰림) · 커트라인 이내 확률 평균 {cut_in.mean():.0%}")
    if b["vault"] == "dia":
        print(f"참고) 15개 중 1개 이상 당첨 {m15:.1%} · {rp.NOTE}. 당첨이 최대 {DIA_FULL[YEAR]}명뿐이라 이 값은 특히 불확실합니다.")
    else:
        print(f"15개 중 1개 이상 당첨 {m15:.1%} · {rp.NOTE}")
    line = past_result_line(b, picks)
    if line:
        print(line)
    if mode == "exact":
        print("※ 이 15개는 누가 실행해도 똑같습니다. 여러 사람이 같은 번호를 넣으면 서로 중복 탈락하니 기본 모드(분산 추천)를 권합니다.")
    else:
        print(f"※ 실행할 때마다 다른 15개가 나옵니다 (같은 번호끼리 겹쳐 탈락하는 것을 줄이려는 것). 다시 보려면 --seed {seed}")


# ---------------------------------------------------------------- 자료 갱신
def fetch_api():
    """mesinsa.kr 당첨번호 목록. 시험용으로 환경 변수 VAULT_API_URL 을 주면 그 주소(file:// 포함)를 읽는다."""
    url = os.environ.get("VAULT_API_URL", API_URL)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _valid(g):
    """회차별 번호 목록의 목록인지 (번호는 1~9,999,999 정수)."""
    return isinstance(g, list) and all(isinstance(w, list) and all(type(v) is int and 1 <= v <= rp.X_MAX for v in w) for w in g)


def _complete(w, full):
    return len(w) == full and len(set(w)) == full


def _n_complete(g, full):
    """앞에서부터 이어서 정원이 다 찬 회차 수."""
    n = 0
    while n < len(g) and _complete(g[n], full):
        n += 1
    return n


def _merge(lg, ag, full, limit, name):
    """가진 목록 lg 에 원본 ag 의 새 완료 회차를 덧붙인다. 반환: (새 목록, 새로 붙인 회차 번호들).
    이미 가진 회차가 원본과 다르면 UpdateError. 정원이 다 찬 회차만, 빈 회차 없이 이어지는 만큼만 붙인다."""
    if not _valid(ag) or len(ag) > limit:
        raise UpdateError(f"원본 응답의 {name} 형식이 예상과 다릅니다.")
    for i, w in enumerate(lg):
        if i >= len(ag):
            raise UpdateError(f"가지고 있는 {name} {i + 1}회차가 원본에 없습니다 (원본 {len(ag)}회차까지).")
        same = sorted(w) == sorted(ag[i]) if _complete(w, full) else set(w) <= set(ag[i])
        if not same:
            raise UpdateError(f"{name} {i + 1}회차 당첨번호가 원본과 다릅니다.")
    n0 = _n_complete(lg, full)
    out = [list(w) for w in lg[:n0]]
    for w in ag[n0:]:
        if not _complete(w, full):
            break
        out.append(list(w))
    added = list(range(n0 + 1, len(out) + 1))
    return out + lg[len(out):], added             # 아직 덜 모인 뒤쪽 회차는 가진 그대로 둔다


def _stuck(ag, n, full):
    """원본의 n+1 번째 회차가 정원에 못 미치는데 그 뒤 회차 번호가 이미 있는지.
    덜 모인 것인지, 공식 확정 당첨이 정원('최대' 인원)에 못 미친 것인지 응답만으로는 알 수 없는 상황이다."""
    return len(ag) > n and not _complete(ag[n], full) and any(len(w) > 0 for w in ag[n + 1:])


def _write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _snapshot(paths):
    """{경로: 지금의 바이트 (없는 파일은 None)}."""
    return {p: (p.read_bytes() if p.exists() else None) for p in paths}


def _restore(snap):
    """파일들을 _snapshot 때의 바이트로 되돌린다 (쓰다 만 .tmp 도 지운다). 반환: 되돌린 파일 이름들."""
    back = []
    for p, data in snap.items():
        with contextlib.suppress(OSError):
            p.with_name(p.name + ".tmp").unlink()
        if (p.read_bytes() if p.exists() else None) == data:
            continue
        if data is None:
            p.unlink()
        else:
            _write_atomic(p, data)
        back.append(p.name)
    return back


def _warn(log, msg):
    log(msg)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::warning::{msg}")


def _cut_rows(gold):
    """cutlines.csv 에 빠져 있는 황금 완료 회차의 행. 이미 있는 회차는 커트라인이 당첨번호와 맞는지만 본다."""
    have = {int(r["회차"]): r for r in csv.DictReader(open(CUTS, encoding="utf-8-sig")) if r["연도"] == str(YEAR)}
    new = []
    for rnd in range(1, _n_complete(gold, FULL) + 1):
        w = sorted(gold[rnd - 1])
        if rnd in have:
            if int(have[rnd]["커트라인"] or -1) != w[-1]:
                raise UpdateError(f"cutlines.csv 의 {rnd}회차 커트라인({have[rnd]['커트라인'] or '빈칸'})이 당첨번호의 최댓값({w[-1]})과 다릅니다.")
            continue
        new.append([YEAR, rnd, (rnd - 1) % 7, vm.PRIZE_2026[(rnd - 1) % 7], FULL, w[0], round(statistics.median(w)), w[-1], "mesinsa"])
    return new


def _append_cut_rows(new):
    raw = CUTS.read_bytes()
    nl = b"\r\n" if b"\r\n" in raw else b"\n"
    if raw and not raw.endswith(nl):
        raw += nl
    for row in new:
        raw += ",".join(map(str, row)).encode("utf-8") + nl
    _write_atomic(CUTS, raw)


def _predictions_stale():
    """predictions.csv 의 '검증' 마지막 회차가 cutlines.csv 의 마지막 회차와 다르면 True."""
    known = max((r["rnd"] for r in vm.load() if r["year"] == YEAR), default=0)
    try:
        seen = max(int(r["회차"]) for r in csv.DictReader(open(vm.OUT, encoding="utf-8-sig")) if r["구분"] == "검증")
    except (OSError, ValueError, KeyError):
        return True
    return seen != known


def event_over():
    """마지막 회차 날짜(2027-01-20)가 지났는지."""
    return today_kst() > vm.rdate(YEAR, vm.LAST_ROUND)


def update(log=print):
    """새로 끝난 회차를 받아 data/wins2026.json(황금·다이아) · data/cutlines.csv(황금) 에 덧붙이고 model/predictions.csv 를 다시 만든다.
    - 이미 있는 회차는 한 글자도 바꾸지 않는다. 원본과 다르면 UpdateError 로 멈춘다 (쓰기 전에 모두 검사).
    - 번호가 정원(황금 1,000개, 다이아 23개)만큼 모인 회차만, 빈 회차 없이 이어지는 만큼만 덧붙인다.
      공식 정원은 '최대' 인원이라 확정 당첨이 정원에 못 미치는 회차가 있을 수 있는데, 그런 회차는 덜 모인 회차와
      구분할 수 없어 넣지 않는다. 뒤 회차 번호가 이미 있는데도 정원이 안 찬 회차가 있으면 경고를 남긴다 (사람이 확인).
    - 세 파일은 한 묶음으로 바뀐다. 쓰는 도중 오류가 나면 세 파일을 모두 실행 전 바이트로 되돌리고 UpdateError 로 멈춘다.
      (프로세스가 강제로 죽어 되돌리지 못한 경우에도 다음 실행이 빠진 행과 예측표를 다시 맞춘다.)
    - 이벤트가 끝났거나 원본에 접속하지 못하면 아무것도 바꾸지 않고 정상 종료한다.
    반환: dict(gold=[새 회차], dia=[새 라운드])."""
    local = json.loads(WINS.read_text(encoding="utf-8"))
    gold, dia = local.get("gold", []), local.get("dia", [])
    if not (_valid(gold) and _valid(dia)):
        raise UpdateError(f"{WINS.name} 의 형식이 예상과 다릅니다.")
    ng, nd = _n_complete(gold, FULL), _n_complete(dia, DIA_FULL[YEAR])
    added = dict(gold=[], dia=[])
    if ng >= vm.LAST_ROUND and nd >= DIA_ROUNDS:
        log(f"[갱신] 이벤트 종료: 황금 {ng}회차 · 다이아 {nd}라운드까지 모두 반영돼 있습니다.")
    elif today_kst() > vm.rdate(YEAR, vm.LAST_ROUND) + timedelta(days=GRACE_DAYS):
        log(f"[갱신] 이벤트가 끝난 지 {GRACE_DAYS}일이 넘어 새 자료를 찾지 않습니다 (황금 {ng}회차 · 다이아 {nd}라운드까지).")
    else:
        try:
            api = fetch_api()
        except Exception as e:                    # 접속 실패는 다음 실행에서 다시 시도하면 된다
            _warn(log, f"[갱신 건너뜀] 원본 자료를 받지 못했습니다 ({type(e).__name__}: {e}). 기존 자료를 그대로 씁니다.")
            api = None
        if api is not None:
            if not isinstance(api, dict) or "gold" not in api:
                raise UpdateError("원본 응답의 형식이 예상과 다릅니다 (gold 항목 없음).")
            gold, added["gold"] = _merge(gold, api["gold"], FULL, vm.LAST_ROUND, "황금")
            if "dia" in api:
                dia, added["dia"] = _merge(dia, api["dia"], DIA_FULL[YEAR], DIA_ROUNDS, "다이아")
            if not (added["gold"] or added["dia"]):
                ag = api["gold"]
                wait = f" 황금 {ng + 1}회차는 {len(ag[ng]):,}/{FULL:,}개 수집 중이라 기다립니다." if len(ag) > ng and ag[ng] else ""
                log(f"[갱신] 새로 끝난 회차 없음 (황금 {ng}회차 · 다이아 {nd}라운드까지).{wait}")
            for name, unit, ag, n, full in (("황금", "회차", api["gold"], _n_complete(gold, FULL), FULL),
                                            ("다이아", "라운드", api.get("dia", []), _n_complete(dia, DIA_FULL[YEAR]), DIA_FULL[YEAR])):
                if _stuck(ag, n, full):
                    _warn(log, f"[갱신 확인 필요] {name} {n + 1}{unit}가 원본에 {len(ag[n]):,}/{full:,}개인데 뒤 {unit} 번호가 이미 있습니다. "
                               f"공식 정원은 '최대 {full:,}명'이라 확정 당첨이 정원에 못 미친 것일 수도, 원본이 덜 모은 것일 수도 있습니다. "
                               f"이 도구는 정원이 다 찬 {unit}만 넣으므로 {n + 1}{unit}부터는 자동으로 추가되지 않습니다. 직접 확인해 주세요.")
    new_rows = _cut_rows(gold)                    # 쓰기 전 마지막 검사
    snap = _snapshot((WINS, CUTS, vm.OUT))        # 여기부터는 세 파일을 한 묶음으로: 도중에 실패하면 모두 되돌린다
    try:
        if added["gold"] or added["dia"]:
            local["gold"] = gold
            if added["dia"]:
                local["dia"] = dia
            _write_atomic(WINS, json.dumps(local, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            log(f"[갱신] {WINS.name}: " + " · ".join(
                s for s in (f"황금 {', '.join(map(str, added['gold']))}회차" if added["gold"] else "",
                            f"다이아 {', '.join(map(str, added['dia']))}라운드" if added["dia"] else "") if s) + " 추가")
        if new_rows:
            _append_cut_rows(new_rows)
            log(f"[갱신] {CUTS.name}: " + ", ".join(f"{r[1]}회차 커트라인 {r[7]:,}" for r in new_rows) + " 추가")
        if added["gold"] or new_rows or _predictions_stale():
            with contextlib.redirect_stdout(io.StringIO()):
                vm.main()                         # model/predictions.csv 를 다시 쓴다
            log(f"[갱신] {vm.OUT.name} 다시 계산")
    except BaseException as e:
        why = f"{type(e).__name__}: {e}"
        try:
            back = _restore(snap)
        except Exception as e2:
            raise UpdateError(f"갱신 도중 오류가 났고({why}) 되돌리기도 실패했습니다({type(e2).__name__}: {e2}). "
                              f"세 파일({WINS.name} · {CUTS.name} · {vm.OUT.name})을 직접 확인해 주세요.", dirty=True) from e
        if not isinstance(e, Exception):          # Ctrl+C 등은 되돌린 뒤 그대로 올린다
            raise
        raise UpdateError(f"갱신 도중 오류가 났습니다 ({why}). "
                          + (f"바뀐 파일({' · '.join(back)})은 실행 전 상태로 되돌렸습니다." if back else "바뀐 파일은 없습니다.")) from e
    return added


# ---------------------------------------------------------------- 실행
def main(argv=None):
    ap = argparse.ArgumentParser(description="골드리치의 비밀금고 추천 번호 15개 (v5). 기본은 실행할 때마다 달라지는 분산 추천.")
    ap.add_argument("--vault", choices=("gold", "dia"), default="gold", help="gold = 황금 금고 (기본), dia = 다이아 금고 (소표본 참고 예측)")
    ap.add_argument("--exact", action="store_true", help="모델 고정 최적 15개 (누가 실행해도 같음. 황금 금고는 model/report.py v5 와 동일)")
    ap.add_argument("--seed", type=int, help="분산 추천의 시드. 같은 자료·같은 시드면 같은 15개")
    ap.add_argument("--round", type=int, dest="rnd", metavar="N", help="회차 (기본: 결과가 나온 마지막 회차의 다음)")
    ap.add_argument("--plain", action="store_true", help="번호 15개만 한 줄에 하나씩 출력")
    ap.add_argument("--update", action="store_true", help="mesinsa.kr 에서 새 회차 결과를 받아 자료를 갱신")
    ap.add_argument("--no-pick", action="store_true", help="추천을 출력하지 않음 (--update 와 함께 자료 갱신만)")
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):            # 옛 콘솔 글자판에 없는 글자가 있어도 멈추지 않게
        with contextlib.suppress(Exception):
            s.reconfigure(errors="replace")
    if a.seed is not None and a.seed < 0:
        ap.error("--seed 는 0 이상의 정수여야 합니다.")
    err = lambda *v: print(*v, file=sys.stderr)   # noqa: E731
    info = err if a.plain else print

    if a.update:
        try:
            update(info)
        except UpdateError as e:
            _warn(err, f"[갱신 중단] {e}" + ("" if e.dirty else " 자료는 실행 전 그대로입니다."))
            if e.dirty or not event_over():       # 이벤트가 끝난 뒤의 불일치는 경고만 남기고 통과한다
                return 1
        if not a.no_pick and not a.plain:
            print()
    if a.no_pick:
        return 0

    try:
        b = build(a.vault, a.rnd)
    except EventOver as e:
        info(str(e))
        return 0
    except PickError as e:
        err(str(e))
        return 2
    rec = b["rec"]
    if a.exact:
        picks, rho, m15, mode, seed = rec["picks"], rec["rho"], rec["m15"], "exact", None
    else:
        seed = a.seed if a.seed is not None else secrets.randbelow(10 ** 9)
        picks, rho, m15 = diversified(rec, np.random.default_rng(seed))
        mode = "diverse"
    if a.plain:
        print("\n".join(map(str, picks)))
    else:
        print_picks(b, picks, rho, m15, mode, seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
