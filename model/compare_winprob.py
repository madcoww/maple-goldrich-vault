"""추천 15장 선택기의 순차 검증 (v5.1): 구 v4(backup_20261227_v4) 대 현재 판, 구간을 나눠 본다.

이 파일에서 'v5' 는 현재 판(rho_model.VERSION = v5.1: v5 에서 반복 구조 범주만 10 → 12개로 나눈 것)을 가리킨다.
v5.1 의 구조는 2025 14~35회와 2026 2~7회만으로 골랐고 8~13회는 고른 뒤 채점했지만, 고를 때 11~13회의 결과는 이미 나와 있었다.
따라서 v5.1 기준으로 결과를 모르고 낸 전향 구간은 14회차부터다. 11~13회는 v5 에만 전향이었고 v5.1 에는 과거 순차 재생이다 (아래 4)·5)).
v5(범주 10개) 자체의 수치는 backup_20261230_v5 의 코드로 다시 낼 수 있다.

구간
  1) 2025년 14~35회차 중 당첨번호가 다 모인 21회 — 그 해 이전 회차만으로 학습
  2) 2026년 2~7회차 6회 — v4·v5 설계 때 이미 본 회차
  3) 2026년 8~10회차 3회 — 2026 1~7회차까지의 자료로 v5 설정(π, 표 구성)을 고정한 뒤의 '과거 순차 재생'.
     회차별 학습 누수는 없다. 다만 v5 를 만들기로 한 시점에 이 3회의 결과(v4 기준 구간별 실측)를 이미 보았으므로
     독립 미열람 검증은 아니다.
  4) 2026년 11~13회차 3회 — v5 를 고정한 뒤에 결과가 나온 회차라 v5 에는 전향 구간이었다. 그러나 v5.1 의 구조는 이 3회의
     결과가 나온 뒤에 골랐으므로(고르는 데 쓰지는 않았다), v5.1 에는 8~10회와 같은 '과거 순차 재생'이다. 회차는 고정이다.
  5) 2026년 14회차 이후 — v5.1 을 고정한 뒤에 결과가 나오는 전향 구간. 결과가 나온 회차가 없으면 '결과 대기 중'으로 표시한다.
각 시험 회차 t 마다 t 이전 자료만으로 커트라인 예측·위치 분포표·번호 인기 모형 ρ 를 만들고 번호를 고른 뒤 t회차 실제 결과로 채점한다.
구 v3·v4·v5 선택기는 같은 커트라인 분포를 받아서 고른다 (선택기끼리만 비교).

실제 당첨 여부는 알 수 없다 (아무도 안 고른 번호는 기록에 없음). 그래서 관측 가능한 지표와 모형 추정치를 나눠서 본다.
  (a) 관측: 고른 15장이 실제 커트라인 이내인 비율
  (b) 관측: 고른 번호가 '단독 당첨번호'였던 수 O 와, 같은 위치의 평균 번호라면 기대되는 수 E 대비 배수(O/E) — 15장, 60장, 후보 전체
      · 단독 당첨번호와 겹쳤다는 것은 '다른 한 사람만 그 번호를 골랐다'는 뜻이라 내 당첨은 아니다. 덜 몰린 번호를 고르는지 보는 지표다.
      · E 는 그 회차 t 의 실제 커트라인과 당첨 목록으로 추정한 '사후 위치 밀도'(띠폭 400)의 합이다. 번호를 고를 때는 쓰지 않으므로
        시간 누수는 아니지만 사후 진단 지표다. 실제 15장 당첨 여부와는 별개다.
      · 검정 단위는 회차다 (같은 회차 번호들은 커트라인을 공유하고 연동됨): 회차별 (O − E) 의 부호검정·부호 뒤집기 순열검정,
        선택기끼리는 회차 단위 대응 비교.
      · 60장은 통계적 힘을 늘리려고 탐욕 선택을 60장까지 이은 것 (1개 교체·끝자리 제한 없음).
  (c) 관측: 실제 커트라인을 안 상태에서, 그 이내 모든 정수에 대한 단독번호 분류 로그손실 (위치만 / v4 ρ+쏠림 / v5 ρ+쏠림)
      · 위치 분포표는 세 모형이 같은 것을 쓴다. 커트라인 예측 오차는 이 점수에 들어 있지 않다.
  (d) 관측÷예측 보정비: 각 모형이 가장 덜 몰린다고 본 번호(상위 1%·5%)와 그 모형이 고른 15장에서, 실제 단독 수 ÷ 모형이 예측한 단독 수.
      1 이면 정확, 1 보다 작으면 모형이 낙관적.
      · 이 보정비는 '실제 커트라인·당첨 목록으로 정규화한 조건부 단독빈도의 사후 진단'이다. 상위 1%·5% 는 제외 무늬를 뺀
        정수 개수 기준 하위 1%·5% 이고, 예측 단독 수는 그 회차의 사후 위치 밀도 총합에 맞춰 다시 정규화한 값이다.
      · 커트라인 예측 오차까지 포함한 당첨확률의 보정이 아니고, 15장 실제 당첨의 보정도 아니다.
      · 설정을 정할 때 쓴 기준(λ 수준별 관측 합으로 정규화한 뒤 기대밀도 질량 하위 1% 의 관측÷예측이 0.85 이상)과도
        정의가 달라 그 0.85 와 직접 비교할 수 없다.
      같은 번호 묶음의 O/E(위치 평균 대비 배수)도 함께 낸다. 보정비는 '확률이 정직한가', O/E 는 '덜 몰린 번호를 잘 골라내는가(순위)'를 본다.
  (e) 추정: 15장 중 1장 이상 당첨확률 — 포아송 구조 모형 추정치 (가정 기반, 관측 당첨률 아님)
v5 의 대조 구성(표 3개, 바닥 0.6 — rho_model.ALT)도 나란히 낸다.

사용법: py compare_winprob.py
"""
import itertools, time
import numpy as np
from scipy import stats
import vault_model as vm
import report as rp
import rho_model as rm

ROWS = vm.load()
EPS = 1e-4
V4 = rp._load_v4()                       # (v4 report 모듈, v4 rho_model 모듈) 또는 None
REPLAY = (8, 9, 10)                      # 2026 1~7회차로 설정을 고정한 뒤의 과거 순차 재생 회차 (고정)
REPLAY_V51 = (11, 12, 13)                # v5 에는 전향이었지만 v5.1 구조를 고를 때 결과가 이미 나와 있던 회차 = v5.1 의 과거 순차 재생 (고정)
PROSPECTIVE_FROM = 14                    # 이 회차부터는 v5.1 고정 뒤에 결과가 나오는 전향 구간
PROSPECTIVE = f"2026 {PROSPECTIVE_FROM}회 이후 (v5.1 고정 뒤 전향 구간)"
SEGMENTS = [("2025년 14~35회차 (완전 수집, 그 해 이전 회차만 학습)", 2025, lambda t: 14 <= t <= vm.LAST_ROUND),
            ("2026년 2~7회차 (설계 때 이미 본 회차)", 2026, lambda t: 2 <= t <= 7),
            ("2026 8~10회 (R1~7 설정 고정 과거 순차 재생)", 2026, lambda t: t in REPLAY),
            ("2026 11~13회 (v5.1 과거 순차 재생. v5 에만 전향이었던 회차)", 2026, lambda t: t in REPLAY_V51),
            (PROSPECTIVE, 2026, lambda t: t >= PROSPECTIVE_FROM)]


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def digit_ratio(prev, wins):
    """구 v3 의 끝 한 자리 보정 (커트라인 70% 위쪽 당첨번호의 끝자리 비율, 가짜 관측 100개로 수축)."""
    cnt = np.zeros(10)
    for s in prev:
        w = np.asarray(wins[s])
        cnt += np.bincount(w[w > 0.7 * w[-1]] % 10, minlength=10)
    return (cnt + 100) / (cnt.sum() / 10 + 100)


def logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def v3_pool(t, wins, cs, year):
    """구 v3 의 추천 15장. 분포표 회차는 그 해에 맞는 규칙으로 고른다."""
    rp3 = rp._load_v3()
    w = {s: [int(v) for v in ws] for s, ws in wins.items() if s < t}
    band, prev = rp.v3_rounds(rp3, t, w, year)
    return np.array(rp3.pick15(cs, rp3.win_table(band, prev, w)))


def sign_flip_p(d):
    """회차별 차이 d 의 합이 0 이라는 가설에 대한 양쪽 부호 뒤집기 순열검정. 12회 이하는 전수, 그보다 많으면 10만 번 모의."""
    d = np.asarray(d, float)
    obs = abs(d.sum())
    if len(d) <= 12:
        s = np.array(list(itertools.product((-1.0, 1.0), repeat=len(d))))
    else:
        s = np.random.default_rng(0).choice((-1.0, 1.0), size=(100_000, len(d)))
    return float((np.abs(s @ d) >= obs - 1e-12).mean())


def sign_p(d):
    """회차별 차이 d 의 부호검정 (양쪽, 0 은 제외). 반환: (양수 회차 수, 0 이 아닌 회차 수, p)."""
    d = np.asarray(d, float)
    pos, n = int((d > 0).sum()), int((d != 0).sum())
    return pos, n, (float(stats.binomtest(pos, n, 0.5).pvalue) if n else float("nan"))


class Acc:
    """번호 묶음의 관측 지표를 회차별로 쌓는다."""
    def __init__(self):
        self.n = self.incut = 0
        self.O, self.E, self.Em = [], [], []            # 회차별 겹침 수, 사후 위치 기대, 그 모형이 예측한 단독 수

    def add(self, xs, c, W, e_at, pred_at):
        xs = np.asarray(xs)
        self.n += len(xs)
        self.incut += int((xs <= c).sum())
        e = e_at(xs)
        ok = ~np.isnan(e)
        self.O.append(float(np.isin(xs, W).sum()))
        self.E.append(float(e[ok].sum()))
        self.Em.append(float(pred_at(xs[ok]).sum()) if pred_at is not None else float("nan"))

    def diff(self):
        return np.array(self.O) - np.array(self.E)

    def line(self):
        O, E = sum(self.O), sum(self.E)
        pos, n, ps = sign_p(self.diff())
        return (f"{self.n:>6d} | {self.incut / self.n:6.1%} | {int(O):>5d} | {E:7.1f} | {O / E if E else float('nan'):5.2f} | "
                f"{pos:>2d}/{n:<2d} | {fmt_p(ps)} | {fmt_p(sign_flip_p(self.diff()))}")

    def calib(self):
        return sum(self.O) / sum(self.Em) if sum(self.Em) > 0 else float("nan")


def paired(a, b, label):
    d = a.diff() - b.diff()
    pos, n, ps = sign_p(d)
    return f"  {label}: 앞쪽이 높은 회차 {pos}/{n}, 부호검정 p {'' if ps < 0.001 else '= '}{fmt_p(ps)}, 순열검정 p {'' if sign_flip_p(d) < 0.001 else '= '}{fmt_p(sign_flip_p(d))}, 회차 평균 차이 {d.mean():+.3f}"


def run(label, year, keep):
    wins = rm.load_wins(year)
    tests = [t for t in rm.complete_rounds(year) if keep(t)]
    if not tests:
        return None
    names = ["무작위(후보 범위 전체)", "구 v3 15장", "구 v4 15장", "v5 15장", "v5 대조 구성 15장", "구 v4 60장", "v5 60장", "구 v4 후보 전체", "v5 후보 전체"]
    acc = {n: Acc() for n in names}
    models = ("v4", "v5", "대조")
    kinds = ("위치만", "끝 한 자리", "v4 ρ+쏠림", "v5 ρ+쏠림", "대조 ρ+쏠림")
    ll = {k: [] for k in kinds}
    ll_top = {k: 0.0 for k in kinds}
    n_round, n_top = [], 0
    tail = {m: {q: [0.0, 0.0, 0.0] for q in (0.01, 0.05)} for m in models}   # [관측, 모형 예측, 사후 위치 기대]
    var_ll = {v: 0.0 for v in (("all", "tgt2", "prior25") if year == 2026 else ("all", "tgt2"))}
    herd = dict(n=0, O=0.0, p_old=0.0, p_new=0.0, ll_none=0.0, ll_old=0.0, ll_new=0.0)
    m15 = {"무작위 15장": [], "구 v3 15장 (v5 모형으로 평가)": [], "구 v4 15장 (v4 자체 추정)": [], "구 v4 15장 (v5 모형으로 평가)": [],
           "v5 15장": [], "v5 대조 구성 15장 (자체 추정)": []}
    print(f"\n===== {label}: {tests[0]}~{tests[-1]}회차 중 {len(tests)}회 =====")
    print("회차  예측    오차폭  실제    | 컷 이내 v3/v4/v5 | 단독번호 겹침 v3/v4/v5 | 추정 15장 v4(자체) → v5 | v5 평균ρ")
    for t in tests:
        rec = rp.recommend(ROWS, t, year, with_v3=False)
        alt = rp.recommend(ROWS, t, year, with_v3=False, rho_kw=rm.ALT)
        r4 = rp.v4_recommend(ROWS, t, year)
        if rec is None or r4 is None:
            continue
        w = wins[t]; c = int(w[-1])
        x, o, e, u = rm.round_arrays(year, t)          # 실제 회차의 번호별: 단독 여부, 사후 위치 밀도(띠폭 400), λ−1
        n_last = int(x[-1])
        anc, cs, tab = rec["anc"], rec["cs"], rec["tab"]
        hm_new = rm.herding_mult(x, **anc)
        hm_old = V4[1].herding_mult(x, **anc)
        rho = {"v4": r4["model"].rho(x) * hm_old, "v5": rec["model"].rho(x) * hm_new, "대조": alt["model"].rho(x) * hm_new}
        ok_x = ~rm.is_excluded(x)
        pred = {}
        for m in models:                               # 사후 위치 밀도 위에서 그 모형이 예측하는 번호별 단독 확률 (합은 실제 합에 맞춤)
            mult = rho[m] * np.exp(-(rho[m] - 1) * (u + 1))
            pred[m] = e * mult * (e[ok_x].sum() / (e[ok_x] * mult[ok_x]).sum())

        def e_at(xs):
            xs = np.asarray(xs)
            out = np.full(len(xs), np.nan)
            ok = (xs >= rm.X_MIN) & (xs <= n_last)
            out[ok] = e[xs[ok] - rm.X_MIN]
            return out

        at = {m: (lambda xs, m=m: pred[m][np.asarray(xs) - rm.X_MIN]) for m in models}
        v3p = v3_pool(t, wins, cs, year)
        v4p, v5p, altp = np.array(r4["picks"]), np.array(rec["picks"]), np.array(alt["picks"])
        v4_60 = np.array(V4[0].pick15(r4["cand"], r4["rho_c"], cs, tab["lam"], k=60, cap=None, swap=False)[0])
        v5_60 = np.array(rp.pick15(rec["cand"], rec["rho_c"], cs, tab["lam"], k=60, cap=None, swap=False)[0])
        rng_all = np.arange(rec["range"][0], rec["range"][1] + 1)
        for nm, xs, m in (("무작위(후보 범위 전체)", rng_all, None), ("구 v3 15장", v3p, None), ("구 v4 15장", v4p, "v4"), ("v5 15장", v5p, "v5"),
                          ("v5 대조 구성 15장", altp, "대조"), ("구 v4 60장", v4_60, "v4"), ("v5 60장", v5_60, "v5"),
                          ("구 v4 후보 전체", r4["cand"], "v4"), ("v5 후보 전체", rec["cand"], "v5")):
            acc[nm].add(xs, c, w, e_at, at[m] if m else None)
        # (d) 각 모형이 가장 덜 몰린다고 본 번호 (제외 무늬를 뺀 정수 중 ρ 하위 1%·5%)
        for m in models:
            od = np.argsort(rho[m][ok_x])
            for q in tail[m]:
                g = od[:max(1, int(q * len(od)))]
                tail[m][q][0] += o[ok_x][g].sum(); tail[m][q][1] += pred[m][ok_x][g].sum(); tail[m][q][2] += e[ok_x][g].sum()
        # (e) 모형 추정
        ev5 = lambda xs: rp.evaluate(xs, rp.rho_eff_of(xs, rec["model"], anc), cs, tab["lam"])[1]
        m15["무작위 15장"].append(rp.random_eval(rec["range"][0], rec["range"][1], rec["model"], anc, cs, tab["lam"])[1])
        m15["구 v3 15장 (v5 모형으로 평가)"].append(ev5(v3p)); m15["구 v4 15장 (v4 자체 추정)"].append(r4["m15"])
        m15["구 v4 15장 (v5 모형으로 평가)"].append(ev5(v4p)); m15["v5 15장"].append(rec["m15"]); m15["v5 대조 구성 15장 (자체 추정)"].append(alt["m15"])
        print(f"{t:>3}{'★' if (t-1)%7 in vm.TARGET else ' '} {rec['p']:>7,.0f}  {rec['sd']:.2f}  {c:>7,} |   {int((v3p<=c).sum()):>2d} / {int((v4p<=c).sum()):>2d} / {int((v5p<=c).sum()):>2d}   |"
              f"      {int(np.isin(v3p, w).sum())} / {int(np.isin(v4p, w).sum())} / {int(np.isin(v5p, w).sum())}         |  {r4['m15']:5.1%} → {rec['m15']:5.1%}      | {np.mean(rec['rho']):.2f}", flush=True)
        # (c) 로그손실: 실제 커트라인 이내 모든 정수 (x ≥ 1000). 위치 분포표는 공통.
        r = x / c
        k = rp.band_index(r)
        fb = np.clip(tab["f"][k], EPS, rp.F_MAX)
        lam = tab["lam"][k]
        ratio = digit_ratio(tab["prev"], wins)
        f_of = lambda rr: rr * lam * np.exp(-rr * lam)
        preds = {"위치만": fb, "끝 한 자리": np.minimum(fb * ratio[x % 10], rp.F_MAX),
                 "v4 ρ+쏠림": f_of(rho["v4"]), "v5 ρ+쏠림": f_of(rho["v5"]), "대조 ρ+쏠림": f_of(rho["대조"])}
        top = r > 0.8
        for nm, p in preds.items():
            ll[nm].append(logloss(o, p)); ll_top[nm] += logloss(o[top], p[top])
        n_round.append(len(x)); n_top += int(top.sum())
        r5 = rec["model"].rho(x)
        for v in var_ll:
            lv = rp.density_table(t, wins, year, v)["lam"][k]
            var_ll[v] += logloss(o, r5 * lv * np.exp(-r5 * lv))
        z = (hm_new > 1.0001) | (hm_old > 1.0001)
        if z.any():
            herd["n"] += int(z.sum()); herd["O"] += o[z].sum()
            herd["p_old"] += f_of(r5 * hm_old)[z].sum(); herd["p_new"] += f_of(r5 * hm_new)[z].sum()
            herd["ll_none"] += logloss(o[z], f_of(r5)[z]); herd["ll_old"] += logloss(o[z], f_of(r5 * hm_old)[z]); herd["ll_new"] += logloss(o[z], f_of(r5 * hm_new)[z])

    n_all = sum(n_round)
    print("\n(a)(b) 관측 지표 — 번호 수 | 실제 커트라인 이내 | 단독번호 겹침 O | 사후 위치 기대 E | O/E | O>E 인 회차 | 부호검정 p | 순열검정 p")
    for nm in names:
        print(f"  {nm:<16s} {acc[nm].line()}")
    print("  회차 단위 대응 비교 (회차별 O − E 의 차이):")
    print(paired(acc["v5 15장"], acc["구 v4 15장"], "v5 15장 − 구 v4 15장          "))
    print(paired(acc["v5 60장"], acc["구 v4 60장"], "v5 60장 − 구 v4 60장          "))
    print(paired(acc["v5 후보 전체"], acc["구 v4 후보 전체"], "v5 후보 전체 − 구 v4 후보 전체"))
    print(paired(acc["v5 15장"], acc["v5 대조 구성 15장"], "v5 15장 − v5 대조 구성 15장   "))
    print("  ※ E 는 그 회차의 실제 커트라인·당첨 목록으로 추정한 사후 위치 밀도의 합 (선택에는 쓰지 않음, 사후 진단 지표). 단독번호 겹침은 당첨이 아님.")
    print(f"\n(c) 단독번호 분류 로그손실 (실제 커트라인을 안 상태, 정수 1개당, 낮을수록 좋음) — 전체 {n_all:,}개 / 커트라인 80% 위 {n_top:,}개")
    per = {nm: np.array(ll[nm]) / np.array(n_round) for nm in kinds}
    for nm in kinds:
        note = ""
        if nm != "위치만":
            note = f"   '위치만'보다 낮은 회차 {int((per[nm] < per['위치만']).sum())}/{len(n_round)}"
        if nm in ("v5 ρ+쏠림", "대조 ρ+쏠림"):
            note += f" · 'v4 ρ+쏠림'보다 낮은 회차 {int((per[nm] < per['v4 ρ+쏠림']).sum())}/{len(n_round)} (순열검정 p {'' if sign_flip_p(per[nm] - per['v4 ρ+쏠림']) < 0.001 else '= '}{fmt_p(sign_flip_p(per[nm] - per['v4 ρ+쏠림']))})"
        print(f"  {nm:<10s} 전체 {sum(ll[nm]) / n_all:.5f}   80% 위 {ll_top[nm] / n_top:.5f}{note}")
    print("  분포표 선택(v5 ρ 기준, 전체): " + " · ".join(f"{v} {s / n_all:.5f}" for v, s in var_ll.items()))
    if herd["n"]:
        print(f"  쏠림 구간 안 정수 {herd['n']:,}개 (실제 단독 {int(herd['O'])}개): v5 ρ 에 배수 없음 {herd['ll_none'] / herd['n']:.5f} → 구 배수 {herd['ll_old'] / herd['n']:.5f}"
              f" → 새 배수 {herd['ll_new'] / herd['n']:.5f} | 예측 단독 수 구 배수 {herd['p_old']:.0f}, 새 배수 {herd['p_new']:.0f}")
    print("\n(d) 관측÷예측 보정비 (1 이면 정확, 1 보다 작으면 낙관) — 각 모형이 가장 덜 몰린다고 본 번호와 그 모형이 고른 번호")
    print("  ※ 실제 커트라인·당첨 목록으로 정규화한 조건부 단독빈도의 사후 진단 (상위 1%·5% 는 제외 무늬를 뺀 정수 개수 기준).")
    print("    커트라인 오차를 포함한 당첨확률이나 15장 실제 당첨의 보정이 아니며, 설정을 정할 때 쓴 기대밀도 질량 1% 기준(0.85)과도 정의가 다르다.")
    print("  모형     | 상위 1% 번호: 보정비 (관측/예측) · O/E | 상위 5% 번호: 보정비 (관측/예측) · O/E | 추천 15장 보정비 | 60장 | 후보 전체")
    for m, n15, n60, nc in (("v4", "구 v4 15장", "구 v4 60장", "구 v4 후보 전체"), ("v5", "v5 15장", "v5 60장", "v5 후보 전체"), ("대조", "v5 대조 구성 15장", None, None)):
        t1, t5 = tail[m][0.01], tail[m][0.05]
        print(f"  {m:<6s} | {t1[0] / t1[1]:.2f} ({int(t1[0])}건/{t1[1]:.0f}) · {t1[0] / t1[2]:.2f} | {t5[0] / t5[1]:.2f} ({int(t5[0])}건/{t5[1]:.0f}) · {t5[0] / t5[2]:.2f} | {acc[n15].calib():.2f} ({int(sum(acc[n15].O))}건/{sum(acc[n15].Em):.1f}) | "
              + (f"{acc[n60].calib():.2f}" if n60 else "  - ") + " | " + (f"{acc[nc].calib():.2f}" if nc else "  - "))
    print(f"\n(e) 15장 중 1장 이상 — {rp.NOTE}")
    for nm, v in m15.items():
        print(f"  {nm:<26s} 평균 {np.mean(v):5.1%}  (회차별 {min(v):.1%}~{max(v):.1%})")
    return dict(label=label, n=len(n_round), acc=acc, ll={nm: sum(ll[nm]) / n_all for nm in kinds}, per=per, tail=tail, m15={k: float(np.mean(v)) for k, v in m15.items()})


def main():
    if V4 is None:
        raise SystemExit("backup_20261227_v4 의 구 v4 선택기를 찾을 수 없어 비교할 수 없습니다.")
    t0 = time.time()
    for y in (2025, 2026):
        p = rm.partial_rounds(y)
        if p:
            print(f"{y}: 부분 수집 {', '.join(map(str, p))}회차는 ρ 적합·위치 분포·채점에서 제외 (당첨번호가 다 모인 {len(rm.complete_rounds(y))}회차만 사용)")
    print(f"아래 'v5' 는 현재 판({rm.VERSION})입니다. {rm.VERSION} 기준 전향 구간은 {PROSPECTIVE_FROM}회차부터이고, "
          f"{REPLAY_V51[0]}~{REPLAY_V51[-1]}회는 과거 순차 재생으로 따로 냅니다 (v5.1 구조를 고를 때 결과가 이미 나와 있었음).")
    print(f"{rm.VERSION} 구성: ρ = {rm.PI} + {1 - rm.PI:g}·exp(η), 표 4개(백·십, 십·일, 반복 구조 {rm.N_REP}범주, 천·백), 쏠림 배수 {rm.HERD_MULT['prev_max']}/{rm.HERD_MULT['same_prod']}/{rm.HERD_MULT['prev_cut']}"
          f" | 대조 구성: 표 3개, 바닥 {rm.ALT['pi']} | 구 v4: backup_20261227_v4 (쏠림 배수 {V4[1].HERD_MULT['prev_max']}/{V4[1].HERD_MULT['same_prod']}/{V4[1].HERD_MULT['prev_cut']})")
    out = []
    for seg in SEGMENTS:
        r = run(*seg)
        if r:
            out.append(r)
        elif seg[0] == PROSPECTIVE:
            print(f"\n===== {PROSPECTIVE}: 결과 대기 중 — 아직 결과가 나온 회차가 없습니다 ({PROSPECTIVE_FROM}회차 결과가 들어오면 자동으로 표시) =====")
    print("\n===== 구간 요약 (구 v4 → v5) =====")
    print("구간 | 회차 수 | 15장 컷 이내 | 15장 겹침 O (O/E) | 60장 겹침 O (O/E) | 후보 전체 O/E | 로그손실 위치만 / v4 / v5 / 대조 | 보정비 상위 1% v4 → v5 (대조) | 상위 1% O/E v4 → v5 (대조) | 보정비 15장 v4 → v5 | 추정 15장 v4 자체 → v5")
    for r in out:
        a = r["acc"]
        g = lambda n: f"{int(sum(a[n].O))} ({sum(a[n].O) / sum(a[n].E):.2f})"
        tl = lambda m: r["tail"][m][0.01][0] / r["tail"][m][0.01][1]
        to = lambda m: r["tail"][m][0.01][0] / r["tail"][m][0.01][2]
        print(f"{r['label']} | {r['n']} | {a['구 v4 15장'].incut / a['구 v4 15장'].n:.1%} → {a['v5 15장'].incut / a['v5 15장'].n:.1%} | {g('구 v4 15장')} → {g('v5 15장')} | "
              f"{g('구 v4 60장')} → {g('v5 60장')} | {sum(a['구 v4 후보 전체'].O) / sum(a['구 v4 후보 전체'].E):.2f} → {sum(a['v5 후보 전체'].O) / sum(a['v5 후보 전체'].E):.2f} | "
              f"{r['ll']['위치만']:.5f} / {r['ll']['v4 ρ+쏠림']:.5f} / {r['ll']['v5 ρ+쏠림']:.5f} / {r['ll']['대조 ρ+쏠림']:.5f} | {tl('v4'):.2f} → {tl('v5'):.2f} ({tl('대조'):.2f}) | {to('v4'):.2f} → {to('v5'):.2f} ({to('대조'):.2f}) | "
              f"{a['구 v4 15장'].calib():.2f} → {a['v5 15장'].calib():.2f} | {r['m15']['구 v4 15장 (v4 자체 추정)']:.1%} → {r['m15']['v5 15장']:.1%}")
    print("※ 보정비는 실제 커트라인·당첨 목록으로 정규화한 조건부 단독빈도의 사후 진단이다 (정수 개수 기준 상위 1%). 커트라인 오차를 포함한 확률이나")
    print("  15장 실제 당첨의 보정이 아니고, 설정을 정할 때 쓴 기대밀도 질량 1% 기준(0.85)과 직접 비교할 수 없다.")
    print("※ 2026 8~10회는 1~7회차로 설정을 고정한 과거 순차 재생이다 (회차별 학습 누수 없음, 독립 미열람 검증은 아님).")
    print(f"※ 2026 {REPLAY_V51[0]}~{REPLAY_V51[-1]}회도 v5.1 에는 과거 순차 재생이다 (v5.1 구조를 고를 때 결과가 이미 나와 있었다. 고르는 데 쓰지는 않았고 회차별 학습 누수도 없다).")
    print(f"  v5.1 을 고정한 뒤에 결과가 나오는 전향 구간은 {PROSPECTIVE_FROM}회차부터다" + ("." if any(r["label"] == PROSPECTIVE for r in out) else " (아직 결과 대기 중)."))
    print(f"\n현재 설정: DENSITY_VARIANT={rp.DENSITY_VARIANT}, USE_HERDING={rp.USE_HERDING}  [{time.time() - t0:.0f}초]")


if __name__ == "__main__":
    main()
