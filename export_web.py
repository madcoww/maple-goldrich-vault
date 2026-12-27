#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""웹 뽑기 페이지(docs/index.html)가 읽는 자료를 만든다.

    python export_web.py        →  docs/data.json (예측·후보·ρ 표, 150KB 이하), docs/wins.json (2026 당첨번호, 페이지의 당첨번호 보기용)

wins.json 은 회차 번호를 열쇠로 쓴다: {"gold": {"1": [...], "2": [...]}, "dia": {"1": [...]}}.
번호가 정원만큼 모인 회차만 담고, 앞 회차가 빠져 있어도 뒤 회차의 열쇠는 그대로다 (순서로 세지 않는다).

data.json 은 서버 없이 브라우저에서 v5 식 P0 = exp(−ρ·λ(x/c)) 를 그대로 계산할 수 있게 필요한 값만 담는다.
  gold / dia . next_round
    cut_quantiles   커트라인 분포의 등분위 표본 256개 (파이썬 쪽은 1,024개. 차이는 README 의 검증 항목 참조)
    edges, lam      커트라인 대비 위치 구간과 구간별 평균 응모 인원 λ
    herding_zones   쏠림 구간 (lo~hi 번호에 ρ × mult)
    candidates      v5 후보 번호와 ρ(쏠림 배수 포함). 용량 때문에 묶어서 담는다:
                    번호 = x0 + dx 의 누적합, ρ = rho ÷ 10000   (예: x0 15282, dx [0, 13, …], rho [7831, …])
    exact_picks     model/report.py 와 같은 고정 15개 (+ exact_m15, exact_mean_rho, dep_range)
    rho             ρ 모형 계수 표 (pi, ht, tu, rep, th). 구간을 직접 지정했을 때 후보 밖 번호의 ρ 를 계산하는 데 쓴다
내용이 그대로면 파일을 다시 쓰지 않는다 (generated_at 만 바뀌는 빈 커밋을 막기 위해).
"""
import contextlib
import csv
import json
import math
import os
import sys
from datetime import datetime
from statistics import NormalDist

sys.dont_write_bytecode = True
import pick                                       # noqa: E402
from pick import np, rm, rp, vm                   # noqa: E402

DOCS = pick.ROOT / "docs"
N_Q_WEB = 256                                     # 브라우저 계산용 커트라인 분위수 개수
SIZE_LIMIT = 150_000                              # data.json 목표 상한 (바이트)
YEAR = pick.YEAR
_Z_WEB = [NormalDist().inv_cdf((i + 0.5) / N_Q_WEB) for i in range(N_Q_WEB)]


def _r(v, nd=4):
    return None if v is None else round(float(v), nd)


def _iso(d):
    return d.isoformat()


def forecast_row(info, p, sd):
    lo50, hi50, lo80, hi80 = pick.intervals(p, sd)
    return dict(round=info["round"], date=_iso(info["start"]), end_date=_iso(info["end"]), prize=info["prize"],
                is_target=info["is_target"], is_holiday=info["is_holiday"],
                cutline=round(p), lo50=round(lo50), hi50=round(hi50), lo80=round(lo80), hi80=round(hi80))


def pack_candidates(cand, rho_c):
    xs = [int(x) for x in cand]
    return dict(x0=xs[0], dx=[0] + [b - a for a, b in zip(xs, xs[1:])], rho=[int(round(float(r) * 10000)) for r in rho_c])


def rho_tables(model):
    e = [round(float(v), 6) for v in model.eta]
    return dict(pi=model.pi, use_th=bool(model.use_th), ht=e[rm.O_HT:rm.O_HT + 100], tu=e[rm.O_TU:rm.O_TU + 100],
                rep=e[rm.O_REP:rm.O_REP + 10], th=e[rm.O_TH:rm.O_TH + 100])


def next_section(b, baseline_hi):
    """다음 회차를 브라우저에서 그대로 계산하는 데 필요한 값."""
    rec = b["rec"]
    lam, cs = rec["tab"]["lam"], rec["cs"]
    out = forecast_row(b["info"], rec["p"], rec["sd"])
    P = rp.p_matrix(rec["picks"], rec["rho_eff"], cs, lam)
    d_lo, d_hi = rp.dependence_range(P)
    pool, _ = pick.calm_pool(rec)
    out.update(
        sd=_r(rec["sd"]), model_a=_r(rec["pa"], 0), model_b=_r(rec["pb"], 0), ref_diag=None,
        edges=list(rp.EDGES), lam=[_r(v, 5) for v in lam],
        herding_zones=[dict(label=z["label"], lo=z["lo"], hi=z["hi"], mult=z["mult"]) for z in rec["zones"]],
        cut_quantiles=[round(rec["p"] * math.exp(rec["sd"] * z), 2) for z in _Z_WEB],
        exact_picks=list(rec["picks"]), exact_m15=_r(rec["m15"]), exact_mean_rho=_r(np.mean(rec["rho"])),
        dep_range=[_r(d_lo), _r(d_hi)],
        range=[int(rec["range"][0]), int(rec["range"][1])], calm_pool_size=int(len(pool)),
        candidates=pack_candidates(rec["cand"], rec["rho_c"]),
        rho=rho_tables(rec["model"]),
        baseline=None,
    )
    if baseline_hi:
        zoned = pick._Zoned(rec["model"], rec["zones"])
        _, b15, _ = rp.random_eval(1, baseline_hi, zoned, None, cs, lam)
        out["baseline"] = dict(random_m15=_r(b15), prev_max=int(baseline_hi))
    return out


def gold_section():
    rows = vm.load()
    stat = {int(r["회차"]): r for r in csv.DictReader(open(vm.DATA, encoding="utf-8-sig")) if r["연도"] == str(YEAR) and r["커트라인"]}
    recent = []
    for t in sorted(stat):
        info = pick.gold_round_info(t)
        recent.append(dict(round=t, date=_iso(info["start"]), prize=info["prize"], is_target=info["is_target"],
                           cutline=int(stat[t]["커트라인"]), min=int(stat[t]["최소"] or 0), median=int(stat[t]["중앙값"] or 0)))
    try:
        b = pick.build("gold")
    except pick.EventOver:
        b = None
    done = b["done"] if b else rp.completed_round()
    out = dict(latest_round=done, rounds=vm.LAST_ROUND, winners=pick.FULL, prizes=list(vm.PRIZE_2026), targets=sorted(vm.TARGET),
               recent_results=recent, upcoming=[], next_round=None)
    if b is None:
        return out
    for t in range(done + 1, min(done + 7, vm.LAST_ROUND) + 1):
        p, _, _, sd = vm.predict_final(rows, t, data_before=done + 1)
        out["upcoming"].append(forecast_row(pick.gold_round_info(t), p, sd))
    prev_max = max(r["cut"] for r in b["use"] if r["year"] == YEAR)
    nxt = next_section(b, prev_max)
    pr = vm.pair_ratio(b["use"], b["t"])
    nxt["ref_diag"] = None if pr is None else round(pr["by_median"])
    assert out["upcoming"][0]["cutline"] == nxt["cutline"], "다음 회차 예측이 두 계산에서 다릅니다"
    out["next_round"] = nxt
    return out


def dia_section():
    w25, w26 = pick.dia_wins(2025), pick.dia_wins(YEAR)
    row = lambda r, w: dict(round=r, cutline=int(w[-1]), min=int(w[0]), median=round(float(np.median(w))), n=int(len(w)))  # noqa: E731
    recent = []
    for r in sorted(w26):
        info = pick.dia_round_info(r)
        recent.append(dict(row(r, w26[r]), date=_iso(info["start"]), end_date=_iso(info["end"]), prize=info["prize"]))
    try:
        b = pick.build("dia")
    except pick.EventOver:
        b = None
    done = b["done"] if b else pick.dia_done()
    out = dict(latest_round=done, rounds=pick.DIA_ROUNDS, winners=pick.DIA_FULL[YEAR], prizes=list(pick.DIA_PRIZE), note=pick.DIA_NOTE,
               prior_mult=pick.DIA_PRIOR_MULT, recent_results=recent, history_2025=[row(r, w25[r]) for r in sorted(w25)],
               upcoming=[], next_round=None)
    if b is None:
        return out
    c25 = {r: int(w[-1]) for r, w in w25.items()}
    c26 = {r: int(w[-1]) for r, w in w26.items() if r <= done}
    for t in range(done + 1, pick.DIA_ROUNDS + 1):
        if t in c25:
            p, _, _ = pick.dia_forecast(t, c25, c26)
            out["upcoming"].append(forecast_row(pick.dia_round_info(t), p, pick.DIA_SD))
    nxt = next_section(b, max(c26.values()) if c26 else None)
    g = b["rec"]["gold_used"]                         # ρ 를 맞춘 황금 금고 자료 범위 (페이지 안내문용)
    nxt.update(mult=_r(b["rec"]["mult"]), n_obs=b["rec"]["n_obs"], base_2025=b["rec"]["base25"],
               rho_gold=dict(text=pick.gold_rounds_text(g), upto_2026=g["r26"][-1] if g["r26"] else 0, basis=g["basis"]))
    assert out["upcoming"][0]["cutline"] == nxt["cutline"], "다음 라운드 예측이 두 계산에서 다릅니다"
    out["next_round"] = nxt
    return out


def build_payload():
    return dict(
        generated_at=datetime.now(pick.KST).isoformat(timespec="seconds"),
        model_version="v5", source="mesinsa.kr/vault",
        event=dict(year=YEAR, start=_iso(vm.START[YEAR]), end=_iso(vm.rdate(YEAR, vm.LAST_ROUND))),
        picker=dict(n_pick=rp.N_PICK, gap=rp.GAP, max_same_end3=rp.MAX_SAME_END3, spread=pick.SPREAD, block=rp.BLOCK, per_block=rp.PER_BLOCK,
                    x_min=rm.X_MIN, x_max=rp.X_MAX, meme_last4=list(rm.MEME_LAST4), note=rp.NOTE),
        gold=gold_section(), dia=dia_section(),
    )


def wins_by_round(rounds, full):
    """{"회차": 당첨번호 목록}. 목록에서의 자리(1부터)가 곧 회차이고, 번호가 정원만큼 모인 회차만 담는다.
    덜 모인 회차를 건너뛰어도 뒤 회차의 열쇠가 당겨지지 않는다."""
    return {str(i + 1): list(w) for i, w in enumerate(rounds) if pick._complete(w, full)}


def write_if_changed(path, obj, ignore=()):
    """내용이 같으면(ignore 열쇠 제외) 그대로 둔다. 반환: 새로 썼는지."""
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if {k: v for k, v in old.items() if k not in ignore} == {k: v for k, v in obj.items() if k not in ignore}:
                return False
        except ValueError:
            pass
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    os.replace(tmp, path)
    return True


def main():
    for s in (sys.stdout, sys.stderr):                         # 옛 콘솔 글자판에 없는 글자가 있어도 멈추지 않게
        with contextlib.suppress(Exception):
            s.reconfigure(errors="replace")
    DOCS.mkdir(exist_ok=True)
    payload = json.loads(json.dumps(build_payload()))          # 파일에 쓰일 값(반올림·자료형)으로 맞춘 뒤 비교한다
    changed = write_if_changed(DOCS / "data.json", payload, ignore=("generated_at",))
    raw = json.loads(pick.WINS.read_text(encoding="utf-8"))
    wins = dict(gold=wins_by_round(raw.get("gold", []), pick.FULL), dia=wins_by_round(raw.get("dia", []), pick.DIA_FULL[YEAR]))
    changed_w = write_if_changed(DOCS / "wins.json", wins)
    size = (DOCS / "data.json").stat().st_size
    g, d = payload["gold"], payload["dia"]
    nxt = lambda s, unit: f"다음 {s['next_round']['round']}{unit} 예측 {s['next_round']['cutline']:,}" if s["next_round"] else "종료"  # noqa: E731
    print(f"docs/data.json {'갱신' if changed else '변경 없음'} ({size:,} bytes) · 황금 {g['latest_round']}회차까지, {nxt(g, '회차')}"
          f" / 다이아 {d['latest_round']}라운드까지, {nxt(d, '라운드')}")
    print(f"docs/wins.json {'갱신' if changed_w else '변경 없음'} ({(DOCS / 'wins.json').stat().st_size:,} bytes)")
    if size > SIZE_LIMIT:
        msg = f"docs/data.json 이 {SIZE_LIMIT:,} bytes 를 넘었습니다 ({size:,})."
        print(f"::warning::{msg}" if os.environ.get("GITHUB_ACTIONS") == "true" else f"※ {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
