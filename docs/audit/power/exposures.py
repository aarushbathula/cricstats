"""Exposure counts only (sample sizes), no effects: pairs per league, venue match counts, wicket kinds, balls per player-season."""
import json, collections, numpy as np, pandas as pd
from t20skill import asof, ingest
from t20skill.config import RAW, LEAGUES
d = asof.table("all_leagues"); f = d[d.fit_ok]
# (a) adjacent-window pairs with >=120 faced balls (batting) / >=120 deliveries (bowling), by league and pooled over leagues
for side, key, ok in (("bat", "batter_pid", f.faced == 1), ("bowl", "bowler_pid", f.faced >= 0)):
    g = f[ok].groupby(["league", key, "season"]).size().rename("n").reset_index()
    g = g[g.n >= 120]
    nxt = g.assign(season=g.season - 1)
    pl = g.merge(nxt, on=["league", key, "season"]).groupby("league").size()
    gp = f[ok].groupby([key, "season"]).size().rename("n").reset_index(); gp = gp[gp.n >= 120]
    pooled = gp.merge(gp.assign(season=gp.season - 1), on=[key, "season"]).shape[0]
    print(side, "pairs by league:", pl.to_dict(), "| sum", int(pl.sum()), "| all leagues pooled per player", pooled)
# (b) matches per venue (IPL) and per league
m = asof.table("matches"); mf = m[m.fit_ok]
vc = mf.venue_c.value_counts(); print("IPL fit matches", len(mf), "venues", len(vc), "with >=15:", int((vc >= 15).sum()), "quartiles", vc.quantile([.25,.5,.75]).tolist())
mm = f.groupby(["league", "match_id"]).venue_c.first().reset_index(); print("matches by league:", mm.groupby("league").size().to_dict())
vcl = mm.groupby(["league", "venue_c"]).size(); print("league-venues with >=15 matches:", int((vcl >= 15).sum()), "of", len(vcl))
# (c) wicket kinds, bowler-season exposure (IPL raw)
kinds = collections.Counter(); per = collections.defaultdict(lambda: collections.Counter()); balls = collections.Counter()
for mid, j in ingest.read_folder(RAW / "cricsheet_json"):
    seas = j["info"]["dates"][0][:4]
    for inn in j["innings"]:
        if inn.get("super_over"): continue
        for ov in inn.get("overs", []):
            for dl in ov["deliveries"]:
                b = dl["bowler"]
                if not dl.get("extras", {}).get("wides") and not dl.get("extras", {}).get("noballs"): balls[(b, seas)] += 1
                for w in dl.get("wickets", []):
                    kinds[w["kind"]] += 1
                    per[(b, seas)][w["kind"]] += 1
tot = sum(kinds.values()); print("IPL wicket kinds:", {k: v for k, v in kinds.most_common()}, "total", tot)
ctrl = {"bowled", "lbw", "caught and bowled", "stumped", "hit wicket"}; 
bs = pd.DataFrame({"balls": pd.Series(balls)}); bs["ctrl"] = [sum(per[i][k] for k in ("bowled", "lbw")) for i in bs.index]; bs["caught"] = [per[i]["caught"] for i in bs.index]
bs = bs[bs.balls >= 60]; print("bowler-seasons >=60 legal balls:", len(bs), " mean balls", round(bs.balls.mean(), 1), " mean bowled+lbw", round(bs.ctrl.mean(), 2), " mean caught", round(bs.caught.mean(), 2), " per-ball rates", round(bs.ctrl.sum() / bs.balls.sum(), 4), round(bs.caught.sum() / bs.balls.sum(), 4))
car = bs.reset_index().groupby("level_0").agg(balls=("balls", "sum"), ctrl=("ctrl", "sum"), caught=("caught", "sum")); car = car[car.balls >= 600]
print("bowler careers >=600 legal balls (IPL):", len(car), "median balls", int(car.balls.median()), "median bowled+lbw", int(car.ctrl.median()))
# (d) batting exposures
ip = asof.table("ipl"); ip = ip[ip.fit_ok & (ip.faced == 1)]
pm = ip.groupby(["batter_pid", "season", "match_id"]).size().rename("b").reset_index()
ps = pm.groupby(["batter_pid", "season"]).agg(matches=("b", "size"), balls=("b", "sum")).reset_index()
print("IPL batter-seasons:", len(ps), " >=8 matches:", int((ps.matches >= 8).sum()), " mean balls per match for them", round(ps[ps.matches >= 8].balls.sum() / ps[ps.matches >= 8].matches.sum(), 1))
