"""Acceptance gate for the two languages of the workbench.

Run:  python -m src.check_i18n      (about half a minute; exit code 1 if any gate fails)

The dictionaries are compared key by key. Then app.py is run headless in English and Turkish for the same players and filters, and both pages are laid side by side: every
element must be there twice, with the same numbers, and no English sentence may be left in the Turkish page. It reads the app bundle only and needs no database.
"""
from __future__ import annotations

import ast
import json
import logging
import re
import string
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src import role_recipes as rr
from src.workbench import data, i18n, logic
from src.workbench import tab_evidence as ev
from src.workbench import ui

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "app.py", *(p for p in sorted((ROOT / "src/workbench").glob("*.py")) if p.name != "i18n.py")]
NOW, REG = data.SEASONS[0], data.REG
# Texts that are meant to be equal in both languages.
SAME = {"Language · Dil", "EN", "TR", "Sezon", "covid", "Model", "GMM", "23-26"}
WORD = re.compile(r"[^\W\d_]{3,}")
# Element fields that a visitor reads; everything else (ids, colours, formats, layout) is only compared for equality.
FIELDS = {"label", "body", "help", "placeholder", "options", "content", "delta", "alt", "altText", "tooltip", "text"}


# ---------------------------------------------------------------------------
# A page as a flat list of texts
# ---------------------------------------------------------------------------
def leaves(x, path: str = ""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v, path)
    elif isinstance(x, str):
        yield path, x


def chart_texts(spec: dict):
    for d in spec["data"]:
        yield from ((f"chart.{k}", d[k]) for k in ("name", "hovertemplate") if isinstance(d.get(k), str))
        for k in ("text", "x", "y"):
            yield from ((f"chart.{k}", v) for v in (d.get(k) if isinstance(d.get(k), list) else []) if isinstance(v, str))
    for a in ("xaxis", "yaxis"):
        yield f"chart.{a}", (spec["layout"].get(a, {}).get("title") or {}).get("text") or ""
        yield from ((f"chart.{a}.tick", str(v)) for v in spec["layout"].get(a, {}).get("ticktext") or [])


def texts(at) -> list[tuple[str, str]]:
    """Every text of the page with its place, in page order."""
    from google.protobuf.json_format import MessageToDict
    out: list[tuple[str, str]] = []

    def walk(block) -> None:
        for e in block.children.values():
            kind, p = getattr(e, "type", type(e).__name__), getattr(e, "proto", None)
            if p is not None:
                d = MessageToDict(p)
                out.extend((f"{kind}.{k}", v) for k, v in leaves(d) if k.split(".")[-1] in FIELDS)
                if kind == "plotly_chart":
                    out.extend((f"{kind}.{k}", v) for k, v in chart_texts(json.loads(d["spec"])))
                if kind in ("dataframe", "table"):
                    config, t = json.loads(d.get("columns") or "{}"), e.value
                    for c in t:
                        x = config.get(str(c)) or {}
                        out.append((f"{kind}.header", x.get("label") or str(c)))
                        out.append((f"{kind}.help", x.get("help") or ""))
                    out.extend((f"{kind}.cell", v) for row in t.itertuples(index=kind == "table", name=None) for v in row if isinstance(v, str))
            if hasattr(e, "children"):
                walk(e)
    walk(at._tree)
    return out


def blocks(x):
    """Every container of the page."""
    for b in x.children.values():
        if hasattr(b, "children"):
            yield b
            yield from blocks(b)


def app(lang: str | None = None, **state):
    from streamlit.testing.v1 import AppTest
    logging.getLogger("streamlit").setLevel(logging.CRITICAL)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    for k, v in (({"lang": lang} if lang else {}) | state).items():
        at.session_state[k] = v
    return at


def render(name: str, lang: str | None, state: dict) -> tuple[str, str | None, list, list[str], list]:
    """One page: its texts, its exceptions and the English column names of its tables."""
    at = app(lang, **state).run()
    return name, lang, texts(at), [e.message for e in at.exception], [(list(t.value), len(t.value)) for t in at.dataframe]


# ---------------------------------------------------------------------------
# Dictionaries
# ---------------------------------------------------------------------------
def fields(x: str) -> set:
    """Placeholders with their number format, also those of Plotly."""
    return {(name, spec) for _, name, spec, _ in string.Formatter().parse(x) if name is not None}


def check_dictionaries(g) -> None:
    en, tr = i18n.EN, i18n.TR
    gap = sorted(set(en) ^ set(tr))
    g.add("EN and TR have the same keys", not gap, gap or f"{len(en)} keys", "same keys")
    empty = [f"{n}: {k}" for n, d in i18n.STRINGS.items() for k, v in d.items() if not isinstance(v, str) or not v.strip()]
    empty += [f"term: {k}" for d in i18n.TERMS.values() for k, v in d.items() if not isinstance(v, str) or not v.strip()]
    g.add("no text is empty", not empty, empty or "0 empty", "0")
    both = sorted(set(en) & set(tr))
    bad = [k for k in both if fields(en[k]) != fields(tr[k])]
    g.add("same placeholders and number formats in both languages", not bad, bad or f"{sum(bool(fields(en[k])) for k in both)} texts with placeholders", "same")
    marks = lambda x: (x.count("**"), x.count("`"), x.count("\n"), tuple(re.findall(r"\]\((.*?)\)", x)), re.match(r"#*", x)[0])
    bad = [k for k in both if marks(en[k]) != marks(tr[k])]
    g.add("same bold text, code, headings and links in both languages", not bad, bad or f"{len(both)} texts", "same")
    bad = [k for k in both if en[k] == tr[k] and WORD.search(re.sub(r"\{.*?\}|<.*?>", "", en[k])) and en[k] not in SAME]
    g.add("no Turkish text is a copy of the English one", not bad, bad or "0 copies", "0")

    strings, called = set(), set()
    for p in SOURCES:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.add(node.value)
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "text" and node.args and isinstance(node.args[0], ast.Constant):
                called.add(node.args[0].value)
    unknown, idle = sorted(called - set(en)), sorted(k for k in en if k not in strings and k.rsplit(".", 1)[0] not in strings and k not in ("app.language", "num.unit"))         # those two are used inside i18n.py
    g.add("every key the app asks for exists, and every key is used", not unknown and not idle, unknown + idle or f"{len(called)} direct calls", "none missing, none idle")


def data_terms() -> dict[str, set]:
    """English values that the data, the reports and the rules bring to the screen."""
    b, table = data.report("backtest"), {k: data.table(v) for k, v in data.TABLES.items()}
    seen = lambda c, *kinds: {x for k in kinds for x in table[k][c].dropna().unique()}
    misses = pd.DataFrame([m for pool in b["misses_2024_25"].values() for v in pool.values() if isinstance(v, list) for m in v])
    plain = lambda k: rr.oop_col(k.lstrip("-")).removesuffix("_lg_pos_pct").replace("padj_", "").replace("_p90", "").replace("_", " ")
    return {"pool": set(ui.POOLS), "position": set(ui.POSITIONS.values()), "foot": seen("foot", "out", "gk"), "cluster": seen("cluster", "out"),
            "role": seen("ip_role", "out", "gk") | seen("oop_role", "out", "gk") | seen("ip_role_secondary", "out") | {r["label"] for r in rr.ROLES.values()} | {v for r in rr.OOP_BY_POSITION.values() for v in r.values()} | set(data.GK_FITS.values()),
            "signal": {logic.UP, logic.LEAN_UP, logic.FLAT, logic.LEAN_DOWN, logic.DOWN, logic.NO_PRICE, logic.OLD_PRICE, logic.LOW_SAMPLE, logic.GK_NONE}, "metric": {m[0] for m in rr.METRICS.values()},
            "defending": {plain(k) for r in rr.OOP_RECIPES.values() for k in r}, "injury": set(data.table("injuries")["injury_class"].unique()), "repeat": set(ev.SIGNALS.values()), "axis role": set(b["repeatability"]["roles"]),
            "segment": {r["segment"] for r in data.report("premiums")["rows"]}, "verdict": {data.report("fresh")["main_test"]["verdict"]}, "definition": {data.report("premiums")["definitions"]["healthy regular"]},
            "model is": set(misses["model_is"]), "cause": set(misses["main_cause"]), "blind spot": {ev.BLIND.get(k, k.capitalize()) for k in b["blind_spots"]}, "blind spot text": set(b["blind_spots"].values())}


def check_terms(g) -> None:
    need = data_terms()
    missing = [f"{group}: {x}" for group, values in need.items() for x in sorted(values - set(i18n.TERMS.get(group, {})))]
    g.add("every label of the data, reports and rules has a Turkish name", not missing, missing or f"{sum(map(len, need.values()))} labels in {len(need)} groups", "0 missing")
    twice = [f"{group}: {v}" for group, d in i18n.TERMS.items() for v, n in Counter(d.values()).items() if n > 1]
    g.add("Turkish names are unique inside a group, so chart rows and options never merge", not twice, twice or "0 repeated", "0")
    clash = sorted(k for k in {k for d in i18n.TERMS.values() for k in d} if len({d[k] for d in i18n.TERMS.values() if k in d}) > 1)
    g.add("one English label has one Turkish name", not clash, clash or "0 clashes", "0")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def scenarios() -> dict[str, dict]:
    d = logic.add_value_signal(data.season("out", NOW))
    r = d[d["min"].ge(REG) & d["ip_role"].notna()]
    first = lambda mask: r.loc[mask, "fbref_player_uid"].iloc[0]
    fresh = r[~r["stale"] & r["mv_entry_eur"].ge(5e6) & r["tm_player_id"].notna()]
    status = lambda s: next(x["fbref_player_uid"] for _, x in fresh.iterrows() if logic.playing_status(x, data.injuries(x["tm_player_id"]))[0] == s)
    who = lambda uid: {f"{p}_{k}": v for p in "td" for k, v in (("pool", "Outfield"), ("season", NOW), ("player", uid))}
    pools = lambda pool, season: {f"{p}_{k}": v for p in "std" for k, v in (("pool", pool), ("season", season))}
    return {"default page": {}, "goalkeepers 2024-25": pools("Goalkeepers", NOW) | {"e_pool": "Goalkeepers"}, "goalkeepers 2018-19": pools("Goalkeepers", 2018), "outfield 2017-18": pools("Outfield", 2017),
            "stale price": who(first(r["stale"])) | {"s_fresh": False}, "no price": who(first(r["mv_entry_eur"].isna())) | {"s_budget": 20.0, "t_budget": 20.0}, "no injury source": who(first(r["injury_data_missing"].eq(1) & r["mv_entry_eur"].notna())),
            "only current prices": {"e_fresh": True, "t_younger": True}, "fringe": who(status(logic.FRINGE)), "injured": who(status(logic.INJURED)), "several clubs": who(first(r["n_clubs"].gt(1))),
            "custom role": {"s_custom": True, "s_more_ball_playing_cb": ["-crosses"]}, "all weights zero": {"s_custom": True, **{f"s_w_ball_playing_cb_{m}": 0 for m in rr.ROLES["ball_playing_cb"]["weights"]}},
            "roles and cluster": {"s_ip_False_None": "fit_inside_forward", "s_oop_False_W": "fit_outlet_att", "s_min": 0}, "position and foot": {"s_group": "CF", "s_foot": ["left"], "s_cluster": ["Penalty-Box Striker"], "s_min": 0},
            "nobody left": {"s_budget": 0.1, "t_budget": 0.1}}


def numbers(x: str) -> Counter:
    x = re.sub(r"(?<=\d)[,\u202f](?=\d{3}(?!\d))", "", x.replace(" 3rd", ""))              # "att 3rd" is a zone, not a number
    return Counter(f"{float(v):g}" for v in re.findall(r"\d+(?:\.\d+)?", x))


def names() -> set[str]:
    """Proper names and source texts that stay as they are: players, clubs, leagues, injuries."""
    out = set(data.table("injuries")["reasons"].dropna())
    for f in data.TABLES.values():
        d = data.table(f)
        out |= {*d["player"], *d["primary_club"], *d["primary_league"].str.split("-", n=1).str[1], *(d["player"] + " · " + d["primary_club"]), *(d["player"] + " · " + d["primary_club"] + " · " + d["season_label"])}
        out |= {f"{p} ({a:.1f})" for p, a in zip(d["player"], d["age_june30"])}
    return out


def check_pages(g, pages: dict, plain: tuple) -> None:
    failed = [f"{n} {lang}: {e}" for (n, lang), (_, errors, _) in pages.items() for e in errors]
    runs = {n for n, _ in pages}
    g.add("both languages render every scenario without an exception", not failed, failed[:3] or f"{len(pages)} app runs, {len(runs)} scenarios", "0 exceptions")
    g.add("English is the default", plain[2] == pages["default page", "EN"][0] and not plain[3], f"{len(plain[2])} texts equal those of the EN page", "same page")
    known, shape, digits, left, total, tables = names() | SAME, [], [], [], 0, []
    for n in runs:
        (a, _, ta), (b, _, tb) = pages[n, "EN"], pages[n, "TR"]
        if [k for k, _ in a] != [k for k, _ in b]:
            shape.append(n)
            continue
        if ta != tb:
            tables.append(n)
        total += len(a)
        for (k, x), (_, y) in zip(a, b):
            if numbers(x) != numbers(y):
                digits.append((k, x[:90], y[:90]))
            if x == y and WORD.search(re.sub(r"<extra>.*?</extra>|%\{.*?\}|<.*?>", "", x)) and re.sub(r"^:\w+-badge\[(.*)\]$", r"\1", x) not in known:
                left.append((k, x[:90]))
    g.add("both pages have the same elements in the same order", not shape and total > 10_000, shape or f"{total:,} texts side by side", "same")
    g.add("tables keep their English column names and row counts in Turkish", not tables, tables or "same frames", "same")
    g.add("both languages show the same numbers", not digits, list(dict.fromkeys(digits))[:6] or f"{total:,} texts", "same")
    g.add("no English text is left in the Turkish page", not left, list(dict.fromkeys(left))[:12] or "only names, injuries of the source and shared terms", "none")


def choices(at) -> dict:
    """Choice widgets by key: their labels, and the labels the server tells the browser to select (None if it leaves the browser alone)."""
    raw = lambda p: [p.raw_value] if hasattr(p, "raw_value") else list(p.raw_values)
    label = lambda x: x if isinstance(x, str) else x.content
    return {w.key: ([label(x) for x in w.proto.options], raw(w.proto) if w.proto.set_value else None) for kind in ("selectbox", "multiselect", "button_group") for w in at.get(kind) if w.key}


def switch() -> dict:
    """A visitor sets filters, switches to Turkish and back, while a second visitor stays in English."""
    keep = {"s_league": ["ESP-La Liga", "ITA-Serie A"], "s_group": "CB", "s_cluster": ["Front-Foot Centre-Back", "Box-Defending Centre-Back"], "s_foot": ["left"], "s_budget": 40.0, "s_age": (20, 30), "s_min": 1200, "s_fresh": False, "s_ip_False_CB": "fit_ball_playing_cb", "s_ip_min": 40, "s_custom": True,
            "s_base_CB_ball_playing_cb": "stopper_cb", "s_more_stopper_cb": ["-crosses"], "t_younger": True, "t_n": 14, "t_budget": 60.0, "d_season": 2023, "e_pool": "Goalkeepers"}
    at, other = app(), app()
    at.run()
    at.session_state["tab"] = i18n.EN["tab.evidence"]                          # as if the visitor had opened the last tab
    for k, v in keep.items():
        w = next(x for kind in ("multiselect", "selectbox", "slider", "number_input", "toggle", "button_group") for x in at.get(kind) if x.key == k) if k != "s_ip_min" else at.slider(key=k)
        w.set_value(v)
        at.run()
    deal = next(x for x in at.selectbox if str(x.key).startswith("d_status_"))
    deal.set_value(logic.FRINGE)
    at.run()
    state = lambda: {k: at.session_state[k] for k in (*keep, "t_player", "d_player", deal.key)}
    tab = lambda: (at.session_state["tab"], next(b.proto.tab_container.default_tab_index for b in blocks(at._tree) if b.type == "tab_container"))
    opened = [tab()]
    first, was, rows = texts(at), state(), at.tabs[0].dataframe[0].value["Player"].tolist()
    old = choices(at)
    at.button_group(key="lang").set_value("TR")
    at.run()
    # A relabelled box that holds a choice must get its new label from the server: the browser still shows the old one and would send it with the next click.
    new = {k: v for k, v in choices(at).items() if k in old and v[0] != old[k][0] and at.session_state[k] != []}
    stuck = [k for k, (labels, sent) in new.items() if not sent or not set(sent) <= set(labels)]
    opened.append(tab())
    turkish = {"state": state() == was, "rows": at.tabs[0].dataframe[0].value["Player"].tolist() == rows, "title": at.title[0].value}
    second = other.run().title[0].value
    at.button_group(key="lang").set_value("EN")
    at.run()
    opened.append(tab())
    return {"opened": opened, "set": all(was[k] == v for k, v in (keep | {deal.key: logic.FRINGE}).items()), "n": len(rows), **turkish, "relabelled": len(new), "stuck": stuck, "other visitor": second, "back": texts(at) == first and state() == was, "errors": [e.message for e in [*at.exception, *other.exception]]}


def check_switch(g, x: dict) -> None:
    g.add("the switch keeps every filter, the chosen players and the ranking", x["set"] and x["state"] and x["rows"] and x["n"] > 3 and x["title"] == i18n.TR["app.title"] and not x["errors"], f"{x['n']} ranked players, {x['title']}", "nothing resets")
    want = [(x["tab.evidence"], 3) for x in (i18n.EN, i18n.TR, i18n.EN)]
    g.add("the open tab stays open in both directions", x["opened"] == want, x["opened"], "fourth tab, named in the new language")
    g.add("every relabelled choice is sent to the browser in the new language", not x["stuck"] and x["relabelled"] >= 10, x["stuck"] or f"{x['relabelled']} choices", "none keeps its old label")
    g.add("switching back gives the first page again", x["back"], x["back"], "same page")
    g.add("the language belongs to one visitor", x["other visitor"] == i18n.EN["app.title"], x["other visitor"], "second visitor stays in English")


def main() -> int:
    from src.check_i18n import render as job, switch as change                 # AppTest replaces __main__ by the app; worker processes need an importable name
    from src.check_roles import Gates, show
    g, t0 = Gates(), time.time()
    check_dictionaries(g)
    check_terms(g)
    if all(r["passed"] for r in g.rows):                                      # a page cannot be drawn with a missing text
        with ProcessPoolExecutor(4) as pool:
            changed, plain = pool.submit(change), pool.submit(job, "default page", None, {})
            jobs = [pool.submit(job, n, lang, state) for n, state in scenarios().items() for lang in i18n.LANGS]
            pages = {(n, lang): rest for n, lang, *rest in (j.result() for j in jobs)}
            check_pages(g, pages, plain.result())
            check_switch(g, changed.result())
    else:
        print("The pages were not rendered: fix the texts first.")
    res = pd.DataFrame(g.rows)
    show("LANGUAGE GATES", res.assign(passed=res["passed"].map({True: "PASS", False: "FAIL"})))
    ok = int(res["passed"].sum())
    print(f"\n{ok}/{len(res)} gates passed in {time.time() - t0:.0f} s")
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_colwidth", 1500, "display.max_columns", 40)
    sys.exit(main())
