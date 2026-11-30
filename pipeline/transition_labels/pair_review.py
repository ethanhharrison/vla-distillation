"""Prepare blinded visual review materials and a self-contained private HTML report."""

import argparse
import hashlib
import io
import json
import statistics
import zipfile
from html import escape as h
from pathlib import Path

from PIL import Image, ImageDraw

from .common import digest, save
from .data import SLOTS, SOURCES
from .request import FIELDS, image_bytes, validate

PROTOCOL = "paired-quality-visual-v1"
CRITERIA = (
    "Score scene and delta separately: 2 = materially correct; 1 = useful but with "
    "a material error or omission; 0 = misleading. Flag demonstrable borrowed "
    "details or swapped scenes separately. Do not penalize honest uncertainty. "
    "Before considering broader use: no clear cross-scene errors, mean quality "
    "drop no greater than 0.25 on either scale, and at least 1.3 times as many "
    "valid labels per attempted request. A small pilot can justify a larger test, "
    "not certify equivalence."
)


def read(path):
    return json.loads(path.read_text())


def casebook(pairs):
    cases = []
    for i, pair in enumerate(pairs):
        for j, m in enumerate(pair):
            prov = m["provenance"]
            cases.append(
                dict(
                    code=f"{i + 1:02d}{'AB'[j]}",
                    member=m,
                    position=j,
                    quartile=min(3, 4 * prov["retained_start"] // prov["eligible"]),
                    xy=("single", "pair")
                    if digest([PROTOCOL, "mask", m["id"]])[-1] in "01234567"
                    else ("pair", "single"),
                )
            )
    if len(cases) != 48 or len({c["member"]["identity"] for c in cases}) != 48:
        raise ValueError("Invalid study population")
    # Fixed before responses arrive. Within each of 12 strata try for both
    # in-request positions; two distinct trajectories, even when one position is absent.
    panel = []
    for s in SOURCES:
        for q in range(4):
            pool = sorted(
                (c for c in cases if c["member"]["source"] == s and c["quartile"] == q),
                key=lambda c: digest([PROTOCOL, "panel", c["member"]["id"]]),
            )
            p0 = pool[0]
            p1 = next((c for c in pool if c["position"] != p0["position"]), pool[1])
            panel.extend([p0, p1])
    selected = {c["code"] for c in panel}
    return panel + [c for c in cases if c["code"] not in selected]


def slate(root):
    book = casebook(read(root / "cases.json"))
    folder = root / "review"
    folder.mkdir(exist_ok=True)
    for i in range(0, len(book), 4):
        sheet = Image.new("RGB", (4 * 368, 4 * 236), "#101b22")
        draw = ImageDraw.Draw(sheet)
        for j, c in enumerate(book[i : i + 4]):
            m = c["member"]
            for k, slot in enumerate(SLOTS):
                x, y = 368 * k, 236 * j
                img = Image.open(
                    io.BytesIO(image_bytes(root, m["images"][slot]))
                ).convert("RGB")
                img.thumbnail((364, 210))
                sheet.paste(img, (x, y + 22))
                draw.text(
                    (x + 3, y + 5),
                    f"{c['code']}   {slot.replace('_', ' ').upper()}",
                    fill="white",
                )
        sheet.save(folder / f"sheet-{i // 4 + 1:02d}.jpg", quality=95)
    save(
        folder / "protocol.json",
        dict(
            protocol=PROTOCOL,
            criteria=CRITERIA,
            panel=[c["code"] for c in book[:24]],
            case_sha=digest(read(root / "cases.json")),
        ),
    )


def blind(root, result):
    book = casebook(read(root / "cases.json"))
    labels = read(result)["labels"]
    rows = []
    for c in book:
        sid = c["member"]["id"]
        rows.append(
            dict(
                code=c["code"],
                source=c["member"]["source"],
                quartile=1 + c["quartile"],
                **{
                    key: labels[arm].get(sid)
                    for key, arm in zip(("X", "Y"), c["xy"], strict=True)
                },
            )
        )
    save(root / "review/blind.json", rows)


def judgments(root, book, labels):
    rows = read(root / "review/judgments.json")
    index = {c["code"]: c for c in book[:24]}
    protocol = read(root / "review/protocol.json")
    if (
        protocol["case_sha"] != digest(read(root / "cases.json"))
        or protocol["panel"] != list(index)
        or protocol["protocol"] != PROTOCOL
        or protocol["criteria"] != CRITERIA
    ):
        raise ValueError("Blinded panel no longer matches the frozen study")
    mapped = {}
    for r in rows:
        k = r["code"]
        c = index[k]
        if k in mapped:
            raise ValueError("Repeat judgment")
        sid = c["member"]["id"]
        if not all(sid in labels[arm] for arm in c["xy"]):
            raise ValueError("Paired judgment without both fresh annotations")
        out = {}
        for key, arm in zip(("X", "Y"), c["xy"], strict=True):
            scores = r[key]
            if (
                len(scores) != 3
                or not all(type(v) is int and 0 <= v <= 2 for v in scores[:2])
                or type(scores[2]) is not bool
            ):
                raise ValueError("Invalid visual scores")
            out[arm] = scores
        mapped[k] = {**out, "note": r["note"]}
    return mapped


def label_html(label):
    if label is None:
        return '<p class="muted">No valid response.</p>'
    validate(label)
    return "".join(
        f"<h4>{h(sec.replace('_', ' ').title())}</h4><dl>"
        + "".join(
            f"<dt>{h(k.replace('_', ' '))}</dt><dd>{h(label[sec][k])}</dd>"
            for k in keys
        )
        + "</dl>"
        for sec, keys in FIELDS.items()
    )


def report(root, result, dest):
    d = read(result)
    cases = read(root / "cases.json")
    book = casebook(cases)
    plan = read(root / "plan.json")
    if (
        d.get("training") is not False
        or digest(plan) != d["plan_sha"]
        or digest(cases) != plan["case_sha"]
        or not d.get("completed_at")
    ):
        raise ValueError("Not the frozen pilot")
    labels = d["labels"]
    ratings = judgments(root, book, labels)
    audit = read(root / "verified.json")
    if audit["plan_sha"] != d["plan_sha"] or audit["nano"] != d["nano"]:
        raise ValueError("Missing independent receipt reconciliation")
    arms = ("single", "pair")
    stats = d["stats"]
    receipt = audit["receipt_arms"]
    speed = stats["pair"]["labels_per_attempt"] / stats["single"]["labels_per_attempt"]
    if ratings:
        diff = [
            statistics.mean(v["pair"][j] - v["single"][j] for v in ratings.values())
            for j in (0, 1)
        ]
        passed = (
            speed >= 1.3
            and min(diff) >= -0.25
            and not any(v["pair"][2] for v in ratings.values())
        )
        conclusion = (
            "The observed panel passed the criteria for a larger trial; it does not prove equivalence."
            if passed
            else "The observed panel did not meet the criteria for a larger trial."
        )
    else:
        conclusion = "No complete matched visual assessment."
    result_rows = []
    for arm in arms:
        s = d["stats"][arm]
        n = s["valid"]
        means = [
            statistics.mean(v[arm][j] for v in ratings.values())
            if ratings
            else float("nan")
            for j in (0, 1)
        ]
        bleed = sum(v[arm][2] for v in ratings.values())
        result_rows.append(
            f"<tr><th>{'One transition' if arm == 'single' else 'Two transitions'}</th><td>{n}/48</td>"
            f"<td>{s['attempts']}</td><td>{s['labels_per_attempt']:.2f}</td><td>{s['labels_per_worker_second'] * 60:.2f}</td>"
            f"<td>{('$%.2f' % s['usd_per_1000_valid']) if n else 'n/a'}</td><td>{means[0]:.2f} / {means[1]:.2f}</td><td>{bleed}</td></tr>"
        )
    toc = []
    articles = []
    media = {}
    for c in sorted(book, key=lambda c: c["code"]):
        m = c["member"]
        sid = m["id"]
        p = m["provenance"]
        k = c["code"]
        toc.append(f'<a href="#c{k}">{k}</a>')
        figs = []
        for slot in SLOTS:
            im = m["images"][slot]
            raw = image_bytes(root, im)
            file = "media/" + hashlib.sha256(raw).hexdigest() + ".jpg"
            media[file] = raw
            figs.append(
                f'<figure><a href="{file}"><img loading="lazy" src="{file}" alt="{slot}"></a><figcaption>{slot.replace("_", " ")}</figcaption></figure>'
            )
        v = ratings.get(k)
        notes = (
            f'<p class="note"><b>Visual review</b> &nbsp;{h(v["note"])}</p>'
            if v
            else ""
        )
        annotations = "".join(
            f"<div><h3>{'Single control' if arm == 'single' else 'Paired request'}</h3>{label_html(labels[arm].get(sid))}</div>"
            for arm in arms
        )
        articles.append(
            f'<section id="c{k}"><h2>{k} <small>{h(m["source"])} · trajectory quartile {1 + c["quartile"]} · frames {p["native_start"]} to {p["native_end"]}</small></h2>'
            f'<div class="frames">{"".join(figs)}</div>{notes}<details><summary>Read both annotations</summary><div class="columns">{annotations}</div></details></section>'
        )
    css = """*{box-sizing:border-box}body{margin:0;background:#fcfdfd;color:#17262c;font:16px/1.55 system-ui,sans-serif}
main{max-width:1320px;margin:auto;padding:24px}header,section{border-bottom:1px solid #c3d0d2;padding:18px 0}h1{font-size:2rem;line-height:1.2}small,figcaption,.muted{color:#4d636d}
small{font-weight:400;font-size:.95rem}a{color:#046b71}nav{display:flex;gap:6px 12px;flex-wrap:wrap}figure{margin:0}img{display:block;width:100%;height:auto}
.frames,.columns{display:grid;gap:8px;grid-template-columns:repeat(4,minmax(0,1fr))}.columns{grid-template-columns:1fr 1fr;gap:24px}h4,h3{margin:12px 0 4px}
dt{font-weight:600}dd{margin:0 0 5px}table{border-collapse:collapse;white-space:nowrap}td,th{text-align:left;padding:6px 12px;border-bottom:1px solid #c3d0d2}
.table{overflow:auto}.note{border-left:3px solid #26917c;padding-left:12px}summary{cursor:pointer;color:#076269;font-weight:600}
@media(max-width:750px){main{padding:12px}.frames{grid-template-columns:repeat(2,minmax(0,1fr))}.columns{grid-template-columns:1fr}}"""
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DROID paired teacher study</title><style>{css}</style><main><header>
<h1>Does pairing two transitions change the annotation?</h1><p><b>{speed:.2f}× as many valid labels per attempted request.</b> {h(conclusion)}</p>
<p>48 distinct, previously archived validation trajectories, 16 per source and four per trajectory-time quartile within each source. Every comparison uses fresh Terra annotations of the identical four images, not the archived label as ground truth. Rows with the same number shared one paired request but came from different organizations and trajectories. No pilot labels enter training.</p>
<div class="table"><table><thead><tr><th>Format</th><th>Valid labels</th><th>Wire attempts</th><th>Labels/attempt</th><th>Labels/worker-min</th><th>USD/1k valid</th><th>Scene / delta (0–2)</th><th>Borrowed / swapped</th></tr></thead><tbody>{"".join(result_rows)}</tbody></table></div>
<p>First-attempt success (requests): {receipt["single"]["first_valid_requests"]}/{receipt["single"]["first_requests"]} single, {receipt["pair"]["first_valid_requests"]}/{receipt["pair"]["first_requests"]} paired. Total pilot cost: ${d["nano"] / 1e9:.4f}, inside the campaign's $1,500 cap. Worker time includes the service time of rejected calls; it excludes queueing and retry waits. Unit costs and throughput are pilot measurements, not production guarantees.</p>
<p>The blinded visual scores cover {len(ratings)} matched windows from a preselected panel of 24. A rare cross-scene error could still go undetected. {h(CRITERIA)}</p></header>
<nav>{"".join(toc)}</nav>{"".join(articles)}</main></html>"""
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("index.html", html)
        z.writestr(
            "summary.json",
            json.dumps(
                {
                    "stats": d["stats"],
                    "first_attempt_and_billing_audit": receipt,
                    "labels_per_attempt_ratio": speed,
                    "blind_ratings_revealed": ratings,
                    "pilot_only": True,
                },
                indent=2,
            ),
        )
        for name, raw in media.items():
            z.writestr(name, raw, compress_type=zipfile.ZIP_STORED)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["slate", "blind", "report"])
    p.add_argument("root", type=Path)
    p.add_argument("--result", type=Path)
    p.add_argument("--zip", type=Path)
    a = p.parse_args()
    if a.mode == "slate":
        slate(a.root)
    elif a.mode == "blind":
        blind(a.root, a.result or a.root / "settled.json")
    else:
        report(a.root, a.result or a.root / "settled.json", a.zip)
