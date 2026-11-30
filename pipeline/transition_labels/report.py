"""Create a private, offline HTML comparison; no model calls and no remote assets."""

import argparse
import html
import json
import shutil
import statistics
import zipfile
from pathlib import Path

from .assessment import CRITERIA, cases, reveal
from .common import lines, save
from .data import SLOTS
from .request import ANSWERS, MODELS, PROMPT, Prompt, image_bytes, request_id

NAMES = dict(zip(MODELS, ["Astra 6.2", "Sol 6.2", "Terra 6.1"], strict=True))
esc = html.escape


def frame_grid(row, prefix):
    figures = []
    for slot in SLOTS:
        rel = str(Path(prefix) / row["images"][slot]["path"])
        moment, view = slot.split("_")
        title = moment.title() + " " + view
        figures.append(
            f'<figure><figcaption><b class="{moment}">{moment.title()}</b> {view}</figcaption>'
            f'<button class="photo" aria-label="Enlarge {title}" data-zoom><img src="{esc(rel)}" alt="{title}"></button></figure>'
        )
    return '<div class="frames">' + "".join(figures) + "</div>"


def annotation(label):
    sections = []
    for name, title in [("current_scene", "Current scene"), ("delta", "What changed")]:
        blocks = "".join(
            f"<dt>{esc(k.replace('_', ' ').capitalize())}</dt><dd>{esc(v)}</dd>"
            for k, v in label[name].items()
        )
        sections.append(
            f'<section data-kind="{name}"><h4>{title}</h4><dl>{blocks}</dl></section>'
        )
    return "".join(sections)


def build(query, support, results, scores, root):
    if root.exists():
        raise FileExistsError("Report output already exists")
    root.mkdir(parents=True)
    ds = root / "data"
    ds.mkdir()
    by = cases(results)
    review = reveal(results, scores)
    rows = list(lines(query / "samples.jsonl"))
    if {r["id"] for r in rows} != set(by):
        raise ValueError("Query/result mismatch")
    prompt = Prompt(support)
    for r in rows:
        for model in MODELS:
            if (
                request_id(prompt.body(query, r, model))
                != by[r["id"]][model]["request_id"]
            ):
                raise ValueError("Report inputs do not match the recorded API request")
    support_rows = list(lines(support / "samples.jsonl"))
    demos = json.loads(ANSWERS.read_text())
    for group, folder, items in [
        ("query", query, rows),
        ("support", support, support_rows),
    ]:
        for r in items:
            for im in r["images"].values():
                path = Path(im["path"])
                dest = root / group / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(image_bytes(folder, im))
    save(ds / "annotations.json", by)
    save(ds / "assessment.json", review)
    save(ds / "samples.json", rows)
    save(ds / "support.json", {"examples": support_rows, "answers": demos})
    save(ds / "blinded_scores.json", json.loads(scores.read_text()))
    (ds / "prompt.txt").write_text(PROMPT)
    header = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="dark"><title>DROID · annotation pilot</title><link rel="stylesheet" href="report.css"></head><body><main>
    <header><div><span class="eyebrow">DROID / LABELING PILOT</span><h1>Scene and change</h1></div><span class="stamp">4 trajectories<br>12 annotations</span></header>
    <nav><button data-tab="episodes" aria-pressed="true">Episodes</button><button data-tab="results" aria-pressed="false">Results</button><button data-tab="protocol" aria-pressed="false">Prompt &amp; protocol</button></nav>
    <section id="episodes"><div class="controls"><label>Trajectory<select id="case">"""
    parts = [header]
    for i, r in enumerate(rows):
        parts.append(
            f'<option value="{i}">{i + 1:02d} · {esc(review[r["id"]]["title"])}</option>'
        )
    parts.append(
        """</select></label><div class="arrows"><button id="prev" title="Previous trajectory" aria-label="Previous trajectory">&#8592;</button><button id="next" title="Next trajectory" aria-label="Next trajectory">&#8594;</button></div><label class="mode">Annotation<select id="fields"><option value="all">Full annotation</option><option value="current_scene">Current scene</option><option value="delta">What changed</option></select></label></div>"""
    )
    for i, r in enumerate(rows):
        sid = r["id"]
        notes = review[sid]
        meta = f"{r['source']} · {r['org']} · shoulder {r['shoulder'][-1]} & wrist"
        timing = f"Raw frames {r['start_native']} → {r['end_native']} · {r['stopped_between']} stopped rows removed · {(r['end_native'] - r['start_native']) / 15:.2f} s on the source clock at nominal 15 Hz."
        parts.append(
            f'<article class="case" id="case-{i}" {"hidden" if i else ""}><p class="meta">{esc(meta)}</p><h2>{esc(notes["title"])}</h2>'
        )
        parts.append(frame_grid(r, "query"))
        parts.append(
            f'<p class="timing">{esc(timing)}</p><p class="read"><b>Image check</b> {esc(notes["image_check"])}</p><div class="columns">'
        )
        for j, m in enumerate(MODELS):
            label = by[sid][m]["label"]
            rnotes = notes["assessments"].get(m)
            badge = "Reference" if not rnotes else f"{sum(rnotes['scores'])}/10"
            parts.append(
                f'<div class="model m{j}"><h3>{NAMES[m]} <span>{badge}</span></h3>{annotation(label)}'
            )
            if rnotes:
                parts.append(f"<aside><b>Review</b> {esc(rnotes['note'])}</aside>")
            parts.append("</div>")
        parts.append("</div></article>")
    parts.append('</section><section id="results" hidden><h2>Pilot comparison</h2>')
    parts.append(
        "<p>Using Astra as the reference, both challengers identify the central event on all four examples. Treat these as four paired observations, not evidence of statistical equivalence.</p>"
    )
    parts.append(
        '<div class="table"><table><thead><tr><th>Trajectory</th><th>Sol / 10</th><th>Terra / 10</th></tr></thead><tbody>'
    )
    for r in rows:
        n = review[r["id"]]
        parts.append(
            "<tr><td>"
            + esc(n["title"])
            + "</td>"
            + "".join(
                f"<td>{sum(n['assessments'][m]['scores'])}</td>" for m in MODELS[1:]
            )
            + "</tr>"
        )
    totals = {
        m: sum(sum(n["assessments"][m]["scores"]) for n in review.values())
        for m in MODELS[1:]
    }
    parts.append(
        f"</tbody><tfoot><tr><th>Total / 40</th><td>{totals[MODELS[1]]}</td><td>{totals[MODELS[2]]}</td></tr></tfoot></table></div>"
    )
    parts.append(
        "<h3>What the scores mean</h3><p>Five checks, each scored 0 (contradiction or absent), 1 (partly grounded, imprecise or missing an important detail), or 2 (materially consistent): "
        + esc(", ".join(CRITERIA))
        + ". One assistant reviewed the images, then saw Astra as the named reference and the two challengers as anonymous A/B answers. Model names were revealed after scoring. Astra is a reference, not verified human ground truth. This is not an independent human rating.</p>"
    )
    parts.append(
        '<details><summary>Scores for each check</summary><div class="table"><table><thead><tr><th>Trajectory / model</th>'
        + "".join("<th>" + esc(k) + "</th>" for k in CRITERIA)
        + "</tr></thead><tbody>"
    )
    for r in rows:
        n = review[r["id"]]
        for m in MODELS[1:]:
            parts.append(
                "<tr><td>"
                + esc(n["title"])
                + " / "
                + NAMES[m]
                + "</td>"
                + "".join(f"<td>{s}</td>" for s in n["assessments"][m]["scores"])
                + "</tr>"
            )
    parts.append(
        '</tbody></table></div></details><h3>API usage across four calls per model</h3><div class="table"><table><thead><tr><th>Model</th><th>Input tokens</th><th>Output tokens</th><th>Mean label length (words)</th></tr></thead><tbody>'
    )
    for m in MODELS:
        vals = [d[m] for d in by.values()]
        words = statistics.mean(
            sum(
                len(v.split())
                for section in d["label"].values()
                for v in section.values()
            )
            for d in vals
        )
        parts.append(
            f"<tr><td>{NAMES[m]}</td><td>{sum(d['usage']['input_tokens'] for d in vals):,}</td><td>{sum(d['usage']['output_tokens'] for d in vals):,}</td><td>{words:.0f}</td></tr>"
        )
    parts.append(
        '</tbody></table></div></section><section id="protocol" hidden><h2>Prompt and protocol</h2><p>One uniformly sampled window per selected episode, balanced across sources to within one example. The cohort was fixed before model calls. The pilot used locally cached partner-format DROID records. All four query trajectories are disjoint from the two worked examples.</p><p>For success/failure, discard rows whose squared norm of commanded Cartesian translation velocity is ≤ 0.001, then select retained frames t and t+30. RoboArena keeps every row. For each example, one available shoulder is chosen randomly and held fixed, plus the wrist. Wrist images are rotated 180° and all four images receive 1.5× contrast. These are the exact JPEGs sent, at native resolution.</p><p>Each model received the same eight worked-example images plus four query images and the same structured output fields. Reasoning was low, image detail high, and no task instruction, action, proprioception, split, path, or intervening frames were supplied. Current-scene text is requested first and should use only current images; both endpoints are visible to the model in a single call. No automated judge or subsequent regeneration was used.</p><h3>Shared instruction</h3><pre>'
        + esc(PROMPT)
        + "</pre><h3>Worked examples</h3>"
    )
    for i, r in enumerate(support_rows):
        parts.append(
            f"<details><summary>Example {i + 1} · {esc(r['source'])}</summary>"
            + frame_grid(r, "support")
            + annotation(demos[r["id"]])
            + "</details>"
        )
    parts.append(
        '<div class="links"><a href="data/annotations.json">Raw annotation text and API usage</a><a href="data/assessment.json">Review</a><a href="data/samples.json">Frame provenance</a><a href="data/prompt.txt">Prompt</a></div></section></main><dialog id="lightbox"><button id="close" aria-label="Close image">×</button><img id="enlarged" alt=""></dialog><script src="report.js"></script></body></html>'
    )
    (root / "index.html").write_text("\n".join(parts))
    for name in ("report.css", "report.js"):
        shutil.copyfile(Path(__file__).with_name("viewer") / name, root / name)
    with zipfile.ZipFile(root.with_suffix(".zip"), "w") as zipf:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                zipf.write(
                    path,
                    path.relative_to(root),
                    compress_type=zipfile.ZIP_STORED
                    if path.suffix == ".jpg"
                    else zipfile.ZIP_DEFLATED,
                )
    with zipfile.ZipFile(root.with_suffix(".zip")) as zipf:
        assert zipf.testzip() is None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("query", "support", "results", "scores", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    build(a.query, a.support, a.results, a.scores, a.out)
