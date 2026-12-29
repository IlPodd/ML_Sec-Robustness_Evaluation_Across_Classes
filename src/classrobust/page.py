"""The HTML report of ``classrobust check``: one file, no external resources."""

from __future__ import annotations

import base64
import io
import math
from html import escape
from math import comb

import pandas as pd
from torchvision.transforms.functional import to_pil_image

from .check import CORRUPTIONS, Result
from .metrics import robust_at, wilson

ALPHA = 0.05


# --- What the numbers say ---------------------------------------------------------------

def p_weaker(k: int, n: int, rest_k: int, rest_n: int) -> float:
    """One-sided Fisher exact test: chance of k or fewer successes if the class were like the rest."""
    total, good = n + rest_n, k + rest_k
    ways = sum(comb(n, i) * comb(rest_n, good - i) for i in range(max(0, good - rest_n), k + 1))
    return ways / comb(total, good)


def weaker_classes(ok: pd.Series, label: pd.Series, tests: int) -> list[tuple[int, int, int, float]]:
    """Classes clearly below the others: (label, correct, images, accuracy of the others)."""
    out = []
    for c in sorted(label.unique()):
        mine = label == c
        k, n = int(ok[mine].sum()), int(mine.sum())
        rest_k, rest_n = int(ok[~mine].sum()), int((~mine).sum())
        if rest_n and p_weaker(k, n, rest_k, rest_n) * tests < ALPHA:
            out.append((c, k, n, rest_k / rest_n))
    return sorted(out, key=lambda t: t[1] / t[2])


def reference_eps(result: Result, correct: pd.DataFrame) -> float:
    """The epsilon that leaves closest to half of the correct images, where classes differ most.

    It depends on overall accuracy only, so it does not favour any class.
    """
    if result.attacks == ("fmn",):  # every epsilon is available, not only the ones in the table
        return median_eps(result.images)
    half = correct["unchanged"].mean() / 2
    return min(result.eps, key=lambda e: abs(correct[e].mean() - half))


def median_eps(images: pd.DataFrame) -> float:
    """The attack size that breaks half of the images that were correct before."""
    return float(images["broken_at"][images["broken_at"] != 0].fillna(math.inf).median())


def findings(result: Result) -> list[tuple[str, str]]:
    """The main conclusions as (heading, text), in plain words."""
    images, correct, names = result.images, result.correct(), _short(result.names)
    label, clean = images["label"], correct["unchanged"]
    n_classes = label.nunique()
    out = []
    if not clean.any():
        return [("No image was classified correctly", "The folders probably do not match the model's "
                 "classes. Check the predictions in images.csv before reading anything else.")]

    tests = n_classes * (1 + len(CORRUPTIONS) + bool(result.eps))

    weak = weaker_classes(clean, label, tests)
    if weak:
        out.append((f"Weak even without changes: {_list([names[c] for c, *_ in weak[:3]])}",
                    _counts(weak, names, "correct") + "."))

    # From here on, only images that were correct to begin with: this isolates the effect.
    kept, kept_label = correct[clean], label[clean]
    drops = {c: 1 - kept[c].mean() for c in CORRUPTIONS}
    worst = max(drops, key=drops.get)
    if drops[worst] >= 0.05:
        out.append((f"Most harmful everyday change: {worst}",
                    f"It breaks {drops[worst]:.0%} of the images that were correct before."))
        hits = {c: weaker_classes(kept[c], kept_label, tests) for c in CORRUPTIONS}
        text = ". ".join(f"{c[0].upper() + c[1:]}: {_list([f'{names[i]} ({k} of {n} survive)' for i, k, n, _ in hit[:3]])}"
                         for c, hit in hits.items() if hit)
        if text:
            out.append(("Classes hit clearly harder than the others", text + "."))
    else:
        out.append(("Everyday changes do little harm", "Noise, blur, low contrast and JPEG compression each "
                    f"break at most {drops[worst]:.0%} of the images that were correct before."))

    if result.eps:
        out += _attack_findings(result, correct, tests, names)

    wrong = images[(images["clean_pred"] != label)]
    pairs = wrong.groupby(["label", "clean_pred"]).size().sort_values(ascending=False, kind="stable")
    if len(pairs) and pairs.iloc[0] >= 3:
        (a, b), n = pairs.index[0], pairs.iloc[0]
        out.append((f"Most common mistake: {names[a]} taken for {names[b]}",
                    f"{n} of {(label == a).sum()} images, without any change."))
    return out


def _attack_findings(result, correct, tests, names):
    clean, ref = correct["unchanged"], reference_eps(result, correct)
    kept, kept_label = correct[clean], result.images["label"][clean]
    broken = next((e for e in result.eps if kept[e].mean() < 0.5), None)
    top = result.eps[-1]
    if result.attacks == ("fmn",) and ref <= top:
        yield (f"Half of the images fall to an attack of ε = {ref:.2g}/255",
               f"Changing each pixel by at most {ref / 255:.2%} of its range is enough to fool the model on half "
               "of the images that were correct before."
               + (" This is normal for a model that was not trained against attacks." if ref <= 1 else ""))
    elif broken is not None:
        yield (f"Attacks break most images at ε = {broken:g}/255",
               f"Changing each pixel by at most {broken / 255:.1%} of its range is enough to fool the model on "
               f"{1 - kept[broken].mean():.0%} of the images that were correct before."
               + (" This is normal for a model that was not trained against attacks." if broken <= 1 else ""))
    else:
        text = f"{kept[top].mean():.0%} of the correct images survive the largest attack, ε = {top:g}/255."
        if "square" not in result.attacks:
            text += (" Before trusting this, repeat with --attacks standard: it adds an attack that does not "
                     "use gradients, which some models hide without being robust.")
        yield "The model resists attacks", text
    if math.isinf(ref):
        return
    hit = weaker_classes(robust_at(result.images[clean], ref), kept_label, tests)
    if hit:
        yield (f"Easiest to attack: {_list([names[c] for c, *_ in hit[:3]])}",
               f"At ε = {ref:.2g}/255, among images that were correct before, "
               f"{_counts(hit, names, 'survive')}.")
    else:
        yield ("No class is clearly easier to attack than the others",
               f"The differences at ε = {ref:.2g}/255 could be chance with this many images. "
               "A larger --per-class would tell.")


def _short(names: list[str]) -> list[str]:
    """First synonym only, as in "tench, Tinca tinca", unless that makes two classes look alike."""
    first = [n.split(",")[0].strip() for n in names]
    return [f if first.count(f) == 1 else n for f, n in zip(first, names)] if len(names) <= 2000 else names


def _list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _counts(weak, names, verb: str) -> str:
    if len(weak) == 1:
        (_, k, n, rest), = weak
        return f"{k} of {n} {verb}, against {rest:.0%} for the other classes"
    return "; ".join(f"{names[c]}: {k} of {n} {verb}, against {rest:.0%} for the other classes"
                     for c, k, n, rest in weak[:3])


# --- The page ---------------------------------------------------------------------------

STYLE = """
:root{--bg:#fff;--ink:#191919;--muted:#666;--line:#e3e3e3;--panel:#f6f6f6;--fill:#257de0}
@media(prefers-color-scheme:dark){:root{--bg:#161616;--ink:#ededed;--muted:#a3a3a3;--line:#333;
--panel:#202020;--fill:#3d8fee}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:40px 20px 64px}
h1{font-size:28px;line-height:1.25;margin:0 0 4px;overflow-wrap:anywhere}
h2{font-size:20px;margin:44px 0 6px}
p{margin:0 0 12px;max-width:70ch}.muted{color:var(--muted)}
ul.findings{list-style:none;padding:0;margin:28px 0 0;border-top:1px solid var(--line)}
.findings li{padding:14px 0;border-bottom:1px solid var(--line)}
.findings strong{display:block}
.scroll{overflow-x:auto}
table{border-collapse:separate;border-spacing:2px;font-size:14px;font-variant-numeric:tabular-nums}
th{font-weight:600;text-align:right;padding:4px 8px;white-space:nowrap;vertical-align:bottom}
th:first-child,td.name{text-align:left}
th:first-child{position:sticky;left:0;background:var(--bg)}
thead tr:first-child th{color:var(--muted);font-weight:400;text-align:left}
tbody th{font-weight:400;vertical-align:middle;max-width:260px;overflow:hidden;text-overflow:ellipsis}
@media(max-width:600px){tbody th{max-width:130px}}
tr.all th,tr.all td{font-weight:600}
td{padding:6px 8px;text-align:right;border-radius:3px;min-width:56px}
td.cell{background:color-mix(in srgb,var(--fill) calc(var(--v)*.6%),var(--panel))}
td.cell:hover,td.cell:focus{outline:2px solid var(--ink);outline-offset:-1px}
.pairs td{background:none;border-bottom:1px solid var(--line);border-radius:0}
.example{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}
.example figure{margin:0;width:min(224px,100%)}
.example img{width:100%;display:block;border-radius:4px;image-rendering:auto}
figcaption{font-size:14px;margin-top:6px}
code{font-size:.92em}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;
line-height:1.4;padding:6px 9px;border-radius:4px;white-space:pre-line;max-width:260px;display:none;z-index:9}
"""

SCRIPT = """
const tip=document.getElementById('tip');
function show(e){const c=e.target.closest('[data-tip]');if(!c){tip.style.display='none';return}
tip.textContent=c.dataset.tip;tip.style.display='block';
const r=c.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight;
tip.style.left=Math.max(4,Math.min(r.left+r.width/2-w/2,innerWidth-w-4))+'px';
tip.style.top=(r.top-h-6<0?r.bottom+6:r.top-h-6)+'px'}
document.addEventListener('mouseover',show);document.addEventListener('focusin',show);
document.addEventListener('scroll',()=>tip.style.display='none',true);
"""


def _heatmap(result: Result, names: list[str]) -> str:
    correct, label = result.correct(), result.images["label"]
    # Once no image survives, larger attacks can only repeat the same zeros.
    hopeless = [e for e in result.eps if not correct[e].any()][1:]
    correct = correct.drop(columns=hopeless)
    order = correct.groupby(label).mean().mean(axis=1).sort_values(kind="stable").index

    def row(name, ok, css=""):
        cells = []
        for c in correct.columns:
            k, n = int(ok[c].sum()), len(ok)
            low, high = wilson(k, n)
            where = f"attack, ε = {c:g}/255" if isinstance(c, float) else c
            hint = f"{name}\n{where}\n{k} of {n} correct\n95% interval: {low:.0%} to {high:.0%}"
            cells.append(f'<td class="cell" tabindex="0" style="--v:{100 * k / n:.0f}" '
                         f'data-tip="{escape(hint)}">{100 * k / n:.0f}%</td>')
        return (f'<tr class="{css}"><th scope="row" title="{escape(name)}">{escape(name)}</th>'
                f'<td>{len(ok)}</td>{"".join(cells)}</tr>')

    attacked = (f'<th colspan="{len(result.eps) - len(hopeless)}">Under attack, by ε (×1/255)</th>' if result.eps else "")
    heads = "".join(f'<th scope="col">{f"{c:g}" if isinstance(c, float) else escape(c)}</th>'
                    for c in correct.columns)
    rows = [row("All images", correct, "all")] + [row(names[c], correct[label == c]) for c in order]
    return (f'<div class="scroll"><table><thead><tr><th></th><th></th><th></th>'
            f'<th colspan="{len(CORRUPTIONS)}">After an everyday change</th>{attacked}</tr>'
            f'<tr><th scope="col">Class</th><th scope="col">Images</th>{heads}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            + ('<p class="muted">No image survives the last attack in the table, so larger attacks are left '
               "out.</p>" if hopeless else ""))


def _confusions(result: Result, names: list[str]) -> str:
    images, parts = result.images, []
    groups = [("Without changes", images[images["clean_pred"] != images["label"]], "clean_pred")]
    if result.eps:
        broken = images[images["broken_at"] > 0]
        groups.append(("Under the smallest attack that works", broken, "adv_pred"))
    for title, wrong, column in groups:
        pairs = wrong.groupby(["label", column]).size().sort_values(ascending=False, kind="stable")
        pairs = pairs[pairs > 1]  # single mistakes are mostly chance
        rows = "".join(f'<tr><td class="name">{escape(names[a])}</td><td class="name">{escape(names[int(b)])}'
                       f'</td><td>{n}</td></tr>' for (a, b), n in pairs.head(8).items())
        parts.append(f"<h3>{title}</h3>" + (
            f'<div class="scroll"><table class="pairs"><thead><tr><th>Class</th><th style="text-align:left">'
            f'Taken for</th><th>Images</th></tr></thead><tbody>{rows}</tbody></table></div>'
            if rows else "<p>No mistake happened more than once.</p>"))
    return "".join(parts)


def _picture(x) -> str:
    buffer = io.BytesIO()
    to_pil_image(x).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _examples(result: Result, names: list[str]) -> str:
    # The classes whose first image fell at the smallest epsilon.
    chosen = sorted(result.examples.values(), key=lambda e: (e.eps, e.position))[:3]
    parts = []
    for e in chosen:
        row = result.images.iloc[e.position]
        noise = (0.5 + (e.after - e.before) * 255 / (2 * e.eps)).clamp(0, 1)
        panels = [(e.before, f"Original: <strong>{escape(names[row['label']])}</strong>"),
                  (e.after, f"Attacked, ε = {e.eps:.2g}/255: <strong>{escape(names[int(row['adv_pred'])])}</strong>"),
                  (noise, "The difference, amplified")]
        parts.append('<div class="example">' + "".join(
            f'<figure><img alt="" src="{_picture(x)}"><figcaption>{text}</figcaption></figure>'
            for x, text in panels) + "</div>")
    return "".join(parts)


def summary(result: Result, model: str, failures: list[str]) -> str:
    """The findings in Markdown, for a terminal or a GitHub Actions summary."""
    def plain(text):  # names come from the model and the folders
        return escape(text).translate({ord(c): "\\" + c for c in "\\`*_[]|#"})

    accuracy = result.correct()["unchanged"].mean()
    lines = [f"## Robustness of {plain(model)}", "",
             f"{len(result.images)} images. Without changes, {accuracy:.0%} are classified correctly.", ""]
    lines += [f"- **{plain(a)}.** {plain(b)}" for a, b in findings(result)]
    if failures:
        lines += ["", "### Requirements not met", "", *(f"- {plain(f)}" for f in failures)]
    return "\n".join(lines) + "\n"


def render(result: Result, model: str, settings: dict) -> str:
    names, images = _short(result.names), result.images
    counts = images["label"].value_counts()
    per_class = f"{counts.min()}" if counts.min() == counts.max() else f"{counts.min()} to {counts.max()}"
    points = "".join(f"<li><strong>{escape(a)}</strong>{escape(b)}</li>" for a, b in findings(result))
    height, width = result.size
    body = [
        f"<h1>{escape(model)}</h1>",
        f'<p class="muted">{len(images)} images, {len(counts)} classes, {per_class} images per class. '
        f"Without changes, {(images['clean_pred'] == images['label']).mean():.0%} are classified correctly.</p>",
        f'<ul class="findings">{points}</ul>',
        "<h2>Accuracy per class</h2>",
        '<p class="muted">Share of images classified correctly, weakest classes first. Darker means more '
        "correct. Point at a cell for counts and intervals.</p>",
        _heatmap(result, names),
        "<h2>What the classes are taken for</h2>",
        '<p class="muted">Mistakes made at least twice, most frequent first.</p>', _confusions(result, names),
    ]
    if result.examples:
        body += ["<h2>Examples of attacks that worked</h2>",
                 '<p class="muted">The two pictures should look the same to you. That is the problem.</p>',
                 _examples(result, names)]
    noise = ("<li>An attack looks for the worst change within ε, so it says how the model fails against "
             "someone trying to fool it, not how often that happens by accident.</li>"
             f"<li>ε applies to the {width}×{height} pixels the model receives, after resizing. It is not "
             "comparable with results at other sizes, such as CIFAR-10 benchmarks at 32×32.</li>"
             "<li>Changes below 1/255 are smaller than one step of an ordinary 8-bit image. They measure how "
             "close the model is to a mistake, and can disappear when the image is saved.</li>"
             if result.eps else "")
    settings = {"attacks": ", ".join(result.attacks) or "none", **settings}
    body += [
        "<h2>How to read this</h2><ul>",
        "<li>A class is called weak only if a gap this large would be unlikely by chance (Fisher exact test at "
        "5%, corrected for the number of comparisons). Smaller gaps in the table may still be real.</li>",
        "<li>Everyday changes have the strength of level 2 of 5 in ImageNet-C: noise 0.12, blur scaled to the "
        "image size, contrast 0.3, JPEG quality 18.</li>", noise,
        "<li>The results hold for images like the ones tested.</li></ul>",
        f'<p class="muted">{escape(", ".join(f"{k} {v}" for k, v in settings.items()))}</p>',
    ]
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Robustness of {escape(model)}</title>'
            f'<style>{STYLE}</style><main>{"".join(body)}</main><div id="tip" role="tooltip"></div>'
            f"<script>{SCRIPT}</script></html>\n")
