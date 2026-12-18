"""The result object and its HTML report card."""

from __future__ import annotations

import base64
import html
import io
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "macro_f1": "Macro-F1",
    "ece": "Calibration error (ECE)",
    "aurc": "AURC",
    "coverage": "Coverage",
    "selective_error": "Selective error",
}


@dataclass
class Report:
    model_name: str
    n_images: int
    num_classes: int
    class_names: Optional[List[str]]
    clean: Dict[str, float]
    results: List[Dict]
    skipped: List[str]
    target_risk: float
    threshold: Optional[float]
    severities: List[int]
    descriptions: Dict[str, str] = field(default_factory=dict)
    clean_example: Optional[np.ndarray] = field(default=None, repr=False)
    examples: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    example_severity: int = 3

    # ------------------------------------------------------------------ data
    @property
    def shift_names(self) -> List[str]:
        seen: List[str] = []
        for r in self.results:
            if r["shift"] not in seen:
                seen.append(r["shift"])
        return seen

    def value(self, shift: str, severity: int, metric: str = "macro_f1") -> float:
        for r in self.results:
            if r["shift"] == shift and r["severity"] == severity:
                return r[metric]
        raise KeyError((shift, severity))

    def drop(self, metric: str = "macro_f1") -> Dict[str, List[float]]:
        """Clean score minus shifted score, per shift and severity (positive = worse)."""
        base = self.clean[metric]
        return {s: [base - self.value(s, sev, metric) for sev in self.severities] for s in self.shift_names}

    def worst(self, metric: str = "macro_f1", n: int = 3) -> List[Dict]:
        """The ``n`` shifts with the largest drop at their worst severity."""
        rows = []
        for name in self.shift_names:
            own = [r for r in self.results if r["shift"] == name]
            bad = min(own, key=lambda r: r[metric])
            rows.append({"shift": name, "severity": bad["severity"], "value": bad[metric],
                         "drop": self.clean[metric] - bad[metric]})
        rows.sort(key=lambda r: -r["drop"])
        return rows[:n]

    def summary(self, metric: str = "macro_f1") -> str:
        c = self.clean
        lines = [
            f"shiftcard report: {self.model_name}, {self.n_images} images, {self.num_classes} classes",
            f"clean: macro-F1 {c['macro_f1']:.3f} | accuracy {c['accuracy']:.3f} | ECE {c['ece']:.3f}",
            f"largest {METRIC_LABELS[metric]} drops:",
        ]
        for w in self.worst(metric):
            lines.append(f"  {w['shift']:<16} severity {w['severity']}: {w['value']:.3f} ({-w['drop']:+.3f})")
        if self.threshold is None:
            lines.append(f"no confidence threshold reaches {self.target_risk:.0%} error on clean data")
        else:
            lines.append(
                f"abstention: refusing predictions below confidence {self.threshold:.3f} gives "
                f"{c['selective_error']:.1%} error at {c['coverage']:.0%} coverage on clean data"
            )
        if self.skipped:
            lines.append(f"skipped (need RGB): {', '.join(self.skipped)}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def to_dict(self) -> Dict:
        return {
            "model_name": self.model_name,
            "n_images": self.n_images,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "clean": self.clean,
            "results": self.results,
            "skipped": self.skipped,
            "target_risk": self.target_risk,
            "threshold": self.threshold,
            "severities": self.severities,
        }

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        def clean_nan(o):
            if isinstance(o, float) and math.isnan(o):
                return None
            if isinstance(o, dict):
                return {k: clean_nan(v) for k, v in o.items()}
            if isinstance(o, list):
                return [clean_nan(v) for v in o]
            return o

        text = json.dumps(clean_nan(self.to_dict()), indent=indent)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return text

    # ------------------------------------------------------------------ html
    def save_html(self, path: str) -> str:
        """Write a self-contained HTML report card and return its path."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_html())
        return path

    def to_html(self) -> str:
        e = html.escape
        c = self.clean
        worst = self.worst("macro_f1")

        def fmt(v: float, pct: bool = False) -> str:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return "n/a"
            return f"{v:.0%}" if pct else f"{v:.3f}"

        def cell(drop: float, text: str) -> str:
            hue = 140 if drop <= 0 else 140 * (1 - min(drop / 0.4, 1.0))
            return f'<td style="background:hsl({hue:.0f},65%,86%)">{text}</td>'

        def heat(metric: str, higher_is_better: bool = True) -> str:
            head = "".join(f"<th>{s}</th>" for s in self.severities)
            rows = []
            for name in self.shift_names:
                tds = []
                for sev in self.severities:
                    v = self.value(name, sev, metric)
                    d = (c[metric] - v) if higher_is_better else (v - c[metric])
                    tds.append(cell(d, fmt(v)))
                rows.append(
                    f'<tr><th class="name" title="{e(self.descriptions.get(name, ""))}">{e(name)}</th>{"".join(tds)}</tr>'
                )
            return (f'<table class="heat"><tr><th>shift \\ severity</th>{head}</tr>'
                    f'<tr><th class="name">clean</th><td colspan="{len(self.severities)}">{fmt(c[metric])}</td></tr>'
                    f'{"".join(rows)}</table>')

        cards = "".join(
            f'<div class="card"><div class="k">{e(w["shift"])}</div>'
            f'<div class="v">{fmt(w["value"])}</div>'
            f'<div class="d">macro-F1 {-w["drop"]:+.3f} at severity {w["severity"]}</div>'
            f'<div class="s">{e(self.descriptions.get(w["shift"], ""))}</div></div>'
            for w in worst
        )

        if self.threshold is None:
            abstain = (f"<p>No confidence threshold keeps clean error at or below "
                       f"{self.target_risk:.0%}, so this model cannot abstain its way to that target.</p>")
        else:
            top = max(self.severities)
            rows = "".join(
                f"<tr><th class='name'>{e(n)}</th>"
                f"<td>{fmt(self.value(n, self.example_severity, 'coverage'), True)}</td>"
                f"<td>{fmt(self.value(n, self.example_severity, 'selective_error'), True)}</td>"
                f"<td>{fmt(self.value(n, top, 'coverage'), True)}</td>"
                f"<td>{fmt(self.value(n, top, 'selective_error'), True)}</td></tr>"
                for n in self.shift_names
            )
            abstain = (
                f"<p>On clean data, refusing every prediction with confidence below "
                f"<b>{self.threshold:.3f}</b> keeps the error at <b>{fmt(c['selective_error'], True)}</b> "
                f"while answering <b>{fmt(c['coverage'], True)}</b> of cases (target {self.target_risk:.0%}). "
                f"Below: the same threshold under shift. If the error climbs while coverage stays high, "
                f"the model is confidently wrong and abstention will not protect you.</p>"
                f"<table class='plain'><tr><th>shift</th><th>coverage, sev {self.example_severity}</th>"
                f"<th>error, sev {self.example_severity}</th><th>coverage, sev {top}</th><th>error, sev {top}</th></tr>"
                f"<tr><th class='name'>clean</th><td>{fmt(c['coverage'], True)}</td><td>{fmt(c['selective_error'], True)}</td>"
                f"<td></td><td></td></tr>{rows}</table>"
            )

        strip = ""
        if self.clean_example is not None and self.examples:
            figs = [f'<figure><img src="{_png(self.clean_example)}" alt="clean"><figcaption>clean</figcaption></figure>']
            figs += [f'<figure><img src="{_png(img)}" alt="{e(n)}"><figcaption>{e(n)}</figcaption></figure>'
                     for n, img in self.examples.items()]
            strip = (f"<h2>What the shifts look like <span>(severity {self.example_severity})</span></h2>"
                     f'<div class="strip">{"".join(figs)}</div>')

        skipped = (f"<p class='note'>Skipped because the images are grayscale: {e(', '.join(self.skipped))}.</p>"
                   if self.skipped else "")
        classes = f" &middot; classes: {e(', '.join(self.class_names))}" if self.class_names else ""

        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>shiftcard: {e(self.model_name)}</title>
<style>
:root{{--ink:#14161a;--mute:#5b6170;--line:#e3e5ea;--bg:#fbfaf7}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:980px;margin:0 auto;padding:40px 24px 64px}}
header .brand{{font:600 13px ui-monospace,Menlo,Consolas,monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--mute)}}
h1{{font-size:34px;line-height:1.1;margin:6px 0 4px;letter-spacing:-.02em}}
.meta{{color:var(--mute)}} h2{{font-size:19px;margin:40px 0 12px}} h2 span{{color:var(--mute);font-weight:400}}
.scores{{display:flex;gap:28px;flex-wrap:wrap;margin-top:20px}}
.scores div b{{display:block;font:600 26px ui-monospace,Menlo,Consolas,monospace}} .scores div{{color:var(--mute);font-size:13px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}}
.card{{background:#fff;border:1px solid var(--line);border-left:4px solid #d1453b;border-radius:8px;padding:14px 16px}}
.card .k{{font-weight:600}} .card .v{{font:600 28px ui-monospace,Menlo,Consolas,monospace;margin:2px 0}}
.card .d{{color:#b3362d;font-size:13px}} .card .s{{color:var(--mute);font-size:13px;margin-top:6px}}
table{{border-collapse:collapse;width:100%;background:#fff;border:1px solid var(--line);border-radius:8px;overflow:hidden}}
th,td{{padding:7px 10px;text-align:center;border-bottom:1px solid var(--line);font-size:13px}}
td{{font-family:ui-monospace,Menlo,Consolas,monospace}} th.name{{text-align:left;font-weight:500;white-space:nowrap}}
.strip{{display:flex;gap:10px;flex-wrap:wrap}} figure{{margin:0;text-align:center}}
figure img{{width:96px;height:96px;object-fit:cover;border-radius:6px;border:1px solid var(--line);image-rendering:auto}}
figcaption{{font-size:11px;color:var(--mute);margin-top:2px}} .note{{color:var(--mute);font-size:13px}}
footer{{margin-top:48px;color:var(--mute);font-size:12px;border-top:1px solid var(--line);padding-top:14px}}
</style></head><body><main>
<header><div class="brand">shiftcard &middot; report card</div>
<h1>{e(self.model_name)}</h1>
<div class="meta">{self.n_images} test images &middot; {self.num_classes} classes{classes} &middot; {len(self.shift_names)} shifts &times; {len(self.severities)} severities</div>
<div class="scores"><div><b>{fmt(c['macro_f1'])}</b>clean macro-F1</div><div><b>{fmt(c['accuracy'])}</b>clean accuracy</div>
<div><b>{fmt(c['ece'])}</b>clean ECE</div><div><b>{fmt(worst[0]['value']) if worst else 'n/a'}</b>worst macro-F1 under shift</div></div></header>
<h2>Where it breaks</h2><div class="cards">{cards}</div>
<h2>Macro-F1 under shift <span>(green = holds up, red = drops 0.4 or more)</span></h2>{heat('macro_f1')}
<h2>Calibration under shift <span>(ECE, lower is better)</span></h2>{heat('ece', higher_is_better=False)}
<h2>When should it abstain?</h2>{abstain}
{strip}{skipped}
<footer>Generated by shiftcard. Synthetic shifts approximate, but do not replace, validation on data from a new site.
Not a clinical validation tool.</footer>
</main></body></html>"""


def _png(arr: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
