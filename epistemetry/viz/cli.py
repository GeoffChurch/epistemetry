"""The `epistemetry` console script; its one verb is `plot` (spec §1.3-§1.4).

    epistemetry plot spec.yaml
    epistemetry plot spec.yaml --where V=10000
    epistemetry plot --source mod:attr --x size:log2 --series arm --facet venue --where V=5000 \\
        --interval credible:0.95 --display identity --out curves.html

Every field of the schema (`epistemetry.viz.spec.FIELDS`) is a flag: `--facet`, `--where ATTR=L1,L2` and
`--reference` repeat, `--order` takes its levels comma-separated, `y_label` is `--y-label`. Flags turn into the same
mapping a YAML spec is, a flag replacing its field of the spec (`where` attribute by attribute), and one parser
(`epistemetry.viz.spec.parse`) reads either. The current directory is importable, as under `python -m`, so a source
or a display in the project the verb is run from resolves.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from epistemetry.viz.spec import draw, overlay, parse, resolve_source


def _where(items: Sequence[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for item in items:
        attribute, sep, levels = item.partition("=")
        if not sep or not attribute or not levels:
            raise SystemExit(f"--where is ATTR=LEVEL[,LEVEL...], got {item!r}")
        out[attribute] = levels.split(",")
    return out


def flags(ns: argparse.Namespace) -> dict[str, object]:
    """The flags given, as a spec's fields."""
    given = {"source": ns.source, "x": ns.x, "series": ns.series, "interval": ns.interval, "display": ns.display,
             "out": ns.out, "title": ns.title, "y_label": ns.y_label}
    raw: dict[str, object] = {k: v for k, v in given.items() if v is not None}
    if ns.facet is not None:
        raw["facets"] = ns.facet
    if ns.where is not None:
        raw["where"] = _where(ns.where)
    if ns.order is not None:
        raw["order"] = ns.order.split(",")
    if ns.reference is not None:
        raw["references"] = ns.reference
    return raw


def load_yaml(path: Path) -> Mapping[str, object]:
    """A YAML spec's mapping; pyyaml is the `viz` extra's."""
    try:
        import yaml
    except ImportError:
        raise SystemExit("a YAML spec needs pyyaml: pip install 'epistemetry[viz]' (or give every field as a flag)") \
            from None
    doc = yaml.safe_load(path.read_text())
    if not isinstance(doc, Mapping):
        raise SystemExit(f"{path}: a spec is a mapping of its fields")
    return doc


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="epistemetry")
    verbs = p.add_subparsers(dest="verb", required=True)
    plot = verbs.add_parser("plot", help="draw a slice of a belief: a figure and its table's CSV")
    plot.add_argument("spec", nargs="?", type=Path, help="a YAML spec; flags replace its fields")
    plot.add_argument("--source", help="module:attr naming the slice source")
    plot.add_argument("--x", help="ATTR:log2 or ATTR:linear")
    plot.add_argument("--series", help="the attribute each line is a level of")
    plot.add_argument("--facet", action="append", help="an attribute with one panel per level (repeats)")
    plot.add_argument("--where", action="append", help="ATTR=LEVEL[,LEVEL...]: the levels kept (repeats)")
    plot.add_argument("--interval", help="credible:LEVEL, predictive:LEVEL or observed:LEVEL (required)")
    plot.add_argument("--display", help="identity, or module:attr naming a Display (required)")
    plot.add_argument("--order", help="the series levels drawn, in palette order, comma-separated")
    plot.add_argument("--reference", action="append", help="a series level drawn grey and dashed (repeats)")
    plot.add_argument("--out", help="the figure: .html, .pdf or .svg; its table's CSV goes beside it")
    plot.add_argument("--title")
    plot.add_argument("--y-label", dest="y_label")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = parser().parse_args(argv)
    if "" not in sys.path and str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    raw = overlay(load_yaml(ns.spec) if ns.spec is not None else {}, flags(ns))
    try:
        source_spelled, plot = parse(raw)
        table = draw(resolve_source(source_spelled), plot)
    except (ValueError, TypeError) as e:
        print(f"epistemetry plot: {e}", file=sys.stderr)
        return 2
    print(f"{plot.out} ({len(table.lines)} lines, {len(table.points)} points; table {plot.out.with_suffix('.csv')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
