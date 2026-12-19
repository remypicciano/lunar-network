"""Ordered, reproducible rebuild of the derived data and 3D figures.

The pipeline is intentionally a thin sequence of the modules, so each step can
also be run on its own:

``slope``       gradient.py        -> gradient_data.npz (20 degree eligibility)
``labels``      overlay.py         -> 80 m label overlay + 2D site map
``candidates``  eligibility.py     -> eligible_sites.npz (50 m point sample)
``areas``       areas.py           -> 5 m eligible blob rasters + index
``placement``   place.py           -> weighted stations + confirmed links (LOS/Fresnel)
``figures``     rendering.py       -> interactive 3D HTML + PNGs

Examples
--------
Rebuild everything derived from the downloaded tiles::

    python pipeline.py --steps all

Rebuild only the eligible areas and their 3D view::

    python pipeline.py --steps areas,figures

Objective note: ``place.py`` ranks points by slope/uncertainty/elevation/blob
size, ranks links by LOS margin (curvature + Fresnel), distance and endpoint
quality, then greedily selects a connected backbone that is both high scoring
and wide covering (see ``place.py`` docstring for the weights).

The default step list is ``labels,candidates,areas,placement,figures``. ``slope`` is
excluded because it is the expensive full-resolution pass and its output
(``gradient_data.npz``) is reused when present; include it explicitly for a
clean-room rebuild.
"""

from __future__ import annotations

import argparse
import time

DEFAULT_STEPS = ("labels", "candidates", "areas", "placement", "figures")
ALL_STEPS = ("slope", "labels", "candidates", "areas", "placement", "figures")


def _run_slope() -> None:
    import gradient

    gradient.main()


def _run_labels() -> None:
    from overlay import build_overlay, render_preview
    from sites import SiteRegistry

    registry = SiteRegistry.from_directory()
    build_overlay(registry)
    render_preview()


def _run_candidates() -> None:
    from eligibility import build_candidate_dataset

    build_candidate_dataset()


def _run_areas() -> None:
    from areas import build_areas

    build_areas()


def _run_placement() -> None:
    from place import build_placement

    build_placement()


def _run_figures() -> None:
    import rendering

    rendering.main_3d()
    rendering.main_areas()
    rendering.main_placement()


STEPS = {
    "slope": _run_slope,
    "labels": _run_labels,
    "candidates": _run_candidates,
    "areas": _run_areas,
    "placement": _run_placement,
    "figures": _run_figures,
}


def run(steps: list[str]) -> None:
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise SystemExit(f"unknown step(s): {', '.join(unknown)}; choose from {', '.join(STEPS)}")

    started = time.time()
    for index, step in enumerate(steps, start=1):
        print(f"\n=== [{index}/{len(steps)}] {step} " + "=" * (44 - len(step)))
        step_started = time.time()
        STEPS[step]()
        print(f"--- {step} finished in {time.time() - step_started:.1f}s")
    print(f"\nPipeline finished in {time.time() - started:.1f}s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--steps",
        default=",".join(DEFAULT_STEPS),
        help=(
            "comma-separated steps in order, or 'all'. "
            f"Available: {', '.join(ALL_STEPS)} (default: {','.join(DEFAULT_STEPS)})"
        ),
    )
    args = ap.parse_args(argv)
    steps = list(ALL_STEPS) if args.steps.strip() == "all" else [
        part.strip() for part in args.steps.split(",") if part.strip()
    ]
    if not steps:
        raise SystemExit("no steps selected")
    run(steps)


if __name__ == "__main__":
    main()
