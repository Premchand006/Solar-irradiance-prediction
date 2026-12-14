"""Command-line interface: ``solar-irradiance {train,predict,make-synthetic,download}``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

import matplotlib

from solar_irradiance.config import Location, PipelineConfig, SearchConfig


def _add_train_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("train", help="train, evaluate and save a model")
    p.add_argument("--train", type=Path, required=True, help="training CSV")
    p.add_argument("--test", type=Path, required=True, help="held-out test CSV (later period)")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p.add_argument(
        "--feature-set",
        choices=("engineered", "original"),
        default="engineered",
        help="'original' reproduces the notebook's feature selection",
    )
    loc = p.add_argument_group(
        "site location for solar-geometry features (inferred from the data when omitted)"
    )
    loc.add_argument(
        "--no-infer-location",
        action="store_true",
        help="do not infer the location; train without solar-geometry features",
    )
    loc.add_argument("--latitude", type=float)
    loc.add_argument("--longitude", type=float)
    loc.add_argument(
        "--utc-offset",
        type=float,
        default=0.0,
        help="hours from UTC of the timestamps in the data, e.g. 5.5",
    )
    srch = p.add_argument_group("hyperparameter search")
    srch.add_argument(
        "--no-search",
        action="store_true",
        help="skip the search and use the notebook's best parameters",
    )
    srch.add_argument("--n-iter", type=int, default=30)
    srch.add_argument("--cv-splits", type=int, default=5)
    srch.add_argument(
        "--search-max-rows",
        type=int,
        default=200_000,
        help="evenly thin training rows for the search (order preserved)",
    )
    srch.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument(
        "--target",
        choices=("auto", "ghi", "clear_sky_index"),
        default="auto",
        help="auto: clear-sky index when solar geometry is available (default)",
    )
    p.add_argument(
        "--exclude-features",
        nargs="+",
        default=[],
        metavar="NAME",
        help="normalised feature names to leave out, e.g. particulate_matter2_5",
    )
    p.add_argument("--early-stopping-rounds", type=int, default=50)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument(
        "--max-gap",
        type=int,
        default=4,
        help="longest run of missing feature values to interpolate (rows)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument(
        "--learning-curve", action="store_true", help="also plot a learning curve (slow)"
    )


def _add_predict_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("predict", help="predict GHI for a CSV with a trained model")
    p.add_argument("--model-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-gap", type=int, default=4)


def _add_synthetic_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("make-synthetic", help="write a synthetic train/test pair for a demo")
    p.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--train-days", type=int, default=365)
    p.add_argument("--test-days", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)


def _add_download_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "download", help="download a train/test pair from Open-Meteo (ERA5 + CAMS, hourly)"
    )
    p.add_argument("--latitude", type=float, default=27.54, help="default: Bhadla Solar Park")
    p.add_argument("--longitude", type=float, default=71.92)
    p.add_argument(
        "--timezone",
        default="Asia/Kolkata",
        help="IANA zone of the site; timestamps use its standard time (no daylight saving)",
    )
    p.add_argument("--start", type=date.fromisoformat, default=date(2022, 9, 1))
    p.add_argument(
        "--split",
        type=date.fromisoformat,
        default=date(2025, 9, 1),
        help="first day of the test period",
    )
    p.add_argument("--end", type=date.fromisoformat, default=date(2026, 8, 31))
    p.add_argument("--output-dir", type=Path, default=Path("data/open_meteo"))
    p.add_argument(
        "--model",
        default="era5",
        help="Open-Meteo archive model; keep a reanalysis (era5) for a time-consistent record",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="solar-irradiance", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_train_parser(sub)
    _add_predict_parser(sub)
    _add_synthetic_parser(sub)
    _add_download_parser(sub)
    return parser


def _location(args: argparse.Namespace) -> Location | None:
    if args.latitude is None and args.longitude is None:
        return None
    if args.latitude is None or args.longitude is None:
        raise SystemExit("--latitude and --longitude must be given together")
    return Location(args.latitude, args.longitude, args.utc_offset)


def _train(args: argparse.Namespace) -> None:
    from solar_irradiance.pipeline import run_pipeline

    config = PipelineConfig(
        train_path=args.train,
        test_path=args.test,
        output_dir=args.output_dir,
        feature_set=args.feature_set,
        location=_location(args),
        infer_location=not args.no_infer_location,
        target=args.target,
        exclude_features=tuple(args.exclude_features),
        random_state=args.seed,
        max_interpolation_gap=args.max_gap,
        validation_fraction=args.validation_fraction,
        early_stopping_rounds=args.early_stopping_rounds,
        search=SearchConfig(
            enabled=not args.no_search,
            n_iter=args.n_iter,
            n_splits=args.cv_splits,
            max_rows=args.search_max_rows,
            n_jobs=args.n_jobs,
        ),
        make_plots=not args.no_plots,
        learning_curve=args.learning_curve,
    )
    summary = run_pipeline(config)
    rows = []
    for name in ("xgboost", "climatology", "linear_regression"):
        if name in summary["metrics"]:
            for scope in ("all", "daytime"):
                m = summary["metrics"][name][scope]
                rows.append(
                    f"{name:<18} {scope:<8} {m['rmse']:8.2f} {m['mae']:8.2f} {m['r2']:7.3f}"
                )
    print(f"\n{'model':<18} {'subset':<8} {'RMSE':>8} {'MAE':>8} {'R2':>7}")
    print("\n".join(rows))
    if "skill_vs_climatology" in summary["metrics"]:
        print("skill vs climatology:", json.dumps(summary["metrics"]["skill_vs_climatology"]))
    if summary.get("location"):
        loc = summary["location"]
        print(
            f"site location ({loc['source']}): lat {loc['latitude']:.2f}, "
            f"lon {loc['longitude']:.2f}, utc offset {loc['utc_offset']}"
        )
    print(f"\nartifacts written to {Path(args.output_dir).resolve()}")


def _predict(args: argparse.Namespace) -> None:
    from solar_irradiance.pipeline import predict_file

    out = predict_file(args.model_dir, args.input, args.max_gap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} predictions to {args.output}")


def _make_synthetic(args: argparse.Namespace) -> None:
    import pandas as pd

    from solar_irradiance.synthetic import make_synthetic_dataset

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2020-01-01")
    train = make_synthetic_dataset(f"{start:%Y-%m-%d}", args.train_days, seed=args.seed)
    test_start = f"{start + pd.Timedelta(days=args.train_days):%Y-%m-%d}"
    test = make_synthetic_dataset(test_start, args.test_days, seed=args.seed + 1)
    train.to_csv(args.output_dir / "train.csv", index=False, encoding="utf-8")
    test.to_csv(args.output_dir / "test.csv", index=False, encoding="utf-8")
    print(f"wrote {len(train)} train and {len(test)} test rows to {args.output_dir}")


def _download(args: argparse.Namespace) -> None:
    import pandas as pd

    from solar_irradiance.download import download_open_meteo

    if not args.start < args.split <= args.end:
        raise SystemExit("need --start < --split <= --end")
    data = download_open_meteo(
        args.latitude, args.longitude, args.start, args.end, args.timezone, args.model
    )
    when = pd.to_datetime(data[["year", "month", "day"]])
    is_test = (when >= pd.Timestamp(args.split)).to_numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data[~is_test].to_csv(args.output_dir / "train.csv", index=False, encoding="utf-8")
    data[is_test].to_csv(args.output_dir / "test.csv", index=False, encoding="utf-8")
    print(
        f"wrote {int((~is_test).sum())} train and {int(is_test.sum())} test rows "
        f"to {args.output_dir}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Headless: figures are written to disk, never shown. Set here, not at import,
    # so importing the package (e.g. in a notebook) keeps the caller's backend.
    matplotlib.use("Agg")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    handlers = {
        "train": _train,
        "predict": _predict,
        "make-synthetic": _make_synthetic,
        "download": _download,
    }
    handlers[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
