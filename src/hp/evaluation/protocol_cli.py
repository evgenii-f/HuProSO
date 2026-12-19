"""The command line shared by the test protocols of scripts/evaluate.py: how a model is named (a run folder or
checkpoint, a row of a registry, a point of a front), which poses (--split, --poses), where the results go (--out),
and the settings of a method (--set key=value, --settings JSON).

A protocol (completion, denoising; later generation, runtime) adds its own options to these and gets {label: spec} from
models(), the specs of hp.evaluation.completion.build: {"run": <folder>} or {"posedflow": <.ckpt>}, with optional
"weights", "method", "prior" and "dflow".
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml

SPLITS = ("valid", "test")


class UsageError(ValueError):
    """A wrong combination of flags or an unknown model: scripts/evaluate.py reports it as a usage error."""

DFLOW_KEYS = ("lr", "running_weight", "steps", "optimizer")  # D-Flow: arguments of completion.run(); the
# other keys go to the prior


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("models (any mix, at least one)")
    group.add_argument("--run", nargs="+", default=[], metavar="[LABEL=]PATH",
                       help="a run or checkpoint folder (model.json and weights), or a PoseD-Flow .ckpt; the label "
                            "defaults to the path below ~/data/experiments, the method and a hash of the settings")
    group.add_argument("--weights", default=None, help="with --run: weights_ema (default) or weights")
    group.add_argument("--models", nargs="+", default=[], metavar="LABEL",
                       help="rows of the registry (all: every row)")
    group.add_argument("--points", default=None,
                       help="a YAML file of scripts/select_test_points.py: its points (all, or --fronts)")
    group.add_argument("--fronts", nargs="+", default=None, help='with --points: only these fronts, e.g. "RSGM dflow"')
    group.add_argument("--method", default=None, help="with --run: the method of the protocol (default its own)")
    group.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", dest="assignments",
                       help="with --run: settings of the method, values read as YAML (0.05, true, [1, 2], edm)")
    group.add_argument("--settings", default=None, metavar="JSON",
                       help="with --run: settings of the method as a JSON object; --set overrides its keys")
    group.add_argument("--like", default=None, metavar="LABEL",
                       help="with --run: the method and settings of this row of the registry or point of a front "
                            "(--method, --settings and --set override them)")


def add_common_arguments(parser: argparse.ArgumentParser, out: str, quick: Optional[int] = None,
                         poses: bool = True, quick_help: Optional[str] = None) -> None:
    """quick: the number of validation poses of --quick for this protocol (no --quick without it). poses=False: a
    protocol that does not run on the first n poses (no --poses); its --quick is a flag, described by quick_help."""
    group = parser.add_argument_group("common")
    group.add_argument("--split", choices=SPLITS + ("all",), default=None,
                       help="the poses: valid (the fixed validation draw), test (default), or all (valid, then test)")
    if poses:
        group.add_argument("--poses", type=int, default=None, help="the first n poses of the split (a quick check, "
                                                                   "kept in a folder of its own)")
    if not poses and quick_help:
        group.add_argument("--quick", action="store_const", const=True, default=None, help=quick_help)
    elif quick is not None:
        group.add_argument("--quick", action="store_const", const=quick, default=None,
                           help=f"a quick check on the validation: --split valid --poses {quick} (--poses overrides "
                                f"the number); the first poses of the validation draw, so a subset of the full one")
    group.add_argument("--out", default=out, help=f"the results root (default {out}); see split_dir")
    group.add_argument("--device", default="cuda:0", help="cuda:N | mps | cpu")
    group.add_argument("--rotations", default=None, help="the data folder (default: that of the protocol)")
    group.add_argument("--recompute", action="store_true",
                       help="replace results made with other settings (otherwise they are reported and kept)")
    group.add_argument("--force", action="store_true",
                       help="compute every result again, even one made with these settings (implies --recompute)")
    group.add_argument("--dry-run", action="store_true",
                       help="print what would run and what is already there, run nothing")


def resolve_poses(args: argparse.Namespace) -> None:
    """--split and --poses after --quick: --quick means the validation and its number of poses (unless --poses);
    without it the split defaults to the test. Raises UsageError on --quick with another split."""
    if getattr(args, "quick", None) is None:
        args.split = args.split or "test"
        return
    if args.split not in (None, "valid"):
        raise UsageError(f"--quick is a check on the validation, not on --split {args.split}")
    args.split = "valid"
    if hasattr(args, "poses"):
        args.poses = args.poses if args.poses is not None else args.quick


def splits(split: str) -> List[str]:
    return list(SPLITS) if split == "all" else [split]


class SoftStop:
    """Ctrl+C once: the current unit of work is finished, then the run stops and the same command continues it (stop()
    is true); Ctrl+C again: at once."""

    def __init__(self, unit: str):
        self.unit, self.requested = unit, False

    def __call__(self, *_) -> None:
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print(f"\n  stop requested: stops after the current {self.unit} (Ctrl+C again: at once)", flush=True)

    def stop(self) -> bool:
        return self.requested


def split_dir(out, split: str, poses: Optional[int] = None) -> Path:
    """Where the results of a split go: the test in <out> itself (as the caches made before splits existed), the
    validation in <out>/valid; a quick check of the first n poses in <out>/<split>_first<n>."""
    out = Path(out).expanduser()
    if poses is not None:
        return out / f"{split}_first{poses}"
    return out if split == "test" else out / split


def parse_value(text: str):
    return yaml.safe_load(text) if text != "" else ""


def method_settings(settings: Optional[str] = None, assignments: Iterable[str] = ()) -> dict:
    """The settings of --settings (a JSON object) updated by --set key=value."""
    values = {}
    if settings:
        values = json.loads(settings)
        if not isinstance(values, dict):
            raise UsageError(f"--settings must be a JSON object, not {settings!r}")
    for item in assignments:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise UsageError(f"--set takes key=value, not {item!r}")
        values[key] = parse_value(text)
    return values


def run_spec(path: str, weights: Optional[str] = None, method: Optional[str] = None,
             settings: Optional[dict] = None, default_method: str = "dflow") -> dict:
    """The spec of a run folder or a PoseD-Flow .ckpt with a method and its settings, as the rows of the registry
    hold them: for D-Flow lr, running_weight, steps and optimizer under "dflow" and the rest under "prior"; for the
    other methods all under "prior"."""
    spec = {"posedflow": path} if str(path).endswith(".ckpt") else {"run": path}
    if weights and "run" in spec:
        spec["weights"] = weights
    method = method or default_method
    settings = dict(settings or {})
    if method == "dflow":
        dflow = {key: settings.pop(key) for key in DFLOW_KEYS if key in settings}
        if dflow:
            spec["dflow"] = dflow
    else:
        spec["method"] = method
    if settings:
        spec["prior"] = settings
    return spec


def short_hash(value) -> str:
    """The first characters of the hash of a JSON value, for labels."""
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()[:8]


def git_commit() -> str:
    """The commit of the repository of this code, with "+dirty" if it has uncommitted changes."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"
    return (commit or "unknown") + ("+dirty" if dirty else "")


def default_label(path: str, spec: dict) -> str:
    """The path below ~/data/experiments (or the file name of a .ckpt), the method unless D-Flow, and a hash of the
    settings when there are any: other settings never share a label (and so a cache entry)."""
    p = Path(path).expanduser()
    root = Path("~/data/experiments").expanduser()
    name = str(p.relative_to(root)) if p.is_relative_to(root) else (p.name if p.suffix == ".ckpt" else str(path))
    parts = [name]
    if spec.get("method"):
        parts.append(spec["method"])
    settings = {key: spec[key] for key in ("weights", "prior", "dflow", "settings") if key in spec}
    if settings:
        parts.append(short_hash(settings))
    return ", ".join(parts)


def method_of(spec: dict, default_method: str = "dflow") -> Tuple[str, dict]:
    """(method, settings) of a spec, the inverse of run_spec: "prior" and "dflow" in one dict."""
    return spec.get("method", default_method), {**spec.get("prior", {}), **spec.get("dflow", {})}


def point_specs(points: Optional[str], fronts: Optional[Iterable[str]] = None) -> Dict[str, dict]:
    """{label: spec} of the points of a YAML file of scripts/select_test_points.py (all fronts, or these)."""
    if not points or not Path(points).expanduser().is_file():
        return {}
    data = yaml.safe_load(Path(points).expanduser().read_text())
    return {p["label"]: p["spec"] for name, ps in data.items() if not fronts or name in fronts for p in ps}


def models(args: argparse.Namespace, registry: Dict[str, dict], default_method: str = "dflow",
           known: Optional[Dict[str, dict]] = None, spec_of=None, settings_of=None) -> Dict[str, dict]:
    """{label: spec} of --run, --models and --points, in that order; labels of points among --models restrict the
    points to them. --like takes the method and settings of a row of the registry or of `known` (the points of the
    protocol). A protocol whose specs are not those of completion gives spec_of(path, weights, method, settings,
    default_method) for a --run (default run_spec) and settings_of(spec, default_method) -> (method, settings) for
    --like (default method_of). Raises UsageError on an unknown label, on --set / --settings / --method / --weights /
    --like without --run, and on one label with two specs."""
    spec_of = spec_of or run_spec
    settings_of = settings_of or method_of
    out: Dict[str, dict] = {}

    def add(label: str, spec: dict, where: str) -> None:
        if label in out and out[label] != spec:
            raise UsageError(f"the label {label!r} of {where} has another spec than before")
        if label in registry and registry[label] != spec:
            raise UsageError(f"the label {label!r} of {where} is a row of the registry with another spec")
        out[label] = spec

    settings = method_settings(args.settings, args.assignments)
    like = getattr(args, "like", None)
    if not args.run and (settings or args.method or args.weights or like):
        raise UsageError("--set, --settings, --method, --weights and --like apply to --run models")
    method = args.method
    if like:
        lookup = {**(known or {}), **registry}
        if like not in lookup:
            raise UsageError(f"--like {like!r}: not a row of the registry nor a point")
        like_method, like_settings = settings_of(lookup[like], default_method)
        if method and method != like_method:
            raise UsageError(f"--like {like!r} is {like_method}, not --method {method}")
        method, settings = like_method, {**like_settings, **settings}
    for item in args.run:
        label, sep, path = item.rpartition("=")
        path = path if sep else item
        spec = spec_of(path, args.weights, method, settings, default_method)
        add(label if sep else default_label(path, spec), spec, "--run")
    points = {}
    if args.points:
        fronts = yaml.safe_load(Path(args.points).read_text())
        missing = set(args.fronts or []) - set(fronts)
        if missing:
            raise UsageError(f"no fronts {sorted(missing)} in {args.points}; there are {list(fronts)}")
        points = point_specs(args.points, args.fronts)
    elif args.fronts:
        raise UsageError("--fronts needs --points")
    names = list(registry) if args.models == ["all"] else args.models
    unknown = [name for name in names if name not in registry and name not in points]
    if unknown:
        raise UsageError(f"not in the registry{' nor in ' + args.points if args.points else ''}: {unknown}")
    named_points = [] if args.models == ["all"] else [name for name in names if name in points]
    for name in names:
        if name in registry:
            add(name, registry[name], "--models")
    for label, spec in points.items():  # --models naming points: only those
        if not named_points or label in named_points:
            add(label, spec, args.points)
    if not out:
        raise UsageError("no models: give --run, --models or --points")
    return out


def recorded(points: Optional[str]) -> Dict[str, dict]:
    """{label: the validation numbers recorded with the point} of a --points file (empty without one)."""
    if not points:
        return {}
    fronts = yaml.safe_load(Path(points).read_text())
    return {p["label"]: p["validation"] for ps in fronts.values() for p in ps if "validation" in p}
