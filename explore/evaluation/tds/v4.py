"""Twisted SMC (hp.models.inpainting, particles > 1) against RePaint's repeats on V4, at the same network calls.
VALIDATION only (V4: 1000 poses, K = 10, MPVPE mm, APD cm).

The two points of the cascades are DPS without replacement, 400 EDM steps: t91r5 (r = 5 repeats, guidance 0.0333) and
t14 (r = 15, guidance 0.0599); per hypothesis 2000 and 6000 network calls. TDS with P particles and no repeats costs
P * 400: P = 5 against t91r5, P = 15 against t14, with the same guided step as the proposal ("dps").

    python explore/evaluation/tds/v4.py run --model kx123 --setting t91r5 --twists 0.003 0.01 0.03 --device cuda:0
    # with RePaint's repeats as the move: t91r5's r = 5 and guidance with P = 3, against t14 (6000 calls each)
    python explore/evaluation/tds/v4.py run --model kx123 --setting t14 --twists 0.01 --particles 3 --repeats 5 \
        --guidance 0.03330060246460422 --device cuda:0
    # the Langevin corrector: t91r5's repeats as moves at t of c times the step (rsgm_inpaint corrector = c)
    python explore/evaluation/tds/v4.py corrector --model kx123 --correctors 2 4 --device cuda:0
    python explore/evaluation/tds/v4.py summary                  # on the Mac, after copying the rows

Rows: "tds <model> <setting> tw<twist>" in the completion cache (valid/), their controls "<control> V4 <setting>"
(kx123 V4 t91r5 and so on, scripts/expert_grid.py). S: the change beyond s10's V4 front at the same APD, the mean of its
mean and best-of-10 parts, TDS minus control (lower is better), as in explore/evaluation/rsgm_optimizers/edm2.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "explore/noise_expert"))

EXP = Path("~/data/experiments").expanduser()
MODELS = {"kx123": EXP / "noise_expert/band/kx123",
          "g3s11": EXP / "noise_expert/grid/composites/g3_1024x2_d01_s11"}
CONTROLS = {"kx123": "kx123", "g3s11": "g3_1024x2_d01_s11"}
GUIDANCE_T91R5 = 0.03330060246460422  # t14 keeps the guidance of its point (0.0599)
PARTICLES = {"t91r5": 5, "t14": 15}


def label(model, setting, twist, proposal="dps", particles=None, repeats=1):
    moved = "" if particles is None and repeats == 1 else f" p{particles or PARTICLES[setting]}r{repeats}"
    return f"tds {model} {setting} tw{twist:g}" + moved + ("" if proposal == "dps" else f" {proposal}")


def extra(setting, twist, proposal="dps", particles=None, repeats=1, guidance=None):
    """The settings over POINT: P particles (default: the budget of `setting` with no repeats), r repeats as the
    move, the guidance (default: that of `setting`)."""
    sets = [f"resample={repeats}", f"particles={particles or PARTICLES[setting]}", f"twist={twist:g}",
            f"proposal={proposal}"]
    if guidance is None and setting == "t91r5":
        guidance = GUIDANCE_T91R5
    if guidance is not None:
        sets.append(f"guidance={guidance}")
    return ["--set", *sets]


def cmd_run(args):
    import expert_grid as E

    for twist in args.twists:
        E.evaluate_v4(label(args.model, args.setting, twist, args.proposal, args.particles, args.repeats),
                      MODELS[args.model],
                      extra(args.setting, twist, args.proposal, args.particles, args.repeats, args.guidance),
                      args.device)
    print(f"tds {args.model} {args.setting} done", flush=True)


def cmd_corrector(args):
    import expert_grid as E

    for c in args.correctors:
        E.evaluate_v4(f"lc {args.model} t91r5 r{args.corrector_repeats} c{c:g}", MODELS[args.model],
                      ["--set", f"resample={args.corrector_repeats}", f"corrector={c:g}", f"guidance={GUIDANCE_T91R5}"],
                      args.device)
    print(f"lc {args.model} done", flush=True)


def cmd_summary(args):
    import expert_grid as E
    from front_gap import at, front, per_pose

    rng = np.random.default_rng(0)
    pp = lambda name: per_pose(E.v4_row(name))  # noqa: E731
    tags = {"fw14": "t14", "fb91": "t91r5"}
    points = [tuple(x.mean() for x in pp(f"s10 V4 {tags.get(p['tag'], p['tag'])}")) for p in E.front_points()]
    points = [(m, a, b) for m, b, a in points]  # per_pose gives (mean, best, APD); front wants (mean, APD, best)
    F, G = front(points, 0), front(points, 2)

    def interval(d):
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]"

    def gain(v, c):  # S of v against c
        a0 = c[2].mean()
        dm, db, da = ((x - b).mean() for x, b in zip(v, c))
        return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2, da

    rows = sorted({p.name for pattern in ("tds_*", "lc_*") for p in (E.CACHE / "valid").glob(pattern)})
    print("Rows minus their control (same setting) and minus the model's t14, validation V4, 1000 poses, K = 10 "
          "(MPVPE mm, APD cm)\n")
    print("| row | mean / best / APD | control | Δ mean [95%] | Δ best of 10 [95%] | Δ APD | S | S vs t14 |")
    print("|---|---|---|---|---|---|---|---|")
    for folder in rows:
        name = folder.replace("_", " ")
        model, setting = name.split()[1], name.split()[2]
        new, old, t14 = name, f"{CONTROLS[model]} V4 {setting}", f"{CONTROLS[model]} V4 t14"
        if not (E.complete(new) and E.complete(old)):
            print(f"| {name} | incomplete | | | | | | |")
            continue
        v, c = pp(new), pp(old)
        s, da = gain(v, c)
        s14 = f"{gain(v, pp(t14))[0]:+.2f}" if E.complete(t14) else ""
        print(f"| {name} | " + " / ".join(f"{x.mean():.2f}" for x in v) + " | "
              + " / ".join(f"{x.mean():.2f}" for x in c) + f" | {interval(v[0] - c[0])} | {interval(v[1] - c[1])} | "
              f"{da:+.2f} | {s:+.2f} | {s14} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "corrector", "summary"])
    parser.add_argument("--model", choices=list(MODELS), default="kx123")
    parser.add_argument("--setting", choices=list(PARTICLES), default="t91r5")
    parser.add_argument("--twists", type=float, nargs="+", default=[0.01])
    parser.add_argument("--proposal", choices=["dps", "twist"], default="dps")
    parser.add_argument("--particles", type=int, help="P (default: the budget of --setting, no repeats)")
    parser.add_argument("--repeats", type=int, default=1, help="RePaint's r as the move of the SMC")
    parser.add_argument("--guidance", type=float, help="default: that of --setting")
    parser.add_argument("--correctors", type=float, nargs="+", default=[2.0], help="c of the Langevin corrector")
    parser.add_argument("--corrector-repeats", type=int, default=5, help="r with the corrector (t91r5: 5)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    {"run": cmd_run, "corrector": cmd_corrector, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
