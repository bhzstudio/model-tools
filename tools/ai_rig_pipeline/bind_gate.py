"""Bind gate (#3): catch a bad skin or skeleton on a rigged GLB before retarget and bake.

Usage:
  python tools/ai_rig_pipeline/bind_gate.py <rigged.glb> <out.json> <out.png>

1. Rest: at the bind pose every skinned vertex lands where the unskinned mesh puts it (REST_TOL).
2. Per skin joint: turn it ANGLE_DEG about its local X and measure
   (a) the fraction of vertices that moved (a joint no vertex follows, or a turn that moves nothing, fails),
   (b) the largest move of a vertex the joint's subtree does not influence (STILL_TOL),
   (c) the largest opening between vertices that touch at rest but sit in the two groups (SEAM_TOL).
3. A skinned mesh node parented under a joint moves twice (skin + parent): its nearest joint fails.
Tolerances are fractions of the model's largest extent. Writes the JSON per joint and skel_gate's
front/side PNG. Exits 0 on PASS, 1 on FAIL or on an unreadable / skinless input.
"""

import json
import math
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import inject_clips as IC  # noqa: E402
import rig_static as R  # noqa: E402
import skel_gate as SG  # noqa: E402

ANGLE_DEG = 10.0
REST_TOL = 0.005
MOVE_EPS = 1e-4
STILL_TOL = 1e-3
SEAM_TOL = 0.01
TOUCH = 1e-5


def _mat(m16) -> np.ndarray:
    """glTF column-major 16 floats -> 4x4."""
    return np.asarray(m16, dtype=float).reshape(4, 4).T


def _homog(p: np.ndarray) -> np.ndarray:
    return np.c_[p, np.ones(len(p))]


def _part(doc: dict, bin_: bytearray, node: int, prim: dict) -> dict:
    attrs = prim["attributes"]
    part = {"node": node, "p": np.asarray(R.read(doc, bin_, attrs["POSITION"]), dtype=float)}
    skin = doc["nodes"][node].get("skin")
    if skin is None or "JOINTS_0" not in attrs:
        return part
    sk = doc["skins"][skin]
    part["joints"] = np.asarray(sk["joints"], dtype=int)
    if "inverseBindMatrices" in sk:
        part["ibm"] = np.array([_mat(m) for m in R.read(doc, bin_, sk["inverseBindMatrices"])])
    else:
        part["ibm"] = np.repeat(np.eye(4)[None], len(sk["joints"]), axis=0)
    part["j"] = np.asarray(R.read(doc, bin_, attrs["JOINTS_0"]), dtype=int)
    part["w"] = np.asarray(R.read(doc, bin_, attrs["WEIGHTS_0"]), dtype=float)
    return part


def load(path: str) -> tuple[dict, np.ndarray, list[dict]]:
    try:
        doc, bin_ = IC.read_glb(pathlib.Path(path))
        world = np.array(R.worlds(doc), dtype=float)
        parts = [_part(doc, bin_, n, doc["meshes"][m]["primitives"][k]) for n, m, k in R.primitives(doc)]
    except (OSError, ValueError, IndexError, KeyError, struct.error) as exc:
        raise SystemExit(f"bind_gate: cannot read {path}: {exc!r}") from exc
    if not doc.get("skins") or not any("j" in p for p in parts):
        raise SystemExit(f"bind_gate: {path} has no skinned mesh")
    return doc, world, parts


def _flat(part: dict, world: np.ndarray) -> np.ndarray:
    """The unskinned mesh: positions through the mesh node only."""
    return (_homog(part["p"]) @ world[part["node"]].T)[:, :3]


def _per_influence(part: dict, world: np.ndarray) -> np.ndarray:
    """(n, 4, 3): each vertex through each of its 4 influence joints."""
    skin_m = world[part["joints"]] @ part["ibm"]
    return np.einsum("nkab,nb->nka", skin_m[part["j"]], _homog(part["p"]))[..., :3]


def pose(part: dict, world: np.ndarray, rest_world: np.ndarray) -> np.ndarray:
    """Vertex positions under `world`; a skinned mesh also follows its own node (the double transform)."""
    if "j" not in part:
        return _flat(part, world)
    total = part["w"].sum(axis=1, keepdims=True)
    v = (_per_influence(part, world) * part["w"][..., None]).sum(axis=1) / np.where(total > 0, total, 1.0)
    delta = world[part["node"]] @ np.linalg.inv(rest_world[part["node"]])
    return (_homog(v) @ delta.T)[:, :3]


def _rest(doc: dict, world: np.ndarray, parts: list[dict], tol: float) -> dict:
    worst, culprits, unweighted = 0.0, set(), 0
    for part in (p for p in parts if "j" in p):
        flat = _flat(part, world)
        worst = max(worst, float(np.linalg.norm(pose(part, world, world) - flat, axis=1).max(initial=0.0)))
        unweighted += int((part["w"].sum(axis=1) <= 0).sum())
        err = np.linalg.norm(_per_influence(part, world) - flat[:, None], axis=2)
        bad = (part["w"] > 0) & (err > tol)
        culprits |= {_name(doc, j) for j in part["joints"][part["j"][bad]]}
    fails = []
    if worst > tol:
        fails.append(f"rest skin vs unskinned {worst:.4f} > {tol:.4f}")
    if unweighted:
        fails.append(f"{unweighted} vertices with no weight")
    return {"max": round(worst, 6), "culprits": sorted(culprits), "fails": fails}


def _name(doc: dict, node: int) -> str:
    return doc["nodes"][int(node)].get("name", str(int(node)))


def _subtree(kids: list[list[int]], j: int) -> set[int]:
    out, stack = set(), [j]
    while stack:
        n = stack.pop()
        out.add(n)
        stack += kids[n]
    return out


def _turn(world: np.ndarray, j: int, sub: set[int]) -> np.ndarray:
    c, s = math.cos(math.radians(ANGLE_DEG)), math.sin(math.radians(ANGLE_DEG))
    rot = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float)
    delta = world[j] @ rot @ np.linalg.inv(world[j])
    out = world.copy()
    idx = sorted(sub)
    out[idx] = delta @ world[idx]
    return out


def _follows(part: dict, joints: set[int], nodes: set[int]) -> np.ndarray:
    """Vertices weighted on `joints` (skinned) or whole parts whose node is in `nodes` (rigid)."""
    if "j" not in part:
        return np.full(len(part["p"]), part["node"] in nodes)
    return (np.isin(part["joints"][part["j"]], list(joints)) & (part["w"] > 0)).any(axis=1)


def touching_pairs(flat: np.ndarray, eps: float) -> np.ndarray:
    """(m, 2) vertex pairs at the same rest position (each one paired with its group's first)."""
    _, inv = np.unique(np.round(flat / eps).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    first = np.r_[True, inv[order][1:] != inv[order][:-1]]
    lead = order[first][np.cumsum(first) - 1]
    return np.c_[lead[~first], order[~first]]


def _opening(v0: np.ndarray, v1: np.ndarray, pairs: np.ndarray, infl: np.ndarray) -> float:
    cross = pairs[infl[pairs[:, 0]] != infl[pairs[:, 1]]]
    gap = np.linalg.norm(v1[cross[:, 0]] - v1[cross[:, 1]], axis=1) - np.linalg.norm(
        v0[cross[:, 0]] - v0[cross[:, 1]], axis=1)
    return float(gap.max(initial=0.0))


def _joint(model: dict, j: int) -> dict:
    world, parts, kids, ext = model["world"], model["parts"], model["kids"], model["ext"]
    sub = _subtree(kids, j)
    posed = _turn(world, j, sub)
    v1 = np.vstack([pose(p, posed, world) for p in parts])
    infl = np.concatenate([_follows(p, sub, sub) for p in parts])
    own = np.concatenate([_follows(p, {j}, set(kids[j])) for p in parts])
    move = np.linalg.norm(v1 - model["v0"], axis=1)
    moved = move > MOVE_EPS * ext
    still = float(move[~infl].max(initial=0.0))
    seam = _opening(model["v0"], v1, model["pairs"], infl)
    fails = []
    if not own.any():
        fails.append("no vertex follows this joint")
    elif not moved.any():
        fails.append(f"turning {ANGLE_DEG:g} deg moves no vertex")
    if still > STILL_TOL * ext:
        fails.append(f"uninfluenced vertices moved {still:.4f}")
    if seam > SEAM_TOL * ext:
        fails.append(f"seam opened {seam:.4f}")
    return {"joint": _name(model["doc"], j), "node": j, "own": int(own.sum()), "influenced": int(infl.sum()),
            "moved_fraction": round(float(moved.mean()), 4), "still_max": round(still, 6),
            "seam_max": round(seam, 6), "fails": fails}


def _double(doc: dict, parts: list[dict], joints: set[int]) -> dict[int, str]:
    """{nearest joint ancestor: mesh name} of every skinned mesh node parented under a joint."""
    par, out = R.parents(doc), {}
    for part in (p for p in parts if "j" in p):
        n = par[part["node"]]
        while n >= 0 and n not in joints:
            n = par[n]
        if n >= 0:
            out[n] = _name(doc, part["node"])
    return out


def evaluate(doc: dict, world: np.ndarray, parts: list[dict]) -> dict:
    flat = np.vstack([_flat(p, world) for p in parts])
    ext = float((flat.max(axis=0) - flat.min(axis=0)).max()) or 1.0
    kids = [list(n.get("children", [])) for n in doc["nodes"]]
    joints = sorted({int(j) for s in doc["skins"] for j in s["joints"]})
    model = {"doc": doc, "world": world, "parts": parts, "kids": kids, "ext": ext,
             "v0": np.vstack([pose(p, world, world) for p in parts]), "pairs": touching_pairs(flat, TOUCH * ext)}
    rest = _rest(doc, world, parts, REST_TOL * ext)
    reports = [_joint(model, j) for j in joints]
    twice = _double(doc, parts, set(joints))
    for r in reports:
        if r["node"] in twice:
            r["fails"].append(f"skinned mesh {twice[r['node']]} also parented to it: moves twice")
    culprits = sorted({r["joint"] for r in reports if r["fails"]} | set(rest["culprits"] if rest["fails"] else []))
    status = "FAIL" if rest["fails"] or culprits else "PASS"
    return {"status": status, "extent": round(ext, 6), "rest": rest, "joints": reports, "culprits": culprits}


def _diagnostic_data(doc: dict, world: np.ndarray, parts: list[dict]) -> dict:
    """skel_gate's z-up input (glTF is y-up): mesh points + one bone per joint to its first child joint."""
    def z_up(p):
        return [float(p[0]), float(-p[2]), float(p[1])]

    joints = {int(j) for s in doc["skins"] for j in s["joints"]}
    bones = []
    for j in sorted(joints):
        child = next((c for c in doc["nodes"][j].get("children", []) if c in joints), j)
        bones.append({"name": _name(doc, j), "head": z_up(world[j][:3, 3]), "tail": z_up(world[child][:3, 3])})
    mesh = [z_up(p) for p in np.vstack([_flat(p, world) for p in parts])]
    return {"mesh": mesh, "bones": bones}


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    glb, out_json, out_png = sys.argv[1:4]
    doc, world, parts = load(glb)
    report = {"glb": glb, **evaluate(doc, world, parts)}
    pathlib.Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("GATE", report["status"])
    for msg in report["rest"]["fails"]:
        print("  - rest:", msg, report["rest"]["culprits"])
    for r in report["joints"]:
        for msg in r["fails"]:
            print(f"  - {r['joint']}: {msg}")
    SG.render_diagnostic(_diagnostic_data(doc, world, parts), report["status"], out_png)
    print("JSON", out_json)
    print("PNG", out_png)
    sys.exit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
