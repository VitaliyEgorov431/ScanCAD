"""Paired CPU experiments: assemble existing edges at seeds, then trace short arms."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from cp22_centerlines import paths
from skeleton_ab import (
    COS,
    ROOT,
    agrees,
    covered_reference,
    cross,
    evidence,
    geometry,
    graph_nodes,
    norm,
    pixels,
    sample,
    save,
    unit,
)
from skeleton_local_hough import (
    Fragment,
    branch_centers,
    incidence,
    integrate,
    parallel_coverage,
    read,
    verify_export,
)
from skeleton_multi_contact import apply_edits, compare, nearest_compatible, score

OUT = ROOT / "seed-trace"


@dataclass(frozen=True)
class Join:
    seed: int
    point: tuple
    tips: tuple
    trunk: int | None
    movement: float
    offset: float


def through_lines(center, arms, geom):
    a, u, length = geom
    t = np.sum((center - a) * u, axis=1)
    dots = arms @ u.T
    return np.flatnonzero(
        (np.abs(cross(center - a, u)) <= 3)
        & (t >= 5)
        & (length - t >= 5)
        & (dots.min(axis=0) <= -COS)
        & (dots.max(axis=0) >= COS)
    )


def is_t(rays):
    # graph_nodes uses the same opposing-ray threshold; also exclude shallow side arms.
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        if rays[i] @ rays[j] < -COS and abs(cross(rays[i], rays[k])) > 0.5:
            return True
    return False


def assemble(lines, sk, centers, inkdist):
    geom = geometry(lines)
    starts, axes, lengths = geom
    tips_tree = cKDTree(lines.reshape(-1, 2))
    occupied = defaultdict(set)
    for i, segment in enumerate(lines):
        for tip, point in enumerate(segment):
            occupied[tuple(point)].add((i, tip))
    options = []

    def at_target(hit, nearby):
        # Source joins stay fixed, including the direction at a joined far end.
        eligible = []
        for i, k in nearby:
            p, far = lines[i, k], lines[i, 1 - k]
            old, new = unit(far - p), unit(far - hit)
            step = float(norm(hit - p))
            if step > 5 or norm(far - hit) < 8 or new @ old < COS:
                continue
            if step and len(occupied[tuple(p)]) > 1:
                continue
            if len(occupied[tuple(far)]) > 1 and norm(old - new) > 1e-8:
                continue
            if np.max(pixels(inkdist, sample(p, hit))) <= 1:
                eligible.append(((i, k), new, step))
        return eligible

    for sid, center in enumerate(centers):
        arms = evidence(sk, center)
        if len(arms) != 3:
            continue
        nearby = [divmod(int(k), 2) for k in tips_tree.query_ball_point(center, 8)]
        if not nearby:
            continue
        # The three-end case can reuse an existing exact vertex or the skeleton center.
        targets = {tuple(center)}
        targets.update(
            tuple(lines[i, k]) for i, k in nearby if norm(lines[i, k] - center) <= 3
        )
        trials = [(p, None) for p in sorted(targets)]
        for j in through_lines(center, arms, geom):
            u = axes[j]
            positions = {float((center - starts[j]) @ u)}
            for i, k in nearby:
                den = cross(u, axes[i])
                if abs(den) > 0.5:
                    positions.add(float(cross(lines[i, k] - starts[j], axes[i]) / den))
            for t in sorted(positions):
                if min(t, lengths[j] - t) >= 8:
                    trials.append((tuple(starts[j] + t * u), int(j)))
        for point, trunk in trials:
            hit = np.array(point)
            offset = float(norm(hit - center))
            if (
                offset > 3
                or np.any(hit < 10)
                or np.any(hit >= np.array(sk.shape[::-1]) - 10)
            ):
                continue
            at_hit = evidence(sk, hit)
            if len(at_hit) != 3:
                continue
            eligible = at_target(hit, nearby)
            if trunk is None:
                slots = [[e for e in eligible if e[1] @ ray >= COS] for ray in arms]
                assignments = product(*slots)
            else:
                assignments = ((e,) for e in eligible if e[0][0] != trunk)
            for group in assignments:
                tips = tuple(sorted(e[0] for e in group))
                if len({i for i, k in tips}) != len(tips) or occupied.get(
                    point, set()
                ) - set(tips):
                    continue
                rays = [e[1] for e in group]
                if trunk is not None:
                    rays.extend([axes[trunk], -axes[trunk]])
                rays = np.array(rays)
                if is_t(rays) and agrees(rays, arms) and agrees(rays, at_hit):
                    options.append(
                        Join(sid, point, tips, trunk, sum(e[2] for e in group), offset)
                    )

    selected, seeds, stems, trunks = [], set(), set(), set()
    existing_centers = [p for p, _ in graph_nodes(lines)]
    for edit in sorted(
        options,
        key=lambda e: (
            e.movement,
            e.offset,
            e.seed,
            e.tips,
            -1 if e.trunk is None else e.trunk,
            e.point,
        ),
    ):
        touched = {i for i, k in edit.tips}
        if edit.seed in seeds or touched & (stems | trunks) or edit.trunk in stems:
            continue
        if any(norm(np.subtract(edit.point, p)) <= 2 for p in existing_centers):
            continue
        selected.append(edit)
        seeds.add(edit.seed)
        stems.update(touched)
        if edit.trunk is not None:
            trunks.add(edit.trunk)
        existing_centers.append(np.array(edit.point))
    moved = lines.copy()
    cuts = []
    for e in selected:
        for i, k in e.tips:
            moved[i, k] = e.point
        if e.trunk is not None:
            i, k = e.tips[0]
            cuts.append((0, i, k, e.trunk, e.point, True))
    vector, _ = apply_edits(moved, cuts)
    return vector, selected, len(options)


def local_component(sk, center):
    """Skeleton pixel coordinates reachable from the seed inside a radius of 4 px."""
    origin = np.rint(center).astype(int) - 4
    x, y = origin
    yy, xx = np.indices((9, 9))
    xy = np.stack((xx + x, yy + y), axis=-1)
    radii = norm(xy - center)
    labels, _ = label(sk[y : y + 9, x : x + 9] & (radii <= 4), np.ones((3, 3)))
    nearest = np.where((labels > 0) & (radii <= 3), radii, np.inf)
    if not np.isfinite(nearest).any():
        return set()
    index = np.unravel_index(nearest.argmin(), nearest.shape)
    return set(map(tuple, xy[labels == labels[index]]))


def tip_degree(sk, tip):
    x, y = np.rint(tip).astype(int)
    if not (0 < x < sk.shape[1] - 1 and 0 < y < sk.shape[0] - 1):
        return 0
    return sum(
        int(sk[y + dy, x + dx]) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
    ) + sum(
        int(sk[y + dy, x + dx] and not sk[y + dy, x] and not sk[y, x + dx])
        for dy in (-1, 1)
        for dx in (-1, 1)
    )


def short_run(chain, sk):
    """Stop at a measured turn, a path end or a path junction; never cut to length."""
    if np.array_equal(chain[0], chain[-1]):
        return None
    arc = np.r_[0, np.cumsum(norm(np.diff(chain, axis=0)))]
    turn_points = []
    for i in np.flatnonzero((arc >= 4) & (arc <= 40) & (arc[-1] - arc >= 4)):
        lo = np.searchsorted(arc, arc[i] - 4, side="right") - 1
        hi = min(np.searchsorted(arc, arc[i] + 4), len(arc) - 1)
        cosine = unit(chain[i] - chain[lo]) @ unit(chain[hi] - chain[i])
        if cosine < np.cos(np.deg2rad(35)):
            turn_points.append((i, cosine))
        else:
            if len(turn_points) >= 2:
                break
            turn_points.clear()
    if len(turn_points) >= 2:
        end = min(turn_points, key=lambda item: item[1])[0]
        return chain[: end + 1], "turn"
    if norm(chain[-1] - chain[0]) > 38 or arc[-1] > 44:
        return None
    degree = tip_degree(sk, chain[-1])
    if degree == 1 or degree >= 3:
        return chain, "endpoint" if degree == 1 else "junction"
    return None


def trace_short(lines, sk, centers, inkdist):
    geom = geometry(lines)
    starts, axes, lengths = geom
    chains = list(paths(sk))
    if not chains:
        return lines.copy(), [], 0, len(chains)
    tree = cKDTree(np.array([[c[0], c[-1]] for c in chains]).reshape(-1, 2))
    candidates = []
    for sid, center in enumerate(centers):
        arms = evidence(sk, center)
        if len(arms) != 3:
            continue
        trunks = through_lines(center, arms, geom)
        if not len(trunks):
            continue
        connected = local_component(sk, center)
        for entry in tree.query_ball_point(center, 3):
            path_id, reverse = divmod(int(entry), 2)
            chain = chains[path_id][::-1] if reverse else chains[path_id]
            if tuple(chain[0]) not in connected:
                continue
            run = short_run(chain, sk)
            if run is None:
                continue
            points, stop = run
            mid = points.mean(axis=0)
            _, _, vt = np.linalg.svd(points - mid, full_matrices=False)
            fit = vt[0]
            end = points[-1]
            for j in trunks:
                den = cross(axes[j], fit)
                if abs(den) <= 0.5:
                    continue
                t = cross(mid - starts[j], fit) / den
                if min(t, lengths[j] - t) < 8:
                    continue
                hit = starts[j] + t * axes[j]
                offset, size = float(norm(hit - center)), float(norm(end - hit))
                if offset > 3 or not 8 <= size < 35 or norm(hit - points[0]) > 3:
                    continue
                if np.any(hit < 10) or np.any(hit >= np.array(sk.shape[::-1]) - 10):
                    continue
                ray = unit(end - hit)
                along = np.clip((points - hit) @ ray, 0, size)
                if norm(points - hit - along[:, None] * ray).max() > 2:
                    continue
                directions = np.array([axes[j], -axes[j], ray])
                if not agrees(directions, arms) or not agrees(
                    directions, evidence(sk, hit)
                ):
                    continue
                samples = sample(hit, end)
                if (
                    pixels(inkdist, samples).max() > 1
                    or parallel_coverage(samples, ray, geom).any()
                ):
                    continue
                # The shared integrator uses raw_id only as a deterministic tiebreaker.
                candidates.append(
                    Fragment(
                        sid, int(j), path_id, tuple(hit), tuple(end), offset, size, stop
                    )
                )
    vector, accepted, _ = integrate(lines, candidates)
    return vector, accepted, len(candidates), len(chains)


def check_assembly(old, vector, edits):
    before, after = incidence(old), incidence(vector)
    for p, rays in before.items():
        if len(rays) < 2:
            continue
        remaining = after[p].copy()
        for ray in rays:
            idx = next(
                (i for i, r in enumerate(remaining) if norm(ray - r) < 1e-7), None
            )
            assert idx is not None, ("lost shared ray", p)
            remaining.pop(idx)
        if remaining:
            assert p in {e.point for e in edits} and len(after[p]) == 3
    new = {tuple(p) for p, _ in graph_nodes(vector)} - {
        tuple(p) for p, _ in graph_nodes(old)
    }
    assert new == {e.point for e in edits}


def write_trace(out, lines, sk, centers, inkdist):
    vector, short, local_options, chains = trace_short(lines, sk, centers, inkdist)
    save(out / "trace.json", vector.tolist())
    save(
        out / "short-arms.json",
        [
            {
                "seed_id": f.seed_id,
                "trunk": f.trunk,
                "path_id": f.raw_id,
                "start": f.start,
                "end": f.end,
                "length": f.length,
                "stop": f.stop,
            }
            for f in short
        ],
    )
    verify_export(lines, np.array(read(out / "trace.json")), short)
    return len(short), local_options, chains


def generate(sheet, meta):
    out = OUT / sheet
    out.mkdir(parents=True, exist_ok=True)
    png = ROOT / "pages" / meta["source"]
    assert sha256(png.read_bytes()).hexdigest() == meta["input_sha256"]
    gray = np.array(Image.open(png).convert("L"))
    sk = skeletonize(gray < 180)
    inkdist = cv2.distanceTransform((gray >= 180).astype("uint8"), cv2.DIST_L2, 5)
    centers = branch_centers(sk)
    base = np.array(read(ROOT / "multi-contact" / sheet / "B_preserve.json"))
    existing, edits, options = assemble(base, sk, centers, inkdist)
    save(out / "existing.json", existing.tolist())
    save(out / "existing-edits.json", [asdict(e) for e in edits])
    existing = np.array(read(out / "existing.json"))
    check_assembly(base, existing, edits)
    n_short, local_options, chains = write_trace(out, existing, sk, centers, inkdist)
    # Post-hoc isolation control, with the same tracer and the untouched baseline.
    direct = out / "standalone"
    direct.mkdir(exist_ok=True)
    write_trace(direct, base, sk, centers, inkdist)
    return {
        "centers": len(centers),
        "existing_trials": options,
        "joins": len(edits),
        "chains": chains,
        "trace_trials": local_options,
        "short_arms": n_short,
    }


def evaluate(sheet, counts, gallery):
    out = OUT / sheet
    gray = np.array(Image.open(ROOT / "pages" / (sheet + ".png")).convert("L"))
    refs = read(ROOT / sheet / "reference.json")
    truth = [(np.array(p), np.array(s)) for p, s in refs["junctions"]]
    doc = ezdxf.readfile(ROOT / "references" / (sheet + ".dxf"))
    cad = np.array(
        [
            [tuple(e.dxf.start)[:2], tuple(e.dxf.end)[:2]]
            for e in doc.modelspace().query("LINE")
        ]
    ) * [1, -1]
    cad_geometry = geometry(cad)
    base = np.array(read(ROOT / "multi-contact" / sheet / "B_preserve.json"))
    covered_base = covered_reference(cad, base)
    historical = read(ROOT / "local-hough" / "scores.json")[sheet]["gained"]
    past = set(historical)
    results = {}
    prev, prev_ids = base, None
    base_ids = set()
    for stage, file in (
        ("base", None),
        ("existing", "existing.json"),
        ("trace", "trace.json"),
    ):
        vec = np.array(read(out / file)) if file else base
        nodes, pairs, metrics = score(vec, truth, cad, gray, refs["gaps"], covered_base)
        ids = set(pairs.values())
        if prev_ids is None:
            base_ids = ids
            prev_ids = ids
        gained = ids - prev_ids
        metrics.update(
            gained=sorted(gained),
            lost=sorted(prev_ids - ids),
            new_beyond_hough=sorted(gained - past),
            lost_covered_from_previous=sorted(
                covered_reference(cad, prev) - covered_reference(cad, vec)
            ),
        )
        if stage != "base":
            changes = read(
                out / ("short-arms.json" if stage == "trace" else "existing-edits.json")
            )
            node_index = {tuple(p): i for i, (p, _) in enumerate(nodes)}
            details = []
            for k, change in enumerate(changes):
                point = np.array(change["start" if stage == "trace" else "point"])
                i = node_index[tuple(point)]
                distance, j = nearest_compatible(point, nodes[i][1], truth)
                row = dict(**change, reference_id=pairs.get(i), error_px=distance)
                if stage == "trace":
                    end = np.array(change["end"])
                    ray = unit(end - point)
                    row["cad_fraction"] = float(
                        parallel_coverage(sample(point, end), ray, cad_geometry).mean()
                    )
                    endpoint_errors = np.minimum(
                        np.maximum(norm(cad[:, 0] - point), norm(cad[:, 1] - end)),
                        np.maximum(norm(cad[:, 1] - point), norm(cad[:, 0] - end)),
                    )
                    # Sampling endpoints of tiny parallel offsets must not match an oblique line.
                    allows = np.abs(cad_geometry[1] @ ray) >= np.cos(np.deg2rad(10))
                    row["single_segment_both_ends"] = bool(
                        np.any(allows & (endpoint_errors <= 2))
                    )
                details.append(row)
                image = f"{stage}-{k}.png"
                compare(
                    gray, point, prev, vec, cad, None if j is None else truth[j][0]
                ).save(out / image)
                caption = "совпал" if i in pairs else "без совпадения"
                if distance is not None:
                    caption += f" · до ближайшего совместимого Т {distance:.2f} px"
                if stage == "trace":
                    tip_status = (
                        "оба конца совпали"
                        if row["single_segment_both_ends"]
                        else "оба конца не подтверждены"
                    )
                    caption += f" · длина {change['length']:.1f} px · {tip_status}"
                gallery.append(
                    (
                        stage,
                        i in pairs,
                        (
                            f"<figure id='{sheet}-{stage}-{k}'><img loading='lazy' "
                            f"alt='Растр, исходный и изменённый векторы и CAD в точке {point[0]:.1f}, {point[1]:.1f}' src='{sheet}/{image}'>"
                            f"<figcaption>{sheet} · ({point[0]:.1f}, {point[1]:.1f}) · {caption}"
                            "</figcaption></figure>"
                        ),
                    )
                )
            save(out / (stage + "-assessment.json"), details)
            if stage == "trace":
                metrics["cad90"] = sum(r["cad_fraction"] >= 0.9 for r in details)
                metrics["both_ends"] = sum(
                    r["single_segment_both_ends"] for r in details
                )
                metrics["matched_T_and_both_ends"] = sum(
                    r["reference_id"] is not None and r["single_segment_both_ends"]
                    for r in details
                )
                metrics["stops"] = dict(Counter(r["stop"] for r in details))
        results[stage] = metrics
        prev, prev_ids = vec, ids
    direct = out / "standalone"
    _, pairs, direct_metrics = score(
        np.array(read(direct / "trace.json")),
        truth,
        cad,
        gray,
        refs["gaps"],
        covered_base,
    )
    direct_ids = set(pairs.values())

    def spans(folder):
        return {
            (tuple(r["start"]), tuple(r["end"]))
            for r in read(folder / "short-arms.json")
        }

    direct_spans = spans(direct)
    staged_spans = spans(out)
    direct_metrics.update(
        gained=sorted(direct_ids - base_ids),
        lost=sorted(base_ids - direct_ids),
        new_beyond_hough=sorted(direct_ids - base_ids - past),
        selected=len(direct_spans),
        identical_to_staged=len(direct_spans & staged_spans),
    )
    save(direct / "scores.json", direct_metrics)
    return {
        "counts": counts,
        "reference": len(truth),
        "gaps": len(refs["gaps"]),
        "stages": results,
    }


def main():
    sizes = read(ROOT / "sizes.json")
    counts = {
        Path(m["source"]).stem: generate(Path(m["source"]).stem, m)
        for m in sizes.values()
    }
    gallery = []
    result = {s: evaluate(s, c, gallery) for s, c in counts.items()}
    save(OUT / "scores.json", result)
    parts = [
        "<!doctype html><meta charset=utf-8><title>Т-стыки по развилкам</title>",
        (
            "<style>body{font:16px system-ui;max-width:780px;margin:2em auto}img{max-width:100%}"
            "figure{margin:2em 0}</style><h1>Проверка новых Т-стыков</h1>"
        ),
        (
            "<p>Слева направо — растр, контроль текущей стадии, её экспорт и прямые CAD. "
            "Красный кружок отмечает контакт, на CAD — ближайший совместимый эталонный Т.</p>"
        ),
    ]
    for stage, title in (
        ("existing", "Существующие рёбра"),
        ("trace", "Короткие ветви"),
    ):
        for ok, category in ((False, "вне допуска"), (True, "совпали")):
            rows = [
                html for tag, matched, html in gallery if tag == stage and matched == ok
            ]
            parts.extend([f"<h2>{title} — {category} ({len(rows)})</h2>", *rows])
    (OUT / "review.html").write_text("\n".join(parts), encoding="utf-8")
    for sheet, r in result.items():
        print(
            sheet,
            r["counts"],
            [(k, s["matched"], s["unmatched"]) for k, s in r["stages"].items()],
        )


if __name__ == "__main__":
    main()
