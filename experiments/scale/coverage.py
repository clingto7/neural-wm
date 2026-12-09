"""Count inferred collision steps available to the actual training sampler and graph."""
import argparse
import csv
import json
from pathlib import Path

from experiments.dynamics.physics import graph
from experiments.dynamics.scene import load_scene
from experiments.scale.fit import HERE, selected_frames


def measure(scene, row):
    chosen = set(selected_frames(scene, row))
    pairs_by_frame = {}
    for event in row['events']:
        frame = event['frame']
        if frame in chosen:
            pairs_by_frame.setdefault(frame, set()).add(tuple(event['pair']))
    covered = 0
    for frame, pairs in pairs_by_frame.items():
        edges = graph(scene.bodies, scene.state(frame), scene.margin, scene.gravity)
        active = set(zip(edges.owner[edges.i], edges.owner[edges.j]))
        covered += len(active & pairs)
    sampled = sum(map(len, pairs_by_frame.values()))
    return dict(sampled_frames=len(chosen), inferred_pair_steps=len(row['events']),
                sampled_pair_steps=sampled, sampled_pair_steps_with_target_edge=covered,
                scenes_with_inferred_pair=int(bool(row['events'])),
                scenes_with_sampled_pair=int(sampled > 0),
                scenes_with_sampled_target_edge=int(covered > 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='Full official cohort manifest.json')
    parser.add_argument('--output', type=Path, default=HERE / 'results/train_coverage.csv')
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    rows = sorted((r for r in data['scenes'] if r['split'] == 'train'), key=lambda r: r['row'])
    if [r['row'] for r in rows] != list(range(960)):
        raise ValueError('need all 960 distinct official training offsets')
    count = json.loads((HERE / 'config.json').read_text())['count']
    totals = {}
    summaries = []
    for i, row in enumerate(rows, 1):
        scene = load_scene(args.manifest.parent / row['path'], count)
        for key, value in measure(scene, row).items():
            totals[key] = totals.get(key, 0) + value
        if i in (6, 64, 960):
            summaries.append(dict(train_scenes=i, centers_per_body=count, **totals))
    with args.output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == '__main__':
    main()
