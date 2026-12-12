"""Run one flying lap per map, in maps.csv order. Pass a folder ID to select a track."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import numpy as np
from raceline.params import load_params
from raceline.track import Track
from sim.closed_loop import run_laps


def main():
    with (HERE / 'maps.csv').open() as f:
        rows = list(csv.DictReader(f))
    if sys.argv[1:]:
        rows = [r for r in rows if r['id'] in sys.argv[1:]]
        if set(sys.argv[1:]) - {r['id'] for r in rows}:
            sys.exit('Unknown track ID. Use folder names from maps.csv.')
    failed = False
    for row in rows:
        path = HERE / row['map_path']
        track = Track.from_csv(path.parent / 'centerline.csv')
        line = np.genfromtxt(path.parent / 'mintime_waypoints.csv', delimiter=',', names=True)
        result = run_laps(track, np.column_stack((line['x'], line['y'])), line['v'],
                          load_params(), laps=1, seed=0, collision_map=str(path.with_suffix('.yaml')))
        ok = result['laps_completed'] == 1 and not result['crashed']
        failed |= not ok
        print(path.stem, 'PASS' if ok else 'FAIL', round(result['mean_lap'], 3), flush=True)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
