# Ordered simulation maps

From the project root, run these commands in a Python environment with NumPy, SciPy, PyYAML and OpenCV.

```sh
python3 tracks/simulation/run.py
python3 tracks/simulation/run.py 07_siebel2
```

The first command tests all 34 maps. The second tests only Siebel2. Each test starts on the minimum-time line and checks one flying lap with map collisions enabled. A failure returns a nonzero exit code after the batch.

Folder numbers indicate run order. The original grid ID follows the prefix. The source set skips grid_18. Each preset's standard and SLAM-style maps share its centerline and waypoints.

For f1tenth_gym_ros, resolve maps.csv's map_path relative to this directory and use the absolute path without an extension. Use map_img_ext, sx, sy and stheta from the same row. These are suggested ROS poses based on the project README. The local runner computes its own pose from the waypoints.
