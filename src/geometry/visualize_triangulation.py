
import open3d as o3d
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

point_path = ROOT / "outputs/day21/colored_cloud.ply"

pcd = o3d.io.read_point_cloud(str(point_path))

print(pcd)
print("Number of points:", len(pcd.points))

o3d.visualization.draw_geometries(
    [pcd],
    window_name="Day 21 - Triangulated 3D Points"
)
