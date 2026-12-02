
import numpy as np
import matplotlib.pyplot as plt

fx = 800
fy = 800
cx = 320
cy = 240

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=float)

points = np.array([
    [2, 1, 2],
    [2, 1, 4],
    [2, 1, 5],
    [2, 1, 10],
    [2, 1, 20]
])

pixels = []

for point in points:

    projected = K @ point

    u = projected[0] / projected[2]
    v = projected[1] / projected[2]

    pixels.append([u, v])

pixels = np.array(pixels)

plt.figure(figsize=(8, 6))

plt.scatter(
    pixels[:, 0],
    pixels[:, 1],
    marker="o"
)

for i, point in enumerate(points):

    plt.annotate(
        f"Z={point[2]}",
        (pixels[i, 0], pixels[i, 1])
    )

plt.scatter(cx, cy, marker="x", label="Principal point")

plt.xlim(0, 1200)
plt.ylim(700, 0)

plt.xlabel("Image X (pixels)")
plt.ylabel("Image Y (pixels)")

plt.title("Perspective Projection at Different Depths")

plt.legend()
plt.grid(True)

plt.savefig(
    "outputs/day15_projection.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
