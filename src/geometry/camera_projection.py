import numpy as np


fx = 800
fy = 800


cx = 320 #image height /2
cy = 240 #image height /2


k = np.array([[fx,0,cx],
             [0,fy,cy],
             [0,0,1]],dtype=np.float64)

print(f"calibration matrix: {k}")


world_coordinates = np.array([
    [2, 1, 5],
    [2, 1, 10],
    [4, 2, 10],
    [-1, 1, 5],
    [0, 0, 5]
], dtype=np.float64)


for points in  world_coordinates:
    points_homogenous = np.append(points,1) #make it to homogenous coordinates -> useful when it comes to extrinsic params

    projection  = k@points

    u = projection[0]/projection[2]
    v = projection[1]/projection[2]

    print(f"World points: {points} => image coordinates: ({u:.2f}, {v:.2f})")