"""Known planar shapes in metres. Shift the crossbar, leaving the stem fixed."""
import numpy as np


def bar_x(shape):
    return {"T": 0., "L": .06}[shape]


def surface(shape):
    x = bar_x(shape)
    vertices = np.array([[-.02,-.08,.02],[.02,-.08,.02],[.02,.04,.02],[-.02,.04,.02],
                         [x+.08,.04,.02],[x+.08,.08,.02],[x-.08,.08,.02],[x-.08,.04,.02]])
    faces = [[0,1,2],[0,2,3],[3,2,6],[2,5,6],[2,4,5]]
    if shape == "T":
        faces.append([7,3,6])
    return vertices, faces
