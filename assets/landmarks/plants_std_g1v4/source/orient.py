"""各小枝を底辺中央の回りに剛体回転させて、根元位置と面積を維持する。"""
import numpy as np


def orient_leaves(points, species):
    """頂点配列 (葉数,3,3) に対し、底辺の2頂点・先端の順序で返す。"""
    anchor = points[:, :2].mean(axis=1)
    cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normal = cross / np.linalg.norm(cross, axis=1)[:, None]
    # 面の法線のXY方向を残し、仰角だけを変えるため、枝が伸びる方角を維持できる。
    down = np.where(normal[:, 2:3] < 0, normal, -normal)
    incline = np.arccos(np.clip(-down[:, 2], 0, 1))
    z = anchor[:, 2]
    if species == 'hinoki':
        # 視点高に近い下垂枝は立て、少し上の段で小枝の下面を見せる。
        scale = np.interp(z, [6., 9., 12.], [.12, .27, .85])
        angle = np.where(z < 5., np.deg2rad(76.) + incline * .20, incline * scale)
    else:
        scale = np.interp(z, [7., 10., 14.], [.39, .49, .95])
        angle = incline * scale
    # 回転軸は面と水平面の交線と平行。法線が真下の場合の回転は零。
    axis = np.column_stack([down[:, 1], -down[:, 0], np.zeros(len(points))])
    axis /= np.maximum(np.linalg.norm(axis, axis=1), 1e-12)[:, None]
    axis = axis[:, None, :]
    delta = points - anchor[:, None, :]
    diff = angle - incline
    cosine = np.cos(diff)[:, None, None]
    sine = np.sin(diff)[:, None, None]
    return anchor[:, None, :] + delta * cosine + np.cross(axis, delta) * sine + axis * (axis * delta).sum(axis=2, keepdims=True) * (1 - cosine)
