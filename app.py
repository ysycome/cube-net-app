@st.cache_data
def get_fixed_scene_bounds(cells_tuple):
    cells = list(cells_tuple)
    local_vertices = [
        [-0.5, -0.5, 0],
        [0.5, -0.5, 0],
        [0.5, 0.5, 0],
        [-0.5, 0.5, 0]
    ]

    pts_list = []
    for p in (0.0, 0.5, 1.0):
        transforms = get_transforms(cells, p)
        if transforms is None:
            continue
        for cell in cells:
            if cell not in transforms:
                continue
            R, center = transforms[cell]
            vertices = np.array([
                center + R @ np.array(v)
                for v in local_vertices
            ])
            vertices[:, 0] *= -1
            pts_list.append(vertices)

    if not pts_list:
        half_range = 2.4
        return (
            [-half_range, half_range],
            [-half_range, half_range],
            [-half_range, half_range]
        )

    pts = np.vstack(pts_list)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    scene_center = (mins + maxs) / 2

    # x, y, z 중 최대 폭을 기준으로 하되 과도한 패딩 제거
    span = max(float(np.max(maxs - mins)), 1.0)
    half_range = span / 2 + 0.12

    return (
        [float(scene_center[0] - half_range), float(scene_center[0] + half_range)],
        [float(scene_center[1] - half_range), float(scene_center[1] + half_range)],
        [float(scene_center[2] - half_range), float(scene_center[2] + half_range)]
    )
