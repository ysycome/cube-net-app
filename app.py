
import streamlit as st
import plotly.graph_objects as go
import numpy as np
from collections import deque

import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="정육면체 전개도 탐구 (6수03-04)",
    page_icon="📦",
    layout="wide",
)

CANDIDATE_NETS = {
    "net_1": {
        "name": "후보 1 (1-4-1 십자형)",
        "cells": [(1, 0), (1, 1), (1, 2), (1, 3), (0, 1), (2, 1)],
        "is_valid": True,
        "reason": "가운데 4칸이 옆면, 위·아래 1칸씩이 밑면이 되어 겹치지 않습니다.",
    },
    "net_2": {
        "name": "후보 2 (계단형)",
        "cells": [(2, 0), (2, 1), (1, 1), (1, 2), (0, 2), (0, 3)],
        "is_valid": True,
        "reason": "계단 모양이지만 접으면 6면이 서로 다른 위치에 자리 잡아 정육면체가 됩니다.",
    },
    "net_3": {
        "name": "후보 3 (한쪽 몰림형)",
        "cells": [(1, 1), (1, 2), (0, 1), (0, 2), (2, 1), (2, 2)],
        "is_valid": False,
        "reason": "위·아래로 접을 때 같은 위치에 면이 겹쳐 정육면체가 되지 않습니다.",
    },
    "net_4": {
        "name": "후보 4 (2-3-1형)",
        "cells": [(0, 0), (0, 1), (1, 1), (1, 2), (1, 3), (2, 2)],
        "is_valid": True,
        "reason": "3칸 띠를 중심으로 면들이 겹치지 않게 감싸져 정육면체가 됩니다.",
    },
    "net_5": {
        "name": "후보 5 (일자 6칸)",
        "cells": [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (0, 2)],
        "is_valid": False,
        "reason": "한 줄에 5칸이 이어져 접는 과정에서 끝부분 면이 겹칩니다.",
    },
    "net_6": {
        "name": "후보 6 (ㄱ자 겹침형)",
        "cells": [(2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (1, 2)],
        "is_valid": False,
        "reason": "양쪽 끝이 위로 올라오면서 서로 겹칩니다.",
    },
}

FACE_COLORS = ["#4A90E2", "#50C878", "#F5A623", "#9B59B6", "#1ABC9C", "#E67E22"]


def _rot_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    norm = np.linalg.norm(axis)
    if norm == 0:
        return np.eye(3)
    axis = axis / norm
    x, y, z = axis
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=float,
    )


def _cell_corners_3d(r: int, c: int, center_r: float, center_c: float) -> np.ndarray:
    x0 = c - center_c
    y0 = center_r - r
    return np.array(
        [
            [x0, y0, 0.0],
            [x0 + 1.0, y0, 0.0],
            [x0 + 1.0, y0 + 1.0, 0.0],
            [x0, y0 + 1.0, 0.0],
        ],
        dtype=float,
    )


def fold_net_upward(cells: list[tuple[int, int]], fold_ratio: float):
    """BFS 스패닝 트리로 각 면을 위쪽(+Z) 방향으로 접고 겹침을 판별합니다."""
    cell_set = list(dict.fromkeys(cells))
    n = len(cell_set)
    if n == 0:
        return [], []

    rs = [p[0] for p in cell_set]
    cs = [p[1] for p in cell_set]
    center_r = (min(rs) + max(rs) + 1) / 2.0
    center_c = (min(cs) + max(cs) + 1) / 2.0

    root_idx = min(
        range(n),
        key=lambda i: (cell_set[i][0] - center_r) ** 2 + (cell_set[i][1] - center_c) ** 2,
    )

    pos_to_idx = {cell_set[i]: i for i in range(n)}
    adj = {i: [] for i in range(n)}
    for i, (r, c) in enumerate(cell_set):
        for dr, dc in [(-1, 0), (1, 0), (0, 1), (0, -1)]:
            j = pos_to_idx.get((r + dr, c + dc))
            if j is not None:
                adj[i].append(j)

    parent = {root_idx: None}
    order = [root_idx]
    for u in order:
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                order.append(v)

    subtree = {i: [i] for i in range(n)}
    for u in reversed(order):
        p = parent[u]
        if p is not None:
            subtree[p].extend(subtree[u])

    corners = {i: _cell_corners_3d(r, c, center_r, center_c) for i, (r, c) in enumerate(cell_set)}
    angle = fold_ratio * (np.pi / 2.0)

    for u in order[1:]:
        p = parent[u]
        r_p, c_p = cell_set[p]
        r_u, c_u = cell_set[u]
        p_pts = corners[p]

        if r_u < r_p:
            pivot = p_pts[np.isclose(p_pts[:, 1], np.max(p_pts[:, 1]))][0]
            axis, theta = np.array([1.0, 0.0, 0.0]), angle
        elif r_u > r_p:
            pivot = p_pts[np.isclose(p_pts[:, 1], np.min(p_pts[:, 1]))][0]
            axis, theta = np.array([1.0, 0.0, 0.0]), -angle
        elif c_u > c_p:
            pivot = p_pts[np.isclose(p_pts[:, 0], np.max(p_pts[:, 0]))][0]
            axis, theta = np.array([0.0, 1.0, 0.0]), -angle
        else:
            pivot = p_pts[np.isclose(p_pts[:, 0], np.min(p_pts[:, 0]))][0]
            axis, theta = np.array([0.0, 1.0, 0.0]), angle

        R = _rot_matrix(axis, theta)
        for node in subtree[u]:
            corners[node] = (corners[node] - pivot) @ R.T + pivot

    centers = [corners[i].mean(axis=0) for i in range(n)]
    normals = []
    for i in range(n):
        nm = np.cross(corners[i][1] - corners[i][0], corners[i][3] - corners[i][0])
        norm = np.linalg.norm(nm)
        normals.append(nm / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0]))

    overlap_flags = [False] * n
    if fold_ratio > 0.2:
        for i in range(n):
            for j in range(i + 1, n):
                if (
                    np.linalg.norm(centers[i] - centers[j]) < 0.35
                    and abs(np.dot(normals[i], normals[j])) > 0.85
                ):
                    overlap_flags[i] = overlap_flags[j] = True

    return [corners[i] for i in range(n)], overlap_flags


def build_fig(faces_pts, overlap_flags, title: str):
    fig = go.Figure()
    for idx, pts in enumerate(faces_pts):
        is_ov = overlap_flags[idx]
        color = "#FF2E2E" if is_ov else FACE_COLORS[idx % len(FACE_COLORS)]
        x, y, z = pts[:, 0].tolist(), pts[:, 1].tolist(), pts[:, 2].tolist()

        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                color=color,
                opacity=0.95 if is_ov else 0.85,
                flatshading=True,
                name=f"면 {idx + 1}" + (" (겹침)" if is_ov else ""),
                showscale=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=x + [x[0]],
                y=y + [y[0]],
                z=z + [z[0]],
                mode="lines",
                line=dict(color="#7F0000" if is_ov else "#1E293B", width=8 if is_ov else 4),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        height=560,
        margin=dict(l=10, r=10, t=45, b=10),
        scene=dict(
            xaxis=dict(visible=False, range=[-3.8, 3.8], fixedrange=True),
            yaxis=dict(visible=False, range=[-3.8, 3.8], fixedrange=True),
            zaxis=dict(visible=False, range=[-1.2, 4.4], fixedrange=True),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.45, y=-1.55, z=1.15)),
            dragmode="orbit",
        ),
    )
    return fig


def render_grid_preview(cells):
    grid = [["⬜" for _ in range(5)] for _ in range(5)]
    for r, c in cells:
        if 0 <= r < 5 and 0 <= c < 5:
            grid[r][c] = "🟦"
    st.markdown("\n".join(" ".join(row) for row in grid))


st.title("📦 5학년 수학 [6수03-04] 정육면체 전개도 접기 탐구")
mode = st.radio("활동 선택", ["전개도 찾기", "전개도 만들기"], horizontal=True)

if mode == "전개도 찾기":
    st.subheader("① 전개도와 전개도가 아닌 것 살펴보기 (6개)")
    keys = list(CANDIDATE_NETS.keys())
    cols = st.columns(3)
    picks = {}
    for idx, key in enumerate(keys):
        info = CANDIDATE_NETS[key]
        with cols[idx % 3]:
            st.markdown(f"**{info['name']}**")
            render_grid_preview(info["cells"])
            picks[key] = st.radio(
                "정육면체가 될까요?",
                ["미선택", "된다 (O)", "안 된다 (X)"],
                key=f"pick_{key}",
                horizontal=True,
            )

    st.subheader("② 판별 및 채점")
    if st.button("채점하기", type="primary"):
        score = 0
        for key, info in CANDIDATE_NETS.items():
            p = picks[key]
            if p == "미선택":
                st.warning(f"{info['name']}: 미선택")
            elif (p == "된다 (O)") == info["is_valid"]:
                score += 1
                st.success(f"{info['name']}: 정답 — {info['reason']}")
            else:
                st.error(f"{info['name']}: 오답 — {info['reason']}")
        st.info(f"점수: {score} / {len(CANDIDATE_NETS)}")

    st.subheader("③ 슬라이더로 위쪽 접기 관찰")
    selected_key = st.selectbox("후보 선택", keys, format_func=lambda k: CANDIDATE_NETS[k]["name"])
    fold_deg = st.slider("접는 각도 (0° 펼침 → 90° 완성)", 0, 90, 0, 1)

    faces_pts, overlap_flags = fold_net_upward(CANDIDATE_NETS[selected_key]["cells"], fold_deg / 90.0)
    if any(overlap_flags):
        st.error("⚠️ 빨간색으로 표시된 면끼리 겹칩니다!")
    elif fold_deg == 90 and CANDIDATE_NETS[selected_key]["is_valid"]:
        st.success("✅ 겹침 없이 정육면체가 완성되었습니다!")

    st.plotly_chart(
        build_fig(faces_pts, overlap_flags, f"{CANDIDATE_NETS[selected_key]['name']} ({fold_deg}°)"),
        use_container_width=True,
        config={"scrollZoom": False, "displayModeBar": False},
    )

else:
    if "custom_cells" not in st.session_state:
        st.session_state.custom_cells = [(2, 1), (2, 2), (2, 3), (2, 4), (1, 2), (3, 2)]
    if "make_fold_deg" not in st.session_state:
        st.session_state.make_fold_deg = 0

    st.subheader("① 5×5 모눈에서 6칸 선택")
    st.caption(f"선택한 칸: {len(st.session_state.custom_cells)} / 6")

    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("초기화"):
        st.session_state.custom_cells = []
        st.session_state.make_fold_deg = 0
        st.rerun()
    if c2.button("접어보기", type="primary", disabled=len(st.session_state.custom_cells) != 6):
        st.session_state.make_fold_deg = 90

    for r in range(5):
        row_cols = st.columns(5)
        for c in range(5):
            coord = (r, c)
            selected = coord in st.session_state.custom_cells
            if row_cols[c].button("■" if selected else "□", key=f"cell_{r}_{c}", use_container_width=True):
                if selected:
                    st.session_state.custom_cells.remove(coord)
                elif len(st.session_state.custom_cells) < 6:
                    st.session_state.custom_cells.append(coord)
                st.session_state.make_fold_deg = 0
                st.rerun()

    st.subheader("② 3D 접기 및 겹침 확인")
    cells = st.session_state.custom_cells
    if len(cells) < 6:
        st.info("6칸을 모두 선택한 뒤 [접어보기]를 누르세요.")
    else:
        fold_deg = st.slider("접는 각도 확인", 0, 90, key="make_fold_deg")
        faces_pts, overlap_flags = fold_net_upward(cells, fold_deg / 90.0)
        if any(overlap_flags):
            st.error("⚠️ 빨간색 면이 서로 겹칩니다!")
        elif fold_deg == 90:
            st.success("✅ 겹침 없이 정육면체로 접혔습니다!")
        st.plotly_chart(
            build_fig(faces_pts, overlap_flags, f"내 전개도 ({fold_deg}°)"),
            use_container_width=True,
            config={"scrollZoom": False, "displayModeBar": False},
        )
