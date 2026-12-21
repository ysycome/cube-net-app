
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

# ---------------------------------------------------------------------------
# 1. 전개도 데이터 (좌표는 (row, col) 기준, row 아래쪽이 +y가 되도록 변환)
# ---------------------------------------------------------------------------
CANDIDATE_NETS = {
    "net_1": {
        "name": "전개도 A (1-4-1 십자형)",
        "cells": [(1, 0), (1, 1), (1, 2), (1, 3), (0, 1), (2, 1)],
        "is_valid": True,
        "reason": "가운데 4칸이 옆면을 이루고 위·아래 1칸씩이 밑면이 되어 겹치지 않습니다.",
    },
    "net_2": {
        "name": "전개도 B (계단형)",
        "cells": [(2, 0), (2, 1), (1, 1), (1, 2), (0, 2), (0, 3)],
        "is_valid": True,
        "reason": "계단 모양이지만 접으면 6면이 서로 다른 위치에 자리 잡아 정육면체가 됩니다.",
    },
    "net_3": {
        "name": "후보 C (한쪽 몰림형)",
        "cells": [(1, 1), (1, 2), (0, 1), (0, 2), (2, 1), (2, 2)],
        "is_valid": False,
        "reason": "위·아래로 접을 때 같은 면 위치(위·아래 뚜껑)에 면이 겹쳐 정육면체가 되지 않습니다.",
    },
    "net_4": {
        "name": "전개도 D (2-3-1형)",
        "cells": [(0, 0), (0, 1), (1, 1), (1, 2), (1, 3), (2, 2)],
        "is_valid": True,
        "reason": "3칸 띠를 중심으로 면들이 겹치지 않게 감싸져 정육면체가 됩니다.",
    },
    "net_5": {
        "name": "후보 E (일자 6칸)",
        "cells": [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (0, 2)],
        "is_valid": False,
        "reason": "한 줄에 5칸이 이어져 접는 과정에서 끝부분 면이 겹칩니다.",
    },
    "net_6": {
        "name": "후보 F (ㄱ자 겹침형)",
        "cells": [(2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (1, 2)],
        "is_valid": False,
        "reason": "양쪽 끝이 위로 말려 올라가면서 서로 충돌·겹침이 발생합니다.",
    },
}

FACE_COLORS = [
    "#4A90E2",
    "#50C878",
    "#F5A623",
    "#9B59B6",
    "#1ABC9C",
    "#E67E22",
]


# ---------------------------------------------------------------------------
# 2. BFS 스패닝 트리 + 위쪽(+Z) 접기 3D 변환 엔진
# ---------------------------------------------------------------------------
def _rot_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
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
    # 화면에서 위쪽이 +Y, 오른쪽이 +X가 되도록 r을 반전
    x0 = (c - center_c)
    y0 = (center_r - r)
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
    """
    cells: [(r, c), ...] (최대 6칸)
    fold_ratio: 0.0(펼침) ~ 1.0(90도 접힘)
    반환: (faces_pts, overlaps_mask, centers_3d)
    """
    cell_set = list(dict.fromkeys(cells))
    n = len(cell_set)
    if n == 0:
        return [], [], []

    rs = [p[0] for p in cell_set]
    cs = [p[1] for p in cell_set]
    center_r = (min(rs) + max(rs) + 1) / 2.0
    center_c = (min(cs) + max(cs) + 1) / 2.0

    # 루트: 중심에 가장 가까운 칸
    root_idx = min(
        range(n),
        key=lambda i: (cell_set[i][0] - center_r) ** 2 + (cell_set[i][1] - center_c) ** 2,
    )

    # 인접 그래프 구성
    pos_to_idx = {cell_set[i]: i for i in range(n)}
    adj = {i: [] for i in range(n)}
    dirs = [(-1, 0, "N"), (1, 0, "S"), (0, 1, "E"), (0, -1, "W")]
    for i, (r, c) in enumerate(cell_set):
        for dr, dc, dname in dirs:
            j = pos_to_idx.get((r + dr, c + dc))
            if j is not None:
                adj[i].append((j, dname))

    # BFS 트리 생성
    parent = {root_idx: None}
    edge_dir = {}
    queue = [root_idx]
    while queue:
        u = queue.pop(0)
        for v, dname in adj[u]:
            if v not in parent:
                parent[v] = u
                edge_dir[v] = dname
                queue.append(v)

    # 초기 꼭짓점
    corners = {i: _cell_corners_3d(r, c, center_r, center_c) for i, (r, c) in enumerate(cell_set)}
    angle = fold_ratio * (np.pi / 2.0)

    # 위쪽(+Z)으로 접히도록 힌지 축 및 회전 방향 설정
    # (r-1, c) = 위쪽 변(y 최대) -> -X축 기준 양의 회전이 +Z로 올라감
    # (r+1, c) = 아래쪽 변(y 최소) -> +X축 기준 양의 회전이 +Z로 올라감
    # (r, c+1) = 오른쪽 변(x 최대) -> +Y축 기준 양의 회전이 +Z로 올라감
    # (r, c-1) = 왼쪽 변(x 최소) -> -Y축 기준 양의 회전이 +Z로 올라감
    def apply_hinge(pts: np.ndarray, pivot: np.ndarray, axis: np.ndarray, theta: float) -> np.ndarray:
        R = _rot_matrix(axis, theta)
        return (pts - pivot) @ R.T + pivot

    # 위상 정렬(부모 -> 자식)
    order = []
    q = [root_idx]
    while q:
        u = q.pop(0)
        order.append(u)
        for v, _ in adj[u]:
            if parent.get(v) == u:
                q.append(v)

    # 각 노드의 서브트리 집합
    subtree = {i: [i] for i in range(n)}
    for u in reversed(order):
        p = parent[u]
        if p is not None:
            subtree[p].extend(subtree[u])

    for u in order:
        p = parent[u]
        if p is None:
            continue
        r_p, c_p = cell_set[p]
        r_u, c_u = cell_set[u]
        p_pts = corners[p]

        # 부모 면의 공유 변(pivot)과 회전축 계산
        if r_u < r_p:  # u가 p의 위쪽
            y_max = np.max(p_pts[:, 1])
            mask = np.isclose(p_pts[:, 1], y_max)
            pivot = p_pts[mask][0]
            axis = np.array([1.0, 0.0, 0.0])
            theta = angle
        elif r_u > r_p:  # u가 p의 아래쪽
            y_min = np.min(p_pts[:, 1])
            mask = np.isclose(p_pts[:, 1], y_min)
            pivot = p_pts[mask][0]
            axis = np.array([1.0, 0.0, 0.0])
            theta = -angle
        elif c_u > c_p:  # u가 p의 오른쪽
            x_max = np.max(p_pts[:, 0])
            mask = np.isclose(p_pts[:, 0], x_max)
            pivot = p_pts[mask][0]
            axis = np.array([0.0, 1.0, 0.0])
            theta = -angle
        else:  # u가 p의 왼쪽
            x_min = np.min(p_pts[:, 0])
            mask = np.isclose(p_pts[:, 0], x_min)
            pivot = p_pts[mask][0]
            axis = np.array([0.0, 1.0, 0.0])
            theta = angle

        for node in subtree[u]:
            corners[node] = apply_hinge(corners[node], pivot, axis, theta)

    # 겹침 판정: 중심점 거리와 법선 벡터가 거의 일치하는 면 쌍 탐지
    centers = [corners[i].mean(axis=0) for i in range(n)]
    normals = []
    for i in range(n):
        v1 = corners[i][1] - corners[i][0]
        v2 = corners[i][3] - corners[i][0]
        nm = np.cross(v1, v2)
        norm = np.linalg.norm(nm)
        normals.append(nm / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0]))

    overlap_flags = [False] * n
    if fold_ratio > 0.15:
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                align = abs(np.dot(normals[i], normals[j]))
                if dist < 0.35 and align > 0.85:
                    overlap_flags[i] = True
                    overlap_flags[j] = True

    return [corners[i] for i in range(n)], overlap_flags, centers


def build_plotly_figure(faces_pts, overlap_flags, title: str):
    fig = go.Figure()

    for idx, pts in enumerate(faces_pts):
        is_ov = overlap_flags[idx] if idx < len(overlap_flags) else False
        color = "#FF2E2E" if is_ov else FACE_COLORS[idx % len(FACE_COLORS)]
        opacity = 0.95 if is_ov else 0.86

        x = pts[:, 0].tolist()
        y = pts[:, 1].tolist()
        z = pts[:, 2].tolist()

        # 사각형 2개 삼각형 메시
        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                color=color,
                opacity=opacity,
                flatshading=True,
                name=f"면 {idx + 1}" + (" (겹침!)" if is_ov else ""),
                hoverinfo="name",
                showscale=False,
            )
        )

        # 테두리 선 (겹치는 면은 더 굵고 선명한 빨강)
        xl = x + [x[0]]
        yl = y + [y[0]]
        zl = z + [z[0]]
        fig.add_trace(
            go.Scatter3d(
                x=xl,
                y=yl,
                z=zl,
                mode="lines",
                line=dict(color="#7F0000" if is_ov else "#1E293B", width=8 if is_ov else 4),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # 줌/패닝을 막고 넉넉한 고정 카메라 시점 적용
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        height=520,
        margin=dict(l=10, r=10, t=45, b=10),
        scene=dict(
            xaxis=dict(visible=False, range=[-3.6, 3.6], fixedrange=True),
            yaxis=dict(visible=False, range=[-3.6, 3.6], fixedrange=True),
            zaxis=dict(visible=False, range=[-1.2, 4.2], fixedrange=True),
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


# ---------------------------------------------------------------------------
# 3. 메인 화면
# ---------------------------------------------------------------------------
st.title("📦 5학년 수학 [6수03-04] 정육면체 전개도 접기 탐구")

mode = st.radio(
    "활동 선택",
    ["전개도 찾기", "전개도 만들기"],
    horizontal=True,
)

# ---------------------------------------------------------------------------
# 모드 1: 전개도 찾기
# ---------------------------------------------------------------------------
if mode == "전개도 찾기":
    if "find_answers" not in st.session_state:
        st.session_state.find_answers = {}

    st.subheader("① 전개도와 전개도가 아닌 것 살펴보기 (6개)")
    cols = st.columns(3)
    keys = list(CANDIDATE_NETS.keys())
    for idx, key in enumerate(keys):
        info = CANDIDATE_NETS[key]
        with cols[idx % 3]:
            st.markdown(f"**{info['name']}**")
            render_grid_preview(info["cells"])
            pick = st.radio(
                "정육면체가 될까요?",
                ["미선택", "된다 (O)", "안 된다 (X)"],
                key=f"pick_{key}",
                horizontal=True,
            )
            if pick != "미선택":
                st.session_state.find_answers[key] = pick.startswith("된다")

    st.subheader("② 전개도가 되는 것과 되지 않는 것 판단하기")
    if st.button("채점하기", type="primary"):
        correct = 0
        for key, info in CANDIDATE_NETS.items():
            user_ans = st.session_state.find_answers.get(key)
            if user_ans is None:
                st.warning(f"{info['name']}: 아직 선택하지 않았어요.")
            elif user_ans == info["is_valid"]:
                correct += 1
                st.success(f"{info['name']}: 정답! — {info['reason']}")
            else:
                st.error(f"{info['name']}: 오답 — {info['reason']}")
        st.info(f"총점: {correct} / {len(CANDIDATE_NETS)}")

    st.subheader("③ 슬라이더로 위쪽 접기 과정 관찰하기")
    selected_key = st.selectbox(
        "접어 볼 후보 선택",
        keys,
        format_func=lambda k: CANDIDATE_NETS[k]["name"],
    )
    fold_deg = st.slider("접는 각도 (0° 펼침 → 90° 완성)", min_value=0, max_value=90, value=0, step=1)
    fold_ratio = fold_deg / 90.0

    cells = CANDIDATE_NETS[selected_key]["cells"]
    faces_pts, overlap_flags, _ = fold_net_upward(cells, fold_ratio)

    if any(overlap_flags):
        st.error("⚠️ 겹치는 면이 발견되었습니다! 빨간색으로 표시된 면끼리 부딪혀 정육면체가 되지 않습니다.")
    elif fold_deg == 90 and CANDIDATE_NETS[selected_key]["is_valid"]:
        st.success("✅ 겹치는 면 없이 정육면체가 완성되었습니다!")

    fig = build_plotly_figure(faces_pts, overlap_flags, f"{CANDIDATE_NETS[selected_key]['name']} ({fold_deg}°)")
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"scrollZoom": False, "displayModeBar": False},
    )

# ---------------------------------------------------------------------------
# 모드 2: 전개도 만들기
# ---------------------------------------------------------------------------
else:
    if "custom_cells" not in st.session_state:
        st.session_state.custom_cells = [(2, 1), (2, 2), (2, 3), (2, 4), (1, 2), (3, 2)]
    if "fold_anim_active" not in st.session_state:
        st.session_state.fold_anim_active = False

    st.subheader("① 5×5 모눈에서 정사각형 6칸을 눌러 전개도 만들기")
    st.caption(f"현재 선택한 칸 수: {len(st.session_state.custom_cells)} / 6")

    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])
    with btn_col1:
        if st.button("초기화"):
            st.session_state.custom_cells = []
            st.session_state.fold_anim_active = False
            st.rerun()
    with btn_col2:
        fold_clicked = st.button("접어보기", type="primary", disabled=len(st.session_state.custom_cells) != 6)
        if fold_clicked:
            st.session_state.fold_anim_active = True

    # 5x5 클릭 모눈
    for r in range(5):
        row_cols = st.columns(5)
        for c in range(5):
            coord = (r, c)
            selected = coord in st.session_state.custom_cells
            label = "■" if selected else "□"
            if row_cols[c].button(label, key=f"cell_{r}_{c}", use_container_width=True):
                if selected:
                    st.session_state.custom_cells.remove(coord)
                elif len(st.session_state.custom_cells) < 6:
                    st.session_state.custom_cells.append(coord)
                st.session_state.fold_anim_active = False
                st.rerun()

    st.subheader("② [접어보기] 3D 접기 및 겹침 확인")
    cells = st.session_state.custom_cells
    if len(cells) < 6:
        st.info("정사각형 6칸을 모두 선택하면 [접어보기]를 누를 수 있어요.")
    else:
        placeholder = st.empty()
        if st.session_state.fold_anim_active:
            steps = 16
            for s in range(steps + 1):
                ratio = s / steps
                faces_pts, overlap_flags, _ = fold_net_upward(cells, ratio)
                fig = build_plotly_figure(faces_pts, overlap_flags, f"내 전개도 접기 ({int(ratio * 90)}°)")
                placeholder.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"anim_{s}",
                    config={"scrollZoom": False, "displayModeBar": False},
                )
            faces_pts, overlap_flags, _ = fold_net_upward(cells, 1.0)
            if any(overlap_flags):
                st.error("⚠️ 빨간색 면이 서로 겹칩니다! 이 모양으로는 정육면체를 만들 수 없어요.")
            else:
                st.success("✅ 겹치는 면 없이 정육면체로 접혔습니다!")
        else:
            faces_pts, overlap_flags, _ = fold_net_upward(cells, 0.0)
            fig = build_plotly_figure(faces_pts, overlap_flags, "내 전개도 (0° 펼침)")
            placeholder.plotly_chart(
                fig,
                use_container_width=True,
                config={"scrollZoom": False, "displayModeBar": False},
            )
            st.warning("연결된 정사각형 6개를 선택해 주세요.")

st.divider()
st.caption("수학 탐험을 마쳤나요? 전개도를 바꾸어 다시 도전해 보세요!")
