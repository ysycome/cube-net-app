import streamlit as st
import plotly.graph_objects as go
import numpy as np
import random
from collections import deque

# =====================================================
# 1. 기본 설정
# =====================================================

st.set_page_config(
    page_title="정육면체 전개도 탐구",
    page_icon="🧊",
    layout="wide"
)

COLORS = [
    "#F4A261", "#70C1B3", "#8E9AE6",
    "#E88DAD", "#E9C46A", "#77AADD"
]

PLOT_CONFIG = {
    "displayModeBar": False,
    "scrollZoom": False
}


# =====================================================
# 2. 도형 처리 함수
# =====================================================

def normalize(cells):
    min_x = min(x for x, y in cells)
    min_y = min(y for x, y in cells)

    return tuple(sorted(
        (x - min_x, y - min_y)
        for x, y in cells
    ))


def canonical(cells):
    results = []

    for _ in range(4):
        results.append(normalize(cells))

        reflected = [(-x, y) for x, y in cells]
        results.append(normalize(reflected))

        cells = [(-y, x) for x, y in cells]

    return min(results)


def generate_hexominoes():
    shapes = {((0, 0),)}

    for _ in range(5):
        new_shapes = set()

        for shape in shapes:
            cells = set(shape)

            for x, y in shape:
                for dx, dy in [
                    (1, 0), (-1, 0),
                    (0, 1), (0, -1)
                ]:
                    neighbor = (x + dx, y + dy)

                    if neighbor not in cells:
                        new_shapes.add(
                            canonical(cells | {neighbor})
                        )

        shapes = new_shapes

    return list(shapes)


def count_shared_edges(cells):
    cells = set(cells)
    count = 0

    for x, y in cells:
        if (x + 1, y) in cells:
            count += 1
        if (x, y + 1) in cells:
            count += 1

    return count


def is_connected(cells):
    cells = set(cells)

    if not cells:
        return False

    start = min(cells)
    visited = {start}
    queue = deque([start])

    while queue:
        x, y = queue.popleft()

        for dx, dy in [
            (1, 0), (-1, 0),
            (0, 1), (0, -1)
        ]:
            neighbor = (x + dx, y + dy)

            if neighbor in cells and neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return len(visited) == len(cells)


# =====================================================
# 3. 회전 행렬
# =====================================================

def rotation_matrix(axis, angle):
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    x, y, z = axis

    c = np.cos(angle)
    s = np.sin(angle)
    C = 1 - c

    return np.array([
        [
            c + x*x*C,
            x*y*C - z*s,
            x*z*C + y*s
        ],
        [
            y*x*C + z*s,
            c + y*y*C,
            y*z*C - x*s
        ],
        [
            z*x*C - y*s,
            z*y*C + x*s,
            c + z*z*C
        ]
    ])


def rotate_point_about_line(point, line_point, axis, angle):
    R = rotation_matrix(axis, angle)
    return line_point + R @ (point - line_point)


# =====================================================
# 4. 접을 수 있는 변 찾기
# =====================================================

def get_bridges(cells):
    cells = set(cells)
    discovery = {}
    low = {}
    bridges = set()
    timer = [0]

    def edge_key(a, b):
        return tuple(sorted((a, b)))

    def dfs(node, parent):
        timer[0] += 1
        discovery[node] = timer[0]
        low[node] = timer[0]

        x, y = node

        for dx, dy in [
            (1, 0), (-1, 0),
            (0, 1), (0, -1)
        ]:
            neighbor = (x + dx, y + dy)

            if neighbor not in cells or neighbor == parent:
                continue

            if neighbor not in discovery:
                dfs(neighbor, node)
                low[node] = min(low[node], low[neighbor])

                if low[neighbor] > discovery[node]:
                    bridges.add(edge_key(node, neighbor))

            else:
                low[node] = min(low[node], discovery[neighbor])

    if cells:
        dfs(min(cells), None)

    return bridges


# =====================================================
# 5. 실제 종이 접기 방식
# =====================================================

def get_transforms(cells, progress=1.0):

    cells = set(cells)

    if not cells or not is_connected(cells):
        return None

    root = min(cells)

    parent = {root: None}
    depth = {root: 0}
    queue = deque([root])

    while queue:
        current = queue.popleft()
        x, y = current

        for dx, dy in [
            (1, 0), (0, 1),
            (-1, 0), (0, -1)
        ]:
            neighbor = (x + dx, y + dy)

            if neighbor in cells and neighbor not in parent:
                parent[neighbor] = current
                depth[neighbor] = depth[current] + 1
                queue.append(neighbor)

    bridges = get_bridges(cells)

    transforms = {
        cell: (
            np.eye(3),
            np.array([cell[0], cell[1], 0.0])
        )
        for cell in cells
    }

    fold_edges = []

    for child, par in parent.items():
        if par is None:
            continue

        if tuple(sorted((par, child))) in bridges:
            fold_edges.append((depth[child], par, child))

    fold_edges.sort(key=lambda item: item[0])

    for _, par, child in fold_edges:

        dx = child[0] - par[0]
        dy = child[1] - par[1]

        parent_R, parent_center = transforms[par]

        edge_point = (
            parent_center
            + parent_R @ np.array([
                dx * 0.5,
                dy * 0.5,
                0.0
            ])
        )

        if dx != 0:
            axis = parent_R @ np.array([0.0, 1.0, 0.0])
            angle_sign = -dx
        else:
            axis = parent_R @ np.array([1.0, 0.0, 0.0])
            angle_sign = dy

        angle = angle_sign * np.pi / 2 * progress
        R_fold = rotation_matrix(axis, angle)

        moving_side = set()
        side_queue = deque([child])
        moving_side.add(child)

        while side_queue:
            current = side_queue.popleft()
            x, y = current

            for ddx, ddy in [
                (1, 0), (-1, 0),
                (0, 1), (0, -1)
            ]:
                neighbor = (x + ddx, y + ddy)

                if neighbor not in cells:
                    continue

                if (
                    (current == par and neighbor == child)
                    or
                    (current == child and neighbor == par)
                ):
                    continue

                if neighbor not in moving_side:
                    moving_side.add(neighbor)
                    side_queue.append(neighbor)

        for cell in moving_side:

            old_R, old_center = transforms[cell]

            new_center = rotate_point_about_line(
                old_center,
                edge_point,
                axis,
                angle
            )

            new_R = R_fold @ old_R

            transforms[cell] = (
                new_R,
                new_center
            )

    return transforms


# =====================================================
# 6. 정육면체 전개도 판별 (거리 기반 안정 버전)
# =====================================================

def is_cube_net(cells):
    cells = set(cells)

    if len(cells) != 6:
        return False

    if not is_connected(cells):
        return False

    if count_shared_edges(cells) != 5:
        return False

    transforms = get_transforms(cells, 1.0)
    if transforms is None:
        return False

    normals = []
    centers = []

    for R, center in transforms.values():
        normal = R @ np.array([0.0, 0.0, 1.0])
        snapped = tuple(np.rint(normal).astype(int))
        if snapped not in {
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1)
        }:
            return False
        normals.append(snapped)
        centers.append(center)

    if len(set(normals)) != 6:
        return False

    centers = np.array(centers, dtype=float)
    cube_center = np.mean(centers, axis=0)
    dists = np.linalg.norm(centers - cube_center, axis=1)

    return np.allclose(dists, 0.5, atol=0.05)


# =====================================================
# 7. 예시 전개도 6개 & 11가지 정육면체 전개도 준비
# =====================================================

@st.cache_data
def get_all_11_cube_nets():
    all_shapes = generate_hexominoes()
    valid_nets = [
        canonical(shape)
        for shape in all_shapes
        if count_shared_edges(shape) == 5 and is_cube_net(shape)
    ]
    unique_nets = sorted(set(valid_nets))
    return unique_nets[:11]


@st.cache_data
def prepare_examples():
    all_shapes = generate_hexominoes()

    valid = []
    invalid = []

    for shape in all_shapes:
        if count_shared_edges(shape) != 5:
            continue

        if is_cube_net(shape):
            valid.append(shape)
        else:
            invalid.append(shape)

    random.seed(42)

    selected_valid = random.sample(valid, 3)
    selected_invalid = random.sample(invalid, 3)

    examples = (
        [(shape, True) for shape in selected_valid]
        +
        [(shape, False) for shape in selected_invalid]
    )

    random.shuffle(examples)

    return examples


# =====================================================
# 8. 2D 전개도 그리기 (잘림 방지)
# =====================================================

def draw_net(cells, height=250, line_width=2):

    fig = go.Figure()

    if not cells:
        fig.update_layout(
            height=height,
            margin=dict(l=15, r=15, t=15, b=15),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )
        return fig

    for i, (x, y) in enumerate(cells):

        fig.add_shape(
            type="rect",
            x0=x,
            y0=y,
            x1=x + 1,
            y1=y + 1,
            fillcolor=COLORS[i % len(COLORS)],
            line=dict(color="#333333", width=line_width)
        )

    xs = [x for x, y in cells]
    ys = [y for x, y in cells]

    min_x, max_x = min(xs), max(xs) + 1
    min_y, max_y = min(ys), max(ys) + 1

    pad = 0.5
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    half = max(max_x - min_x, max_y - min_y) / 2 + pad

    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=6, b=6),
        xaxis=dict(
            visible=False,
            range=[cx - half, cx + half],
            scaleanchor="y",
            scaleratio=1,
            constrain="domain"
        ),
        yaxis=dict(
            visible=False,
            range=[cy + half, cy - half],
            constrain="domain"
        ),
        showlegend=False
    )

    return fig


# =====================================================
# 9. 전개도 좌우반전
# =====================================================

def mirror_net_horizontal(cells):
    """전개도를 좌우반전하고 원점 기준으로 정규화한다."""
    mirrored = [(-x, y) for x, y in cells]
    return normalize(mirrored)


# =====================================================
# 10. 3D 접기 시뮬레이션 (고정 크기 + 시점 유지 + 상단 여백 축소)
# =====================================================

@st.cache_data
def get_fixed_scene_bounds(cells_tuple, pad_offset=0.12):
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
    span = max(float(np.max(maxs - mins)), 1.0)
    half_range = span / 2 + pad_offset

    return (
        [float(scene_center[0] - half_range), float(scene_center[0] + half_range)],
        [float(scene_center[1] - half_range), float(scene_center[1] + half_range)],
        [float(scene_center[2] - half_range), float(scene_center[2] + half_range)]
    )


def draw_3d(cells, progress=0.0, height=560, uirevision="cube_3d_scene"):

    fig = go.Figure()
    cells = sorted(cells)

    transforms = get_transforms(cells, progress)

    if transforms is None:
        fig.update_layout(
            height=height,
            margin=dict(l=0, r=0, t=0, b=0),
            uirevision=uirevision
        )
        return fig

    for i, cell in enumerate(cells):

        if cell not in transforms:
            continue

        R, center = transforms[cell]

        local_vertices = [
            [-0.5, -0.5, 0],
            [0.5, -0.5, 0],
            [0.5, 0.5, 0],
            [-0.5, 0.5, 0]
        ]

        vertices = np.array([
            center + R @ np.array(v)
            for v in local_vertices
        ])

        vertices[:, 0] *= -1
        vertices = vertices[[0, 3, 2, 1]]

        fig.add_trace(go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color=COLORS[i % len(COLORS)],
            opacity=0.68,
            flatshading=True,
            showscale=False,
            hoverinfo="skip"
        ))

        outline = np.vstack([
            vertices,
            vertices[0]
        ])

        fig.add_trace(go.Scatter3d(
            x=outline[:, 0],
            y=outline[:, 1],
            z=outline[:, 2],
            mode="lines",
            line=dict(color="#333333", width=5),
            hoverinfo="skip",
            showlegend=False
        ))

    x_range, y_range, z_range = get_fixed_scene_bounds(tuple(cells), pad_offset=0.12)

    fig.update_layout(
        height=height,
        autosize=True,
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        uirevision=uirevision,
        scene=dict(
            uirevision=uirevision,
            domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
            xaxis=dict(visible=False, range=x_range),
            yaxis=dict(visible=False, range=y_range),
            zaxis=dict(visible=False, range=z_range),
            aspectmode="cube",
            camera=dict(
                projection=dict(type="orthographic"),
                center=dict(x=0.0, y=0.0, z=0.0),
                eye=dict(x=1.02, y=1.08, z=0.48)
            )
        )
    )

    return fig


# =====================================================
# 11. 세션 상태
# =====================================================

if "examples" not in st.session_state:
    st.session_state.examples = prepare_examples()

if "all_11_nets" not in st.session_state:
    st.session_state.all_11_nets = get_all_11_cube_nets()

if "found_nets" not in st.session_state:
    st.session_state.found_nets = set()

if "make_status_msg" not in st.session_state:
    st.session_state.make_status_msg = None

if "selected_example" not in st.session_state:
    st.session_state.selected_example = None

if "explored_examples" not in st.session_state:
    st.session_state.explored_examples = set()

if "make_cells" not in st.session_state:
    st.session_state.make_cells = set()

if "make_ready" not in st.session_state:
    st.session_state.make_ready = False

if "show_explore_result" not in st.session_state:
    st.session_state.show_explore_result = False

st.markdown("""
<style>
.st-key-explore_3d_box [data-testid="stPlotlyChart"],
.st-key-make_3d_box [data-testid="stPlotlyChart"] {
    margin-top: 0px !important;
}
.net-slot-empty {
    height: 76px;
    border: 1.5px dashed #cbd5e1;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    font-weight: 700;
    color: #94a3b8;
    background: #f8fafc;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 12. 최상단 헤더 + 탭 구성
# =====================================================

header_left, header_right = st.columns([4, 1], vertical_alignment="center")

with header_left:
    st.title("🧊 정육면체 전개도 탐구")

with header_right:
    if st.session_state.selected_example is not None:
        if st.button(
            "← 전개도 목록으로 돌아가기",
            key="top_back_to_list",
            use_container_width=True
        ):
            st.session_state.selected_example = None
            st.session_state.show_explore_result = False
            st.rerun()

tab1, tab2 = st.tabs([
    "🔍 전개도 탐구하기",
    "✏️ 전개도 만들기"
])


# =====================================================
# TAB 1. 전개도 탐구하기
# =====================================================

with tab1:

    if st.session_state.selected_example is None:

        st.subheader("정육면체의 전개도는 무엇일까요?")
        st.info("탐구할 전개도를 골라봅시다.")

        examples = st.session_state.examples

        for row in range(2):

            cols = st.columns(3, gap="medium")

            for col_index in range(3):

                index = row * 3 + col_index
                shape, answer = examples[index]
                is_explored = index in st.session_state.explored_examples

                with cols[col_index]:

                    st.markdown(f"#### 전개도 {index + 1}")

                    st.plotly_chart(
                        draw_net(shape, height=190),
                        use_container_width=True,
                        config=PLOT_CONFIG,
                        key=f"example_net_{index}"
                    )

                    if st.button(
                        "탐구완료" if is_explored else "탐구하기",
                        key=f"select_example_{index}",
                        use_container_width=True,
                        disabled=is_explored
                    ):
                        st.session_state.selected_example = index
                        st.session_state.explored_examples.add(index)
                        st.session_state.show_explore_result = False
                        st.rerun()

    else:

        index = st.session_state.selected_example
        shape, answer = st.session_state.examples[index]

        st.subheader(f"{index + 1}번 전개도 탐구")

        left, right = st.columns([1, 1.2], gap="large")

        with left:

            st.subheader("① 예상하기")

            st.plotly_chart(
                draw_net(shape, height=300),
                use_container_width=True,
                config=PLOT_CONFIG,
                key=f"selected_net_{index}"
            )

            prediction = st.radio(
                "이 전개도를 접으면 정육면체가 될까요?",
                [
                    "정육면체가 된다.",
                    "정육면체가 되지 않는다."
                ],
                key=f"prediction_radio_{index}",
                horizontal=True
            )

            if st.button(
                "결과 확인하기",
                key=f"check_explore_{index}",
                type="primary"
            ):
                st.session_state.show_explore_result = True

        with right:

            st.subheader("② 접어보기")

            fold_progress = st.slider(
                "접히는 정도",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
                label_visibility="collapsed",
                key=f"explore_fold_slider_{index}"
            )

            with st.container(key="explore_3d_box"):
                st.plotly_chart(
                    draw_3d(
                        shape,
                        fold_progress / 100,
                        height=560,
                        uirevision=f"explore_scene_{index}"
                    ),
                    use_container_width=True,
                    config=PLOT_CONFIG,
                    key=f"explore_3d_{index}"
                )

        if st.session_state.show_explore_result:

            st.divider()
            st.subheader("③ 예상과 실제 결과 비교하기")

            student_prediction = (
                prediction == "정육면체가 된다."
            )

            if student_prediction == answer:
                st.success("예상한 결과와 실제 결과가 같아요! 🎉")
            else:
                st.info(
                    "예상과 실제 결과가 다르네요. "
                    "접힌 모습을 다시 살펴보세요."
                )

            if answer:
                st.success(
                    "이 전개도는 정육면체가 되는 전개도입니다."
                )
            else:
                st.warning(
                    "이 전개도는 정육면체가 되지 않는 전개도입니다."
                )


# =====================================================
# TAB 2. 전개도 만들기
# =====================================================

with tab2:

    top_left, top_right = st.columns([1.05, 1.35], gap="large", vertical_alignment="top")

    with top_left:
        st.subheader("정사각형 6개로 정육면체의 전개도를 만들어 볼까요?")
        if st.session_state.make_status_msg:
            kind, msg = st.session_state.make_status_msg
            if kind == "success":
                st.success(msg)
            elif kind == "info":
                st.info(msg)
            else:
                st.warning(msg)

    with top_right:
        found_count = len(st.session_state.found_nets)
        st.markdown(f"**찾은 전개도 ({found_count} / 11)**")
        all_11 = st.session_state.all_11_nets
        slot_cols = st.columns(11, gap="small")
        for idx, net_shape in enumerate(all_11):
            with slot_cols[idx]:
                if net_shape in st.session_state.found_nets:
                    st.plotly_chart(
                        draw_net(net_shape, height=76, line_width=1.2),
                        use_container_width=True,
                        config=PLOT_CONFIG,
                        key=f"found_net_slot_{idx}"
                    )
                else:
                    st.markdown(
                        '<div class="net-slot-empty">?</div>',
                        unsafe_allow_html=True
                    )

    left, right = st.columns([1, 1.2], gap="large")

    with left:

        st.subheader("① 정사각형 선택하기")

        st.write(
            f"현재 선택한 칸: {len(st.session_state.make_cells)} / 6"
        )

        st.markdown("""
        <style>
        .st-key-square_grid {
            width: 288px !important;
            min-width: 288px !important;
            max-width: 288px !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        .st-key-square_grid [data-testid="stVerticalBlock"],
        .st-key-square_grid [data-testid="stVerticalBlockBorderWrapper"] {
            display: flex !important;
            flex-direction: column !important;
            align-items: flex-start !important;
            gap: 0 !important;
            row-gap: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        .st-key-square_grid [data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-wrap: nowrap !important;
            align-items: flex-start !important;
            justify-content: flex-start !important;
            width: 288px !important;
            min-width: 288px !important;
            max-width: 288px !important;
            gap: 0 !important;
            column-gap: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        .st-key-square_grid [data-testid="column"] {
            box-sizing: border-box !important;
            flex: 0 0 48px !important;
            width: 48px !important;
            min-width: 48px !important;
            max-width: 48px !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        .st-key-square_grid [data-testid="stElementContainer"],
        .st-key-square_grid [data-testid="stButton"],
        .st-key-square_grid .stButton {
            box-sizing: border-box !important;
            display: block !important;
            width: 48px !important;
            min-width: 48px !important;
            max-width: 48px !important;
            height: 48px !important;
            min-height: 48px !important;
            max-height: 48px !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        .st-key-square_grid [data-testid="stButton"] > button,
        .st-key-square_grid .stButton > button {
            box-sizing: border-box !important;
            display: block !important;
            width: 48px !important;
            min-width: 48px !important;
            max-width: 48px !important;
            height: 48px !important;
            min-height: 48px !important;
            max-height: 48px !important;
            margin: 0 !important;
            padding: 0 !important;
            border-radius: 0 !important;
            font-size: 22px !important;
            line-height: 1 !important;
        }
        </style>
        """, unsafe_allow_html=True)

        with st.container(key="square_grid"):
            grid_columns = st.columns(6, gap=None)

            for x in range(6):
                with grid_columns[x]:
                    for y in range(6):
                        cell = (x, y)
                        selected = cell in st.session_state.make_cells

                        if st.button(
                            " ",
                            key=f"grid_{x}_{y}",
                            type="primary" if selected else "secondary"
                        ):
                            if selected:
                                st.session_state.make_cells.remove(cell)
                            elif len(st.session_state.make_cells) < 6:
                                st.session_state.make_cells.add(cell)

                            st.session_state.make_ready = False
                            st.session_state.make_status_msg = None
                            st.rerun()

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "전체 지우기",
                use_container_width=True
            ):
                st.session_state.make_cells = set()
                st.session_state.make_ready = False
                st.session_state.make_status_msg = None
                st.rerun()

        with col2:

            if st.button(
                "접어보기",
                type="primary",
                use_container_width=True
            ):

                if len(st.session_state.make_cells) != 6:
                    st.session_state.make_status_msg = (
                        "warning",
                        "정사각형을 6개 선택해 주세요."
                    )

                elif not is_connected(st.session_state.make_cells):
                    st.session_state.make_status_msg = (
                        "warning",
                        "정사각형 6개가 모두 변으로 연결되도록 만들어 주세요."
                    )

                else:
                    st.session_state.make_ready = True
                    canon_shape = canonical(st.session_state.make_cells)

                    if is_cube_net(st.session_state.make_cells):
                        if canon_shape not in st.session_state.found_nets:
                            st.session_state.found_nets.add(canon_shape)
                            if len(st.session_state.found_nets) == 11:
                                st.session_state.make_status_msg = (
                                    "success",
                                    "11가지 정육면체 전개도를 모두 찾았어요! 🎉"
                                )
                            else:
                                st.session_state.make_status_msg = (
                                    "success",
                                    f"새 전개도를 찾았어요! ({len(st.session_state.found_nets)} / 11)"
                                )
                        else:
                            st.session_state.make_status_msg = (
                                "info",
                                "이미 찾은 전개도 모양이에요. 다른 모양을 만들어 보세요."
                            )
                    else:
                        st.session_state.make_status_msg = (
                            "warning",
                            "정육면체가 되지 않는 모양이에요. 3D 접기를 살펴보세요."
                        )

                    st.rerun()

        if len(st.session_state.make_cells) < 6:

            st.info("모눈에서 정사각형 6개를 선택해 주세요.")

        elif not is_connected(st.session_state.make_cells):

            st.warning(
                "정사각형 6개가 모두 변으로 연결되어야 합니다."
            )

        else:

            st.caption(
                "선택한 정사각형이 모두 연결되어 있어요. "
                "'접어보기'를 눌러 확인해 보세요."
            )

    with right:

        st.subheader("② 접어보기")

        if not st.session_state.make_ready:

            st.info(
                "정사각형 6개를 선택하고 왼쪽의 "
                "'접어보기'를 눌러 주세요."
            )

        else:

            cells = sorted(st.session_state.make_cells)

            make_progress = st.slider(
                "접히는 정도",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
                label_visibility="collapsed",
                key="make_fold_slider"
            )

            with st.container(key="make_3d_box"):
                st.plotly_chart(
                    draw_3d(
                        cells,
                        make_progress / 100,
                        height=560,
                        uirevision="make_scene"
                    ),
                    use_container_width=True,
                    config=PLOT_CONFIG,
                    key="make_3d"
                )
