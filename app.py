import streamlit as st
import plotly.graph_objects as go
import numpy as np
import random
import time
from collections import deque

# =====================================================
# 1. 기본 설정
# =====================================================

st.set_page_config(
    page_title="정육면체 전개도 탐구",
    page_icon="🧊",
    layout="wide"
)

st.title("🧊 정육면체 전개도 탐구")

COLORS = [
    "#F4A261",
    "#70C1B3",
    "#8E9AE6",
    "#E88DAD",
    "#E9C46A",
    "#77AADD"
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
    """
    한 변을 제거했을 때 도형이 두 부분으로 나뉘는 변을 찾는다.

    이런 변을 기준으로 접으면 한쪽 종이 조각 전체가
    함께 움직일 수 있다.

    여러 경로로 연결되어 있어 한 변을 제거해도 분리되지
    않는 부분은 접는 변으로 선택하지 않는다.
    """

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

            if neighbor not in cells:
                continue

            if neighbor == parent:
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
# 5. 실제 종이 접기 방식의 변환 계산
# =====================================================

def get_transforms(cells, progress=1.0):
    """
    실제 종이 접기 방식으로 접는다.

    - 접을 수 있는 공유 변을 기준으로 회전한다.
    - 공유 변의 한쪽에 연결된 종이 조각 전체가 함께 움직인다.
    - 여러 경로로 연결되어 있어 분리되지 않는 부분은 접히지 않는다.

    progress = 0 : 펼쳐진 상태
    progress = 1 : 접을 수 있는 부분을 모두 접은 상태
    """

    cells = set(cells)

    if not cells or not is_connected(cells):
        return None

    root = min(cells)

    # 먼저 전체 면의 부모 관계를 BFS로 만든다.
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

    # 접을 수 있는 변만 사용한다.
    bridges = get_bridges(cells)

    # 모든 면은 처음에는 평면에 놓여 있다.
    transforms = {
        cell: (
            np.eye(3),
            np.array([cell[0], cell[1], 0.0])
        )
        for cell in cells
    }

    # 부모에서 가까운 변부터 접는다.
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

        # 접는 변의 중심
        edge_point = (
            parent_center
            + parent_R @ np.array([
                dx * 0.5,
                dy * 0.5,
                0.0
            ])
        )

        # 접는 변의 방향과 회전 방향
        if dx != 0:
            axis = parent_R @ np.array([0.0, 1.0, 0.0])
            angle_sign = -dx
        else:
            axis = parent_R @ np.array([1.0, 0.0, 0.0])
            angle_sign = dy

        angle = angle_sign * np.pi / 2 * progress
        R_fold = rotation_matrix(axis, angle)

        # 해당 변을 제거했을 때 자식 쪽에 남는 면들을 찾는다.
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

                # 지금 접는 변은 통과하지 않는다.
                if (
                    (current == par and neighbor == child)
                    or
                    (current == child and neighbor == par)
                ):
                    continue

                if neighbor not in moving_side:
                    moving_side.add(neighbor)
                    side_queue.append(neighbor)

        # 자식 쪽 종이 조각 전체를 같은 축으로 회전한다.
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
# 6. 정육면체 전개도 판별
# =====================================================

def is_cube_net(cells):

    cells = set(cells)

    if len(cells) != 6:
        return False

    if not is_connected(cells):
        return False

    # 정육면체 전개도는 6개 면이 5개의 변으로 연결된다.
    if count_shared_edges(cells) != 5:
        return False

    transforms = get_transforms(cells, 1.0)

    if transforms is None:
        return False

    normals = []
    centers = []

    for R, center in transforms.values():

        normal = R @ np.array([0.0, 0.0, 1.0])

        normal = tuple(
            np.round(normal).astype(int)
        )

        normals.append(normal)
        centers.append(center)

    # 6개 면의 방향이 모두 달라야 한다.
    if len(set(normals)) != 6:
        return False

    # 면의 중심이 하나의 정육면체를 이루는지도 확인한다.
    centers = np.array(centers)
    normals = np.array(normals)

    cube_center = np.mean(centers, axis=0)

    expected_centers = (
        cube_center + 0.5 * normals
    )

    if not np.allclose(
        centers,
        expected_centers,
        atol=0.01
    ):
        return False

    return True


# =====================================================
# 7. 예시 전개도 6개 준비
# =====================================================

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
# 8. 2D 전개도 그리기
# =====================================================

def draw_net(cells, height=250):

    fig = go.Figure()

    if not cells:
        fig.update_layout(
            height=height,
            margin=dict(l=5, r=5, t=5, b=5),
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
            line=dict(
                color="#333333",
                width=2
            )
        )

    xs = [x for x, y in cells]
    ys = [y for x, y in cells]

    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),

        xaxis=dict(
            visible=False,
            range=[
                min(xs) - 0.3,
                max(xs) + 1.3
            ],
            scaleanchor="y"
        ),

        yaxis=dict(
            visible=False,
            range=[
                min(ys) - 0.3,
                max(ys) + 1.3
            ],
            autorange="reversed"
        ),

        showlegend=False
    )

    return fig


# =====================================================
# 9. 전개도 반시계 방향 90도 회전
# =====================================================

def rotate_net_ccw(cells):
    """
    전개도 모양을 반시계 방향으로 90도 회전한다.
    """

    rotated = [
        (-y, x)
        for x, y in cells
    ]

    return normalize(rotated)


# =====================================================
# 10. 3D 접기 시뮬레이션
# =====================================================

def draw_3d(cells, progress=0.0, height=560):

    fig = go.Figure()

    cells = sorted(cells)

    transforms = get_transforms(
        cells,
        progress
    )

    if transforms is None:
        fig.update_layout(
            height=height,
            margin=dict(l=0, r=0, t=0, b=0)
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

        vertices = []

        for v in local_vertices:
            point = center + R @ np.array(v)
            vertices.append(point)

        vertices = np.array(vertices)

        # 면 그리기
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

        # 면의 테두리
        outline = np.vstack([
            vertices,
            vertices[0]
        ])

        fig.add_trace(go.Scatter3d(
            x=outline[:, 0],
            y=outline[:, 1],
            z=outline[:, 2],

            mode="lines",

            line=dict(
                color="#333333",
                width=5
            ),

            hoverinfo="skip",
            showlegend=False
        ))

    fig.update_layout(
        height=height,

        margin=dict(
            l=0,
            r=0,
            t=10,
            b=0
        ),

        showlegend=False,

        scene=dict(
            xaxis=dict(
                visible=False,
                range=[-3, 5]
            ),

            yaxis=dict(
                visible=False,
                range=[-3, 5]
            ),

            zaxis=dict(
                visible=False,
                range=[-3, 5]
            ),

            aspectmode="cube",

            camera=dict(
                eye=dict(
                    x=1.6,
                    y=1.7,
                    z=1.3
                )
            )
        )
    )

    return fig


# =====================================================
# 11. 세션 상태
# =====================================================

if "examples" not in st.session_state:
    st.session_state.examples = prepare_examples()

if "selected_example" not in st.session_state:
    st.session_state.selected_example = None

if "make_cells" not in st.session_state:
    st.session_state.make_cells = set()

if "make_ready" not in st.session_state:
    st.session_state.make_ready = False


# =====================================================
# 12. 탭 구성
# =====================================================

tab1, tab2 = st.tabs([
    "🔍 전개도 탐구하기",
    "✏️ 전개도 만들기"
])


# =====================================================
# TAB 1. 전개도 탐구하기
# =====================================================

with tab1:

    # -------------------------------------------------
    # 첫 화면 : 전개도 6개 선택
    # -------------------------------------------------

    if st.session_state.selected_example is None:

        st.subheader("정육면체의 전개도는 무엇일까요?")
        st.info("탐구할 전개도를 골라봅시다.")

        examples = st.session_state.examples

        for row in range(2):

            cols = st.columns(3, gap="medium")

            for col_index in range(3):

                index = row * 3 + col_index
                shape, answer = examples[index]

                with cols[col_index]:

                    st.markdown(f"#### 전개도 {index + 1}")

                    st.plotly_chart(
                        draw_net(shape, height=190),
                        use_container_width=True,
                        config=PLOT_CONFIG,
                        key=f"example_net_{index}"
                    )

                    if st.button(
                        "이 전개도 탐구하기",
                        key=f"select_example_{index}",
                        use_container_width=True
                    ):

                        st.session_state.selected_example = index
                        st.rerun()

    # -------------------------------------------------
    # 선택한 전개도 탐구
    # -------------------------------------------------

    else:

        index = st.session_state.selected_example
        shape, answer = st.session_state.examples[index]

        top_left, top_right = st.columns([1, 1])

        with top_left:
            st.subheader(f"{index + 1}번 전개도 탐구")

        with top_right:

            if st.button("← 전개도 목록으로 돌아가기"):
                st.session_state.selected_example = None
                st.rerun()

        left, right = st.columns(
            [1, 1.2],
            gap="large"
        )

        # -------------------------------------------------
        # 왼쪽 : 예상하기
        # -------------------------------------------------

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

        # -------------------------------------------------
        # 오른쪽 : 접어보기
        # -------------------------------------------------

        with right:

            st.subheader("② 접어보기")

            fold_progress = st.slider(
                "접히는 정도를 조절해 보세요.",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
                key=f"explore_fold_slider_{index}"
            )

            st.plotly_chart(
                draw_3d(
                    shape,
                    fold_progress / 100,
                    height=560
                ),
                use_container_width=True,
                config=PLOT_CONFIG,
                key=f"explore_3d_{index}"
            )

            if st.button(
                "▶ 천천히 접어보기",
                use_container_width=True,
                key=f"explore_animation_button_{index}"
            ):

                animation_area = st.empty()

                for p in range(0, 101, 5):

                    animation_area.plotly_chart(
                        draw_3d(
                            shape,
                            p / 100,
                            height=560
                        ),
                        use_container_width=True,
                        config=PLOT_CONFIG,
                        key=f"animation_{index}_{p}"
                    )

                    time.sleep(0.07)

        # -------------------------------------------------
        # 예상과 실제 결과 비교
        # -------------------------------------------------

        if fold_progress == 100:

            st.divider()
            st.subheader("③ 예상과 실제 결과 비교하기")

            student_prediction = (
                prediction == "정육면체가 된다."
            )

            if student_prediction == answer:

                st.success(
                    "예상한 결과와 실제 결과가 같아요! 🎉"
                )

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

    st.subheader(
        "정사각형 6개를 선택하여 전개도를 만들어 봅시다."
    )

    left, right = st.columns(
        [1, 1.2],
        gap="large"
    )

    # -------------------------------------------------
    # 왼쪽 : 정사각형 선택
    # -------------------------------------------------

    with left:

        st.subheader("① 정사각형 선택하기")

        st.write(
            f"현재 선택한 칸: {len(st.session_state.make_cells)} / 6"
        )

        # 정사각형 사이의 간격을 줄이고 크기를 고정한다.
        st.markdown("""
        <style>
        .st-key-square_grid [data-testid="stHorizontalBlock"] {
            gap: 0px !important;
        }

        .st-key-square_grid [data-testid="column"] {
            padding-left: 0px !important;
            padding-right: 0px !important;
            min-width: 0px !important;
        }

        .st-key-square_grid div[data-testid="stButton"] {
            display: flex;
            justify-content: center;
            margin: 0px !important;
            padding: 0px !important;
        }

        .st-key-square_grid div[data-testid="stButton"] > button {
            width: 48px !important;
            min-width: 48px !important;
            max-width: 48px !important;
            height: 48px !important;
            min-height: 48px !important;
            max-height: 48px !important;
            padding: 0px !important;
            margin: 0px !important;
            border-radius: 2px !important;
            font-size: 22px !important;
        }
        </style>
        """, unsafe_allow_html=True)

        with st.container(key="square_grid"):

            for y in range(5):

                cols = st.columns(5, gap=None)

                for x in range(5):

                    with cols[x]:

                        cell = (x, y)
                        selected = (
                            cell in st.session_state.make_cells
                        )

                        if st.button(
                            " ",
                            key=f"grid_{x}_{y}",
                            type=(
                                "primary"
                                if selected
                                else "secondary"
                            )
                        ):

                            if selected:
                                st.session_state.make_cells.remove(cell)

                            elif len(st.session_state.make_cells) < 6:
                                st.session_state.make_cells.add(cell)

                            st.session_state.make_ready = False
                            st.rerun()

        # -------------------------------------------------
        # 버튼 : 전체 지우기 / 접어보기
        # -------------------------------------------------

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "전체 지우기",
                use_container_width=True
            ):

                st.session_state.make_cells = set()
                st.session_state.make_ready = False
                st.rerun()

        with col2:

            if st.button(
                "접어보기",
                type="primary",
                use_container_width=True
            ):

                if len(st.session_state.make_cells) != 6:
                    st.warning("정사각형을 6개 선택해 주세요.")

                elif not is_connected(st.session_state.make_cells):
                    st.warning(
                        "정사각형 6개가 모두 변으로 연결되도록 만들어 주세요."
                    )

                else:
                    st.session_state.make_ready = True
                    st.rerun()

        # -------------------------------------------------
        # 안내 문구 : 정사각형 선택하기 아래에 배치
        # -------------------------------------------------

        if len(st.session_state.make_cells) < 6:

            st.info(
                "모눈에서 정사각형 6개를 선택해 주세요."
            )

        elif not is_connected(st.session_state.make_cells):

            st.warning(
                "정사각형 6개가 모두 변으로 연결되어야 합니다."
            )

        else:

            st.caption(
                "선택한 정사각형이 모두 연결되어 있어요. "
                "'접어보기'를 눌러 확인해 보세요."
            )

        # -------------------------------------------------
        # 내가 만든 전개도
        # -------------------------------------------------

        if st.session_state.make_ready:

            st.divider()
            st.markdown("**내가 만든 전개도**")

            rotated_cells = rotate_net_ccw(
                st.session_state.make_cells
            )

            st.plotly_chart(
                draw_net(
                    rotated_cells,
                    height=250
                ),
                use_container_width=True,
                config=PLOT_CONFIG,
                key="my_net_preview"
            )

    # -------------------------------------------------
    # 오른쪽 : 접어보기
    # -------------------------------------------------

    with right:

        st.subheader("② 접어보기")

        if not st.session_state.make_ready:

            st.info(
                "정사각형 6개를 선택하고 왼쪽의 '접어보기'를 눌러 주세요."
            )

        else:

            cells = sorted(st.session_state.make_cells)

            make_progress = st.slider(
                "접히는 정도를 조절해 보세요.",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
                key="make_fold_slider"
            )

            st.plotly_chart(
                draw_3d(
                    cells,
                    make_progress / 100,
                    height=560
                ),
                use_container_width=True,
                config=PLOT_CONFIG,
                key="make_3d"
            )

            if st.button(
                "▶ 천천히 접어보기",
                use_container_width=True,
                key="make_animation"
            ):

                animation_area = st.empty()

                for p in range(0, 101, 5):

                    animation_area.plotly_chart(
                        draw_3d(
                            cells,
                            p / 100,
                            height=560
                        ),
                        use_container_width=True,
                        config=PLOT_CONFIG,
                        key=f"make_animation_{p}"
                    )

                    time.sleep(0.07)

            if make_progress == 100:

                if is_cube_net(cells):

                    st.success(
                        "성공! 정육면체가 되는 전개도를 만들었어요! 🎉"
                    )

                else:

                    st.warning(
                        "정육면체가 되지 않아요. "
                        "접히지 않고 펼쳐진 부분이나 겹치는 부분을 살펴보세요."
                    )
