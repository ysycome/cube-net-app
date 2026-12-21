
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import random
import time
from collections import deque

# =========================================================
# 1. 기본 설정
# =========================================================

st.set_page_config(
    page_title="정육면체 전개도 탐구",
    page_icon="🧊",
    layout="wide"
)

st.title("🧊 정육면체 전개도 탐구")
st.caption("정육면체 전개도를 찾고, 직접 만들며 접어 봅시다.")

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


# =========================================================
# 2. 전개도 모양 만들기
# =========================================================

def normalize(cells):
    """도형의 가장 왼쪽 위를 원점으로 이동"""
    min_x = min(x for x, y in cells)
    min_y = min(y for x, y in cells)

    return tuple(sorted(
        (x - min_x, y - min_y)
        for x, y in cells
    ))


def canonical(cells):
    """회전, 대칭을 같은 도형으로 처리"""
    results = []

    for _ in range(4):
        results.append(normalize(cells))

        reflected = [(-x, y) for x, y in cells]
        results.append(normalize(reflected))

        cells = [(-y, x) for x, y in cells]

    return min(results)


def generate_hexominoes():
    """연결된 정사각형 6개짜리 도형 생성"""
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
                    new_cell = (x + dx, y + dy)

                    if new_cell not in cells:
                        new_shape = cells | {new_cell}
                        new_shapes.add(canonical(new_shape))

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

    visited = set()
    queue = [next(iter(cells))]

    while queue:
        x, y = queue.pop(0)

        if (x, y) in visited:
            continue

        visited.add((x, y))

        for dx, dy in [
            (1, 0), (-1, 0),
            (0, 1), (0, -1)
        ]:
            neighbor = (x + dx, y + dy)

            if neighbor in cells and neighbor not in visited:
                queue.append(neighbor)

    return len(visited) == len(cells)


# =========================================================
# 3. 3D 회전 계산
# =========================================================

def rotation_matrix(axis, angle):
    """축을 중심으로 회전하는 행렬"""
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    x, y, z = axis
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1 - c

    return np.array([
        [c + x*x*C, x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C]
    ])


def rotate_point_about_line(point, line_point, axis, angle):
    """한 직선을 중심으로 점 회전"""
    R = rotation_matrix(axis, angle)

    return line_point + R @ (point - line_point)


def get_transforms(cells, progress=1.0):
    """
    전개도를 접었을 때 각 면의 위치와 방향 계산.
    progress=0 : 완전히 펼쳐진 상태
    progress=1 : 완전히 접힌 상태
    """

    cells = set(cells)

    if not cells or not is_connected(cells):
        return None

    root = next(iter(cells))

    transforms = {
        root: (np.eye(3), np.array([root[0], root[1], 0.0]))
    }

    queue = deque([root])

    directions = [
        (1, 0), (-1, 0),
        (0, 1), (0, -1)
    ]

    while queue:
        parent = queue.popleft()

        parent_R, parent_center = transforms[parent]

        for dx, dy in directions:
            child = (parent[0] + dx, parent[1] + dy)

            if child not in cells or child in transforms:
                continue

            # 부모 면의 방향을 기준으로 자식 면의 중심 계산
            flat_offset = parent_R @ np.array(
                [dx, dy, 0.0]
            )

            child_center = parent_center + flat_offset

            # 접히는 변의 중심
            edge_point = parent_center + parent_R @ np.array([
                dx * 0.5,
                dy * 0.5,
                0.0
            ])

            # 접히는 축
            if dx != 0:
                axis = parent_R @ np.array([0.0, 1.0, 0.0])
                angle_sign = -dx
            else:
                axis = parent_R @ np.array([1.0, 0.0, 0.0])
                angle_sign = dy

            angle = angle_sign * (np.pi / 2) * progress

            R = rotation_matrix(axis, angle)

            new_center = rotate_point_about_line(
                child_center,
                edge_point,
                axis,
                angle
            )

            new_R = R @ parent_R

            transforms[child] = (new_R, new_center)

            queue.append(child)

    return transforms


# =========================================================
# 4. 정육면체 전개도 판별
# =========================================================

def is_cube_net(cells):
    """
    접었을 때 6개 면의 방향이 모두 다르면
    정육면체 전개도로 판별
    """

    if len(cells) != 6:
        return False

    if not is_connected(cells):
        return False

    # 정사각형 6개가 변으로 연결된 도형
    if count_shared_edges(cells) != 5:
        return False

    transforms = get_transforms(cells, 1.0)

    if transforms is None:
        return False

    normals = []

    for R, center in transforms.values():
        normal = R @ np.array([0.0, 0.0, 1.0])

        normal = tuple(
            np.round(normal).astype(int)
        )

        normals.append(normal)

    return len(set(normals)) == 6


# =========================================================
# 5. 예시 전개도 6개 준비
# =========================================================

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


# =========================================================
# 6. 2D 전개도 그리기
# =========================================================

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
            line=dict(color="#333333", width=2)
        )

    xs = [x for x, y in cells]
    ys = [y for x, y in cells]

    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(
            visible=False,
            range=[min(xs) - 0.3, max(xs) + 1.3],
            scaleanchor="y"
        ),
        yaxis=dict(
            visible=False,
            range=[min(ys) - 0.3, max(ys) + 1.3],
            autorange="reversed"
        ),
        showlegend=False
    )

    return fig


# =========================================================
# 7. 3D 정육면체 접기
# =========================================================

def draw_3d(cells, progress=0.0, height=560):
    fig = go.Figure()

    transforms = get_transforms(cells, progress)

    if transforms is None:
        fig.update_layout(
            height=height,
            margin=dict(l=0, r=0, t=0, b=0),
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False)
            )
        )
        return fig

    # 각 면 그리기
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

        # 면
        fig.add_trace(go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color=COLORS[i % len(COLORS)],
            opacity=0.78,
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
                color="#222222",
                width=5
            ),
            hoverinfo="skip",
            showlegend=False
        ))

        # 면 번호
        label_position = center + R @ np.array([0, 0, 0.025])

        fig.add_trace(go.Scatter3d(
            x=[label_position[0]],
            y=[label_position[1]],
            z=[label_position[2]],
            mode="text",
            text=[str(i + 1)],
            textfont=dict(
                size=15,
                color="#222222"
            ),
            hoverinfo="skip",
            showlegend=False
        ))

    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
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
                eye=dict(x=1.6, y=1.7, z=1.3)
            )
        )
    )

    return fig


# =========================================================
# 8. 세션 상태 초기화
# =========================================================

if "examples" not in st.session_state:
    st.session_state.examples = prepare_examples()

if "selected_example" not in st.session_state:
    st.session_state.selected_example = None

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "prediction_checked" not in st.session_state:
    st.session_state.prediction_checked = False

if "make_cells" not in st.session_state:
    st.session_state.make_cells = set()


# =========================================================
# 9. 탭 구성
# =========================================================

tab1, tab2 = st.tabs([
    "🔍 전개도 탐구하기",
    "✏️ 전개도 만들기"
])


# =========================================================
# TAB 1. 전개도 탐구하기
# =========================================================

with tab1:

    # -----------------------------------------------------
    # 첫 화면 : 3 x 2 전개도 선택
    # -----------------------------------------------------

    if st.session_state.selected_example is None:

        st.subheader("전개도 6개 중 하나를 선택해 보세요.")

        st.write(
            "6개의 정사각형으로 이루어진 도형입니다. "
            "어떤 도형이 정육면체가 되는 전개도일까요?"
        )

        st.info(
            "그림을 하나 선택하면 먼저 정육면체가 될지 예상하고, "
            "실제로 접어 볼 수 있습니다."
        )

        examples = st.session_state.examples

        for row in range(2):
            cols = st.columns(3, gap="medium")

            for col_index in range(3):
                index = row * 3 + col_index
                shape, answer = examples[index]

                with cols[col_index]:

                    st.markdown(
                        f"#### 전개도 {index + 1}"
                    )

                    st.plotly_chart(
                        draw_net(shape, height=190),
                        use_container_width=True,
                        config=PLOT_CONFIG,
                        key=f"example_net_{index}"
                    )

                    if st.button(
                        "이 전개도 선택하기",
                        key=f"select_example_{index}",
                        use_container_width=True
                    ):
                        st.session_state.selected_example = index
                        st.session_state.prediction = None
                        st.session_state.prediction_checked = False
                        st.rerun()

    # -----------------------------------------------------
    # 선택 후 : 왼쪽 예상하기 / 오른쪽 접어보기
    # -----------------------------------------------------

    else:

        index = st.session_state.selected_example
        shape, answer = st.session_state.examples[index]

        top_left, top_right = st.columns([1, 1])

        with top_left:
            st.subheader(f"전개도 {index + 1} 탐구")

        with top_right:
            if st.button("← 전개도 목록으로 돌아가기"):
                st.session_state.selected_example = None
                st.session_state.prediction = None
                st.session_state.prediction_checked = False
                st.rerun()

        left, right = st.columns([1, 1.2], gap="large")

        # -------------------------------------------------
        # 왼쪽 : 예상하기
        # -------------------------------------------------

        with left:

            st.subheader("① 먼저 예상해 봅시다.")

            st.write("이 전개도를 접으면 정육면체가 될까요?")

            st.plotly_chart(
                draw_net(shape, height=300),
                use_container_width=True,
                config=PLOT_CONFIG,
                key="selected_net"
            )

            prediction = st.radio(
                "나의 예상은?",
                [
                    "정육면체가 된다.",
                    "정육면체가 되지 않는다."
                ],
                key="prediction_radio"
            )

            if st.button(
                "예상 확인하기",
                type="primary",
                use_container_width=True
            ):
                st.session_state.prediction = (
                    prediction == "정육면체가 된다."
                )
                st.session_state.prediction_checked = True

            if st.session_state.prediction_checked:

                if st.session_state.prediction == answer:
                    st.success("예상이 맞았어요! 🎉")
                else:
                    st.warning(
                        "예상과 실제 결과가 다르네요. "
                        "오른쪽에서 접어 보며 확인해 봅시다."
                    )

        # -------------------------------------------------
        # 오른쪽 : 접어보기
        # -------------------------------------------------

        with right:

            st.subheader("② 직접 접어 봅시다.")

            st.write(
                "슬라이더를 움직이면 정사각형이 접히는 모습을 볼 수 있어요."
            )

            fold_progress = st.slider(
                "접히는 정도",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
                key="explore_fold_slider"
            )

            fig = draw_3d(
                shape,
                fold_progress / 100,
                height=560
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config=PLOT_CONFIG,
                key="explore_3d"
            )

            if st.button(
                "▶ 천천히 접어보기",
                use_container_width=True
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
                        key=f"animation_{p}"
                    )

                    time.sleep(0.07)

            if fold_progress == 100:

                if answer:
                    st.success(
                        "6개의 면이 서로 다른 방향으로 놓였어요. "
                        "정육면체가 됩니다!"
                    )
                else:
                    st.error(
                        "면이 겹치거나 서로 다른 면이 같은 위치에 놓여요. "
                        "정육면체가 되지 않습니다."
                    )

            if st.session_state.prediction_checked and fold_progress == 100:

                st.divider()
                st.markdown("**③ 나의 예상과 실제 결과 비교하기**")

                if st.session_state.prediction == answer:
                    st.success("예상한 결과와 실제 결과가 같아요!")
                else:
                    st.info(
                        "접힌 모습을 살펴보며 예상이 달랐던 이유를 생각해 보세요."
                    )


# =========================================================
# TAB 2. 전개도 만들기
# =========================================================

with tab2:

    st.subheader("정사각형 6개를 선택하여 전개도를 만들어 봅시다.")

    st.write(
        "왼쪽 모눈에서 정사각형 6개를 선택하세요. "
        "오른쪽에서 직접 접어 볼 수 있습니다."
    )

    left, right = st.columns([1, 1.2], gap="large")

    # -----------------------------------------------------
    # 왼쪽 : 정사각형 선택
    # -----------------------------------------------------

    with left:

        st.subheader("① 정사각형 선택하기")

        st.write(
            f"현재 선택한 칸: {len(st.session_state.make_cells)} / 6"
        )

        # 선택 버튼을 정사각형으로 표시
        st.markdown("""
        <style>
        .st-key-square_grid div[data-testid="stButton"] {
            display: flex;
            justify-content: center;
        }

        .st-key-square_grid div[data-testid="stButton"] > button {
            width: 54px !important;
            min-width: 54px !important;
            max-width: 54px !important;
            height: 54px !important;
            min-height: 54px !important;
            max-height: 54px !important;
            padding: 0 !important;
            border-radius: 5px !important;
            font-size: 25px !important;
        }
        </style>
        """, unsafe_allow_html=True)

        with st.container(key="square_grid"):

            for y in range(5):

                cols = st.columns(5, gap="small")

                for x in range(5):

                    with cols[x]:

                        cell = (x, y)
                        selected = cell in st.session_state.make_cells

                        label = "■" if selected else "□"

                        if st.button(
                            label,
                            key=f"grid_{x}_{y}",
                            type="primary" if selected else "secondary"
                        ):

                            if selected:
                                st.session_state.make_cells.remove(cell)

                            elif len(st.session_state.make_cells) < 6:
                                st.session_state.make_cells.add(cell)

                            st.rerun()

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            if st.button(
                "전체 지우기",
                use_container_width=True
            ):
                st.session_state.make_cells = set()
                st.rerun()

        with col2:
            if st.button(
                "예시 모양 넣기",
                use_container_width=True
            ):
                st.session_state.make_cells = set(
                    st.session_state.examples[0][0]
                )
                st.rerun()

        st.markdown("**내가 만든 전개도**")

        if st.session_state.make_cells:
            st.plotly_chart(
                draw_net(
                    sorted(st.session_state.make_cells),
                    height=250
                ),
                use_container_width=True,
                config=PLOT_CONFIG,
                key="my_net_preview"
            )
        else:
            st.info("모눈에서 정사각형을 선택해 주세요.")

    # -----------------------------------------------------
    # 오른쪽 : 접어보기
    # -----------------------------------------------------

    with right:

        st.subheader("② 접어보기")

        cells = sorted(st.session_state.make_cells)

        if len(cells) != 6:

            st.info("정사각형을 6개 선택하면 접어 볼 수 있어요.")

        elif not is_connected(cells):

            st.warning(
                "정사각형 6개가 모두 변으로 연결되도록 만들어 주세요."
            )

        else:

            st.write(
                "슬라이더를 움직여 전개도가 접히는 모습을 관찰해 보세요."
            )

            make_progress = st.slider(
                "접히는 정도",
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

                    st.error(
                        "정육면체가 되지 않아요. "
                        "면이 겹치는 부분이 있는지 살펴보세요."
                    )


# =========================================================
# 10. 마무리
# =========================================================

st.divider()

st.caption(
    "수학 5학년 | 정육면체의 전개도를 탐구하고 만들어 봅시다."
)
