
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import time
from collections import deque

# ==================================================
# 1. 기본 설정
# ==================================================

st.set_page_config(
    page_title="정육면체 전개도 탐험",
    page_icon="🧊",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
}
h1 {color: #24476B;}
.stButton button {
    min-height: 45px;
    font-size: 17px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

COLORS = [
    "#F7C873", "#86C5E8", "#91D6A7",
    "#E9A0A0", "#B9A4E8", "#F0B8DE"
]

PLOT_CONFIG = {
    "displayModeBar": False,
    "scrollZoom": False,
    "doubleClick": False
}

st.title("🧊 정육면체 전개도 탐험")
st.markdown("""
**초등학교 5학년 수학 | 성취기준 [6수03-04]**

전개도를 찾아보고, 직접 만들어서 정육면체로 접어 봅시다!
""")

# ==================================================
# 2. 전개도 계산 함수
# ==================================================

def normalize(cells):
    min_x = min(x for x, y in cells)
    min_y = min(y for x, y in cells)
    return tuple(sorted((x-min_x, y-min_y) for x, y in cells))


def canonical(cells):
    variants = []

    for mode in range(8):
        points = []
        for x, y in cells:
            if mode == 0:
                p = (x, y)
            elif mode == 1:
                p = (x, -y)
            elif mode == 2:
                p = (-x, y)
            elif mode == 3:
                p = (-x, -y)
            elif mode == 4:
                p = (y, x)
            elif mode == 5:
                p = (y, -x)
            elif mode == 6:
                p = (-y, x)
            else:
                p = (-y, -x)
            points.append(p)

        variants.append(normalize(points))

    return min(variants)


def generate_hexominoes():
    shapes = {canonical({(0, 0)})}

    for _ in range(5):
        new_shapes = set()

        for shape in shapes:
            cells = set(shape)

            for x, y in cells:
                for dx, dy in [
                    (1, 0), (-1, 0),
                    (0, 1), (0, -1)
                ]:
                    n = (x+dx, y+dy)

                    if n not in cells:
                        new_shapes.add(
                            canonical(cells | {n})
                        )

        shapes = new_shapes

    return sorted(shapes)


def is_connected(cells):
    cells = set(cells)

    if not cells:
        return False

    visited = set()
    queue = deque([next(iter(cells))])

    while queue:
        p = queue.popleft()

        if p in visited:
            continue

        visited.add(p)
        x, y = p

        for dx, dy in [
            (1, 0), (-1, 0),
            (0, 1), (0, -1)
        ]:
            n = (x+dx, y+dy)

            if n in cells and n not in visited:
                queue.append(n)

    return len(visited) == len(cells)


def rotation_matrix(axis, angle):
    axis = np.array(axis, dtype=float)
    axis /= np.linalg.norm(axis)

    x, y, z = axis
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1-c

    return np.array([
        [c+x*x*C, x*y*C-z*s, x*z*C+y*s],
        [y*x*C+z*s, c+y*y*C, y*z*C-x*s],
        [z*x*C-y*s, z*y*C+x*s, c+z*z*C]
    ])


def rotation_about_line(point, axis, angle):
    R = rotation_matrix(axis, angle)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = point - R @ point
    return T


def get_transforms(cells, fold):
    cells = set(cells)

    if len(cells) != 6 or not is_connected(cells):
        return None

    start = min(cells)
    transforms = {start: np.eye(4)}
    queue = deque([start])

    while queue:
        x, y = queue.popleft()
        parent = transforms[(x, y)]
        Rp = parent[:3, :3]

        for dx, dy in [
            (1, 0), (-1, 0),
            (0, 1), (0, -1)
        ]:
            neighbor = (x+dx, y+dy)

            if neighbor not in cells or neighbor in transforms:
                continue

            if dx == 1:
                edge = np.array([x+0.5, y, 0.])
                axis = Rp @ np.array([0., 1., 0.])
                sign = -1

            elif dx == -1:
                edge = np.array([x-0.5, y, 0.])
                axis = Rp @ np.array([0., 1., 0.])
                sign = 1

            elif dy == 1:
                edge = np.array([x, y+0.5, 0.])
                axis = Rp @ np.array([1., 0., 0.])
                sign = 1

            else:
                edge = np.array([x, y-0.5, 0.])
                axis = Rp @ np.array([1., 0., 0.])
                sign = -1

            edge3 = (
                parent @ np.array([edge[0], edge[1], 0., 1.])
            )[:3]

            R = rotation_about_line(
                edge3,
                axis,
                sign * fold * np.pi/2
            )

            transforms[neighbor] = R @ parent
            queue.append(neighbor)

    return transforms


def is_cube_net(cells):
    cells = set(cells)

    if len(cells) != 6 or not is_connected(cells):
        return False

    edges = sum(
        (x+1, y) in cells for x, y in cells
    ) + sum(
        (x, y+1) in cells for x, y in cells
    )

    if edges != 5:
        return False

    transforms = get_transforms(cells, 1)

    if transforms is None or len(transforms) != 6:
        return False

    normals = []

    for T in transforms.values():
        normal = T[:3, :3] @ np.array([0., 0., 1.])
        normals.append(tuple(np.round(normal).astype(int)))

    return len(set(normals)) == 6


# ==================================================
# 3. 2차원 전개도 그리기
# ==================================================

def draw_net(cells, height=430):
    fig = go.Figure()

    cells = list(cells)

    for i, (x, y) in enumerate(cells):
        fig.add_shape(
            type="rect",
            x0=x-0.5, y0=y-0.5,
            x1=x+0.5, y1=y+0.5,
            fillcolor=COLORS[i % 6],
            line=dict(color="#24364B", width=4)
        )

        fig.add_annotation(
            x=x, y=y,
            text=str(i+1),
            showarrow=False,
            font=dict(size=25, color="#24364B")
        )

    xs = [x for x, y in cells]
    ys = [y for x, y in cells]

    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=15, b=15),
        showlegend=False,
        xaxis=dict(
            visible=False,
            range=[min(xs)-0.8, max(xs)+0.8],
            scaleanchor="y",
            scaleratio=1
        ),
        yaxis=dict(
            visible=False,
            range=[min(ys)-0.8, max(ys)+0.8]
        ),
        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    return fig


# ==================================================
# 4. 3차원 접기
# ==================================================

def draw_3d(cells, fold):
    transforms = get_transforms(cells, fold)

    fig = go.Figure()

    if transforms is None:
        return fig

    for i, cell in enumerate(cells):
        x, y = cell
        T = transforms[cell]

        corners = [
            [x-0.5, y-0.5, 0, 1],
            [x+0.5, y-0.5, 0, 1],
            [x+0.5, y+0.5, 0, 1],
            [x-0.5, y+0.5, 0, 1]
        ]

        vertices = [
            (T @ np.array(p))[:3]
            for p in corners
        ]

        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]
        zs = [v[2] for v in vertices]

        fig.add_trace(go.Mesh3d(
            x=xs, y=ys, z=zs,
            i=[0, 0], j=[1, 2], k=[2, 3],
            color=COLORS[i % 6],
            opacity=1,
            flatshading=True,
            showscale=False,
            hovertemplate=f"{i+1}번째 면<extra></extra>"
        ))

        fig.add_trace(go.Scatter3d(
            x=xs+[xs[0]],
            y=ys+[ys[0]],
            z=zs+[zs[0]],
            mode="lines",
            line=dict(color="#172B43", width=7),
            showlegend=False,
            hoverinfo="skip"
        ))

        center = np.mean(vertices, axis=0)

        fig.add_trace(go.Scatter3d(
            x=[center[0]],
            y=[center[1]],
            z=[center[2]],
            mode="text",
            text=[str(i+1)],
            textfont=dict(size=22, color="#172B43"),
            showlegend=False,
            hoverinfo="skip"
        ))

    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
        paper_bgcolor="white",
        scene=dict(
            xaxis=dict(visible=False, range=[-3, 3]),
            yaxis=dict(visible=False, range=[-3, 3]),
            zaxis=dict(visible=False, range=[-3, 3]),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.7, y=1.7, z=1.5)),
            bgcolor="white"
        )
    )

    return fig


# ==================================================
# 5. 전개도 예시 만들기
# ==================================================

@st.cache_data
def prepare_examples():
    shapes = generate_hexominoes()

    valid = []
    invalid = []

    for shape in shapes:
        if is_cube_net(shape):
            valid.append(shape)
        else:
            invalid.append(shape)

    examples = []

    for shape in valid[:4]:
        examples.append((shape, True))

    for shape in invalid:
        edges = sum(
            (x+1, y) in set(shape) for x, y in shape
        ) + sum(
            (x, y+1) in set(shape) for x, y in shape
        )

        if edges == 5:
            examples.append((shape, False))

        if len(examples) == 8:
            break

    return examples


# ==================================================
# 6. 메뉴
# ==================================================

tab1, tab2 = st.tabs([
    "🔍 전개도 찾기",
    "✏️ 전개도 만들기"
])


# ==================================================
# TAB 1. 전개도 찾기
# ==================================================

with tab1:

    st.header("🔍 전개도 찾기")

    st.write(
        "여러 가지 모양을 살펴보고 정육면체의 전개도를 찾아봅시다."
    )

    examples = prepare_examples()

    st.subheader("① 여러 가지 전개도 살펴보기")

    for row in range(0, len(examples), 2):
        cols = st.columns(2)

        for j in range(2):
            idx = row+j

            if idx >= len(examples):
                continue

            cells, answer = examples[idx]

            with cols[j]:
                with st.container(border=True):
                    st.markdown(f"### 전개도 {idx+1}번")

                    st.plotly_chart(
                        draw_net(cells, 300),
                        use_container_width=True,
                        config=PLOT_CONFIG,
                        key=f"example_{idx}"
                    )

                    st.caption("정사각형 6개로 이루어진 모양")

    st.divider()

    st.subheader("② 전개도인지 판단하기")

    selected_idx = st.selectbox(
        "살펴볼 전개도를 선택하세요.",
        range(len(examples)),
        format_func=lambda x: f"전개도 {x+1}번"
    )

    cells, answer = examples[selected_idx]

    left, right = st.columns([1, 1.4])

    with left:
        st.markdown("### 평면 전개도")

        st.plotly_chart(
            draw_net(cells, 430),
            use_container_width=True,
            config=PLOT_CONFIG,
            key="selected_net"
        )

        choice = st.radio(
            "이 모양을 접으면 정육면체가 될까요?",
            ["정육면체가 된다", "정육면체가 되지 않는다"],
            key="find_choice"
        )

        if st.button("내 생각 확인하기", key="check_find"):
            student_answer = choice == "정육면체가 된다"

            if student_answer == answer:
                st.success("🎉 정답이에요! 아주 잘했어요!")
            else:
                st.error(
                    "다시 생각해 보세요. 접었을 때 면이 겹치는지 살펴보세요."
                )

    with right:
        st.markdown("### 접어 보는 모습")

        fold = st.slider(
            "접기 정도",
            0, 100, 0, 5,
            key="find_fold"
        )

        st.plotly_chart(
            draw_3d(cells, fold/100),
            use_container_width=True,
            config=PLOT_CONFIG,
            key="find_3d"
        )

        if fold == 0:
            st.info("펼쳐진 상태예요. 슬라이더를 움직여 보세요!")
        elif fold < 100:
            st.info("면들이 서로 맞닿은 변을 중심으로 접히고 있어요.")
        elif answer:
            st.success("6개의 면이 모여 정육면체가 되었어요!")
        else:
            st.warning("면이 겹치거나 정육면체가 만들어지지 않아요.")

    st.divider()

    st.subheader("③ 접는 과정 관찰하기")

    st.markdown("""
    - 어떤 면이 먼저 올라오나요?
    - 접었을 때 서로 겹치는 면이 있나요?
    - 정육면체가 되지 않는 전개도는 무엇이 다른가요?
    """)


# ==================================================
# TAB 2. 전개도 만들기
# ==================================================

with tab2:

    st.header("✏️ 나만의 전개도 만들기")

    st.write(
        "아래 모눈에서 정사각형 6개를 선택해 보세요."
    )

    if "my_cells" not in st.session_state:
        st.session_state.my_cells = set()

    selected_cells = st.session_state.my_cells

    st.subheader("① 정사각형 6개 선택하기")

    st.markdown(
        f"### 현재 선택한 칸: {len(selected_cells)} / 6개"
    )

    st.progress(min(len(selected_cells)/6, 1.0))

    grid_size = 5

    for row in range(grid_size):
        cols = st.columns(grid_size, gap="small")

        for col in range(grid_size):
            cell = (col, grid_size-1-row)
            selected = cell in selected_cells

            with cols[col]:
                if st.button(
                    "■" if selected else "＋",
                    key=f"grid_{row}_{col}",
                    type="primary" if selected else "secondary",
                    use_container_width=True
                ):
                    if selected:
                        selected_cells.remove(cell)
                    elif len(selected_cells) < 6:
                        selected_cells.add(cell)

                    st.session_state.my_cells = selected_cells
                    st.rerun()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("선택한 칸", f"{len(selected_cells)}개")

    with col2:
        st.metric("남은 칸", f"{max(6-len(selected_cells), 0)}개")

    with col3:
        if st.button("전체 지우기", use_container_width=True):
            st.session_state.my_cells = set()
            st.rerun()

    st.divider()

    st.subheader("② 내가 만든 전개도 확인하기")

    if len(selected_cells) != 6:
        st.info(
            f"정사각형을 {6-len(selected_cells)}개 더 선택해 주세요."
        )

    else:
        cells = list(selected_cells)
        connected = is_connected(cells)
        valid = is_cube_net(cells)

        left, right = st.columns([1, 1.4])

        with left:
            st.markdown("### 내가 만든 전개도")

            st.plotly_chart(
                draw_net(cells, 470),
                use_container_width=True,
                config=PLOT_CONFIG,
                key="my_net"
            )

        with right:
            st.markdown("### 판별 결과")

            if not connected:
                st.error(
                    "정사각형들이 서로 연결되어 있지 않아요. "
                    "변끼리 이어지도록 만들어 보세요."
                )
            elif valid:
                st.success(
                    "🎉 정육면체가 되는 전개도예요!"
                )
            else:
                st.warning(
                    "아직 정육면체의 전개도가 아니에요. "
                    "면의 위치를 바꾸어 보세요."
                )

        st.divider()

        st.subheader("③ 접어 보기")

        st.write(
            "버튼을 누르면 정사각형들이 연결된 변을 중심으로 천천히 접혀요."
        )

        animation_area = st.empty()

        button_col1, button_col2 = st.columns(2)

        with button_col1:
            start_animation = st.button(
                "🧊 접어 보기",
                type="primary",
                use_container_width=True,
                disabled=not connected
            )

        with button_col2:
            reset_animation = st.button(
                "↩ 펼치기",
                use_container_width=True
            )

        if reset_animation:
            animation_area.plotly_chart(
                draw_3d(cells, 0),
                use_container_width=True,
                config=PLOT_CONFIG
            )

        if start_animation:
            for frame in range(0, 101, 5):
                animation_area.plotly_chart(
                    draw_3d(cells, frame/100),
                    use_container_width=True,
                    config=PLOT_CONFIG
                )
                time.sleep(0.06)

            if valid:
                st.success("🎉 완성! 정육면체가 만들어졌어요!")
                st.balloons()
            else:
                st.warning(
                    "접는 과정에서 면이 겹치거나 "
                    "정육면체가 완성되지 않았어요."
                )

        st.markdown("### 접기 정도 직접 조절하기")

        manual_fold = st.slider(
            "접기 정도 (%)",
            0, 100, 0, 5,
            key="manual_make_fold"
        )

        st.plotly_chart(
            draw_3d(cells, manual_fold/100),
            use_container_width=True,
            config=PLOT_CONFIG,
            key="manual_make_3d"
        )

    st.divider()

    st.subheader("⭐ 도전 과제")

    st.markdown("""
    1. 정육면체가 되는 전개도를 만들어 보세요.
    2. 정육면체가 되지 않는 전개도도 만들어 보세요.
    3. 어떤 면이 겹치는지 설명해 보세요.
    4. 다른 모양의 전개도를 만들어 보세요.
    """)


# ==================================================
# 7. 마무리
# ==================================================

st.divider()

st.markdown("""
<div style="
background-color:#EAF4FC;
padding:22px;
border-radius:15px;
text-align:center;
">
<h2 style="color:#24476B;">🏆 정육면체 전개도 탐험 완료!</h2>
<p style="font-size:19px;">
직접 만들고 접어 보면서 정육면체의 전개도를 이해했어요!
</p>
</div>
""", unsafe_allow_html=True)
