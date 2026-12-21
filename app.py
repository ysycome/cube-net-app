
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from collections import deque

# ==========================================
# 1. 기본 설정
# ==========================================

st.set_page_config(
    page_title="정육면체 전개도 탐험",
    page_icon="🧊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #F4F8FF;
}
.main-title {
    text-align: center;
    color: #2456A6;
    font-size: 36px;
    font-weight: bold;
}
.sub-title {
    color: #2456A6;
    font-size: 23px;
    font-weight: bold;
}
.info-box {
    background-color: #E5F0FF;
    padding: 15px;
    border-radius: 12px;
    color: #24466F;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. 전개도 연결 관계
# ==========================================

DIRECTIONS = {
    (1, 0): "east",
    (-1, 0): "west",
    (0, 1): "south",
    (0, -1): "north"
}

COLORS = [
    "#FF8585", "#FFD166", "#8BD3DD",
    "#A8DADC", "#B8A1E3", "#8DD694"
]


def get_neighbors(cell, cells):
    x, y = cell
    result = []

    for dx, dy in DIRECTIONS:
        nxt = (x + dx, y + dy)
        if nxt in cells:
            result.append((nxt, DIRECTIONS[(dx, dy)]))

    return result


def is_connected(cells):
    if not cells:
        return False

    visited = {next(iter(cells))}
    queue = deque(visited)

    while queue:
        current = queue.popleft()

        for nxt, _ in get_neighbors(current, cells):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return len(visited) == len(cells)


# ==========================================
# 3. 3D 회전 계산
# ==========================================

def rotation_matrix(axis, angle):
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    x, y, z = axis
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1 - c

    R = np.array([
        [c+x*x*C, x*y*C-z*s, x*z*C+y*s],
        [y*x*C+z*s, c+y*y*C, y*z*C-x*s],
        [z*x*C-y*s, z*y*C+x*s, c+z*z*C]
    ])

    return R


def make_transform(axis, angle, point):
    """특정 점을 축으로 회전하는 4x4 변환 행렬"""

    R = rotation_matrix(axis, angle)

    T1 = np.eye(4)
    T1[:3, 3] = -np.array(point)

    T2 = np.eye(4)
    T2[:3, :3] = R

    T3 = np.eye(4)
    T3[:3, 3] = np.array(point)

    return T3 @ T2 @ T1


def transform_point(T, point):
    p = np.array([point[0], point[1], point[2], 1.0])
    return (T @ p)[:3]


# ==========================================
# 4. 접히는 면의 변환 행렬 계산
# ==========================================

def calculate_transforms(cells, progress):
    """
    progress: 0 = 펼쳐짐, 1 = 완전히 접힘
    """

    if not cells:
        return {}

    root = min(cells)
    transforms = {root: np.eye(4)}

    queue = deque([root])

    while queue:
        parent = queue.popleft()
        P = transforms[parent]

        x, y = parent

        for child, direction in get_neighbors(parent, cells):

            if child in transforms:
                continue

            # 공유하는 모서리의 중점
            if direction == "east":
                midpoint = [x + 1, y + 0.5, 0]
                axis = [0, 1, 0]
                angle = np.pi / 2

            elif direction == "west":
                midpoint = [x, y + 0.5, 0]
                axis = [0, 1, 0]
                angle = -np.pi / 2

            elif direction == "south":
                midpoint = [x + 0.5, y + 1, 0]
                axis = [1, 0, 0]
                angle = -np.pi / 2

            else:
                midpoint = [x + 0.5, y, 0]
                axis = [1, 0, 0]
                angle = np.pi / 2

            # 부모 면이 접힌 위치에서 회전축 계산
            world_midpoint = transform_point(P, midpoint)
            world_axis = P[:3, :3] @ np.array(axis)

            R = make_transform(
                world_axis,
                angle * progress,
                world_midpoint
            )

            transforms[child] = R @ P

            queue.append(child)

    return transforms


# ==========================================
# 5. 정육면체 전개도인지 검사
# ==========================================

def check_net(cells):
    if len(cells) != 6:
        return False, "정사각형 6개를 선택해야 해요."

    if not is_connected(cells):
        return False, "정사각형들이 서로 이어져 있어야 해요."

    # 접었을 때 면의 방향 확인
    transforms = calculate_transforms(cells, 1.0)

    normals = []

    for cell, T in transforms.items():
        normal = T[:3, :3] @ np.array([0, 0, 1])
        normal = tuple(np.round(normal).astype(int))
        normals.append(normal)

    # 정육면체의 6개 면은 서로 다른 방향을 가져야 함
    if len(set(normals)) != 6:
        return False, "접었을 때 면이 서로 겹쳐요. 다른 모양으로 바꿔 보세요."

    return True, "참 잘했어요! 정육면체 전개도가 맞아요!"


# ==========================================
# 6. 3D 전개도 그리기
# ==========================================

def draw_cube(cells, progress):

    fig = go.Figure()

    transforms = calculate_transforms(cells, progress)

    for index, cell in enumerate(sorted(cells)):

        x, y = cell

        # 각 정사각형의 네 꼭짓점
        vertices = [
            [x, y, 0],
            [x+1, y, 0],
            [x+1, y+1, 0],
            [x, y+1, 0]
        ]

        T = transforms[cell]

        points = [transform_point(T, p) for p in vertices]

        px = [p[0] for p in points]
        py = [p[1] for p in points]
        pz = [p[2] for p in points]

        # 면 그리기
        fig.add_trace(go.Mesh3d(
            x=px,
            y=py,
            z=pz,
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color=COLORS[index % len(COLORS)],
            opacity=0.88,
            flatshading=True,
            showscale=False,
            hoverinfo="skip"
        ))

        # 면의 테두리 그리기
        fig.add_trace(go.Scatter3d(
            x=px + [px[0]],
            y=py + [py[0]],
            z=pz + [pz[0]],
            mode="lines",
            line=dict(color="#26354A", width=5),
            hoverinfo="skip",
            showlegend=False
        ))

        # 면의 가운데에 번호 표시
        center = np.mean(np.array(points), axis=0)

        fig.add_trace(go.Scatter3d(
            x=[center[0]],
            y=[center[1]],
            z=[center[2] + 0.025],
            mode="text",
            text=[str(index + 1)],
            textfont=dict(size=17, color="#172B4D"),
            showlegend=False,
            hoverinfo="skip"
        ))

    # 카메라 및 화면 설정
    fig.update_layout(
        height=530,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
        scene=dict(
            xaxis=dict(visible=False, range=[-2, 5]),
            yaxis=dict(visible=False, range=[-2, 5]),
            zaxis=dict(visible=False, range=[-2, 4]),
            aspectmode="cube",
            camera=dict(
                eye=dict(x=1.8, y=-2.0, z=1.7)
            )
        ),
        paper_bgcolor="#F4F8FF",
        uirevision="fixed"
    )

    return fig


# ==========================================
# 7. 전개도 모눈 그리기
# ==========================================

def draw_grid(selected, size=6):

    fig = go.Figure()

    # 기본 모눈
    for x in range(size + 1):
        fig.add_trace(go.Scatter(
            x=[x, x],
            y=[0, size],
            mode="lines",
            line=dict(color="#B8C9DD", width=1),
            showlegend=False,
            hoverinfo="skip"
        ))

    for y in range(size + 1):
        fig.add_trace(go.Scatter(
            x=[0, size],
            y=[y, y],
            mode="lines",
            line=dict(color="#B8C9DD", width=1),
            showlegend=False,
            hoverinfo="skip"
        ))

    # 선택한 정사각형
    for x, y in selected:
        fig.add_shape(
            type="rect",
            x0=x, y0=y,
            x1=x+1, y1=y+1,
            fillcolor="#68A8FF",
            line=dict(color="#2456A6", width=3)
        )

    fig.update_layout(
        height=430,
        margin=dict(l=5, r=5, t=5, b=5),
        clickmode="event+select",
        xaxis=dict(
            range=[0, size],
            dtick=1,
            visible=False,
            fixedrange=True
        ),
        yaxis=dict(
            range=[0, size],
            dtick=1,
            visible=False,
            scaleanchor="x",
            scaleratio=1,
            fixedrange=True
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF"
    )

    return fig


# ==========================================
# 8. 학습용 전개도 예시
# ==========================================

EXAMPLES = [
    {
        "name": "예시 1",
        "cells": {
            (1, 0), (0, 1), (1, 1),
            (2, 1), (1, 2), (1, 3)
        },
        "valid": True
    },
    {
        "name": "예시 2",
        "cells": {
            (0, 0), (1, 0), (2, 0),
            (3, 0), (4, 0), (5, 0)
        },
        "valid": False
    },
    {
        "name": "예시 3",
        "cells": {
            (0, 0), (1, 0), (2, 0),
            (1, 1), (1, 2), (1, 3)
        },
        "valid": True
    },
    {
        "name": "예시 4",
        "cells": {
            (0, 0), (1, 0), (2, 0),
            (2, 1), (3, 1), (4, 1)
        },
        "valid": False
    }
]


# ==========================================
# 9. 제목
# ==========================================

st.markdown(
    '<div class="main-title">🧊 정육면체 전개도 탐험</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p style="text-align:center;font-size:18px;">'
    '전개도를 찾고, 직접 만들고, 정육면체로 접어 보아요!'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 10. 학습 모드 선택
# ==========================================

mode = st.radio(
    "어떤 활동을 해 볼까요?",
    ["🔎 전개도 찾기", "✏️ 전개도 만들기"],
    horizontal=True
)


# ==========================================
# 11. 전개도 찾기
# ==========================================

if mode == "🔎 전개도 찾기":

    st.markdown(
        '<div class="sub-title">🔎 활동 1. 전개도 찾기</div>',
        unsafe_allow_html=True
    )

    st.info(
        "정육면체의 전개도는 정사각형 6개를 이어 붙인 모양이에요. "
        "접었을 때 6개의 면이 서로 겹치지 않고 정육면체가 되는지 살펴보세요."
    )

    example_index = st.selectbox(
        "확인할 전개도를 선택하세요.",
        range(len(EXAMPLES)),
        format_func=lambda i: EXAMPLES[i]["name"]
    )

    example = EXAMPLES[example_index]
    cells = example["cells"]

    correct, message = check_net(cells)

    st.markdown("### 선택한 전개도")

    # 2차원 전개도
    fig2 = go.Figure()

    for x, y in cells:
        fig2.add_shape(
            type="rect",
            x0=x, y0=y,
            x1=x+1, y1=y+1,
            fillcolor="#A8D8FF",
            line=dict(color="#2456A6", width=3)
        )

    fig2.update_layout(
        height=250,
        margin=dict(l=10, r=10, t=5, b=5),
        xaxis=dict(visible=False, range=[-1, 7]),
        yaxis=dict(visible=False, range=[-1, 6], scaleanchor="x"),
        paper_bgcolor="#F4F8FF",
        plot_bgcolor="#F4F8FF"
    )

    st.plotly_chart(fig2, use_container_width=True,
                    config={"displayModeBar": False})

    # 학생이 직접 판단
    answer = st.radio(
        "이 모양은 정육면체의 전개도일까요?",
        ["전개도이다", "전개도가 아니다"],
        horizontal=True,
        key=f"answer_{example_index}"
    )

    if st.button("정답 확인하기", use_container_width=True):

        student_answer = answer == "전개도이다"

        if student_answer == correct:
            st.success("정답이에요! 아주 잘했어요! 🎉")
        else:
            st.warning("다시 생각해 보세요. 접었을 때 면이 어떻게 되는지 살펴보아요.")

        st.info(message)

    st.divider()

    st.markdown("### 📦 접어 보는 과정 관찰하기")

    progress = st.slider(
        "슬라이더를 움직여 전개도를 접어 보세요.",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.02,
        key=f"find_slider_{example_index}"
    )

    st.caption(
        f"접힌 정도: {int(progress * 100)}%  "
        "(왼쪽은 펼쳐진 상태, 오른쪽은 접힌 상태)"
    )

    st.plotly_chart(
        draw_cube(cells, progress),
        use_container_width=True,
        config={
            "displayModeBar": False,
            "scrollZoom": False
        }
    )

    if progress == 1.0:
        if correct:
            st.success("정육면체가 완성되었어요!")
        else:
            st.warning(
                "면이 겹치거나 서로 다른 6개의 면을 만들지 못했어요. "
                "이 모양은 정육면체 전개도가 아니에요."
            )


# ==========================================
# 12. 전개도 만들기
# ==========================================

elif mode == "✏️ 전개도 만들기":

    st.markdown(
        '<div class="sub-title">✏️ 활동 2. 나만의 전개도 만들기</div>',
        unsafe_allow_html=True
    )

    st.info(
        "모눈에서 정사각형 6개를 선택해 보세요. "
        "서로 이어지도록 선택하고, 접었을 때 정육면체가 되는지 확인해 보세요."
    )

    SIZE = 6

    if "selected_cells" not in st.session_state:
        st.session_state.selected_cells = set()

    if "fold_progress" not in st.session_state:
        st.session_state.fold_progress = 0.0

    if "show_result" not in st.session_state:
        st.session_state.show_result = False

    selected = st.session_state.selected_cells

    st.markdown("### ① 정사각형 6개 선택하기")

    st.write(f"현재 선택한 칸: **{len(selected)} / 6개**")

    # 선택 및 해제
    grid_cols = st.columns(SIZE)

    for y in range(SIZE):

        for x in range(SIZE):

            is_selected = (x, y) in selected

            with grid_cols[x]:
                pass

            # 아래에서 좌표별 버튼 생성
            # 버튼은 모눈 형태를 유지하도록 별도 배치
        if y != SIZE - 1:
            pass

    for y in range(SIZE):
        cols = st.columns(SIZE)

        for x in range(SIZE):
            with cols[x]:
                cell = (x, y)
                active = cell in selected

                label = "🟦" if active else "⬜"

                if st.button(
                    label,
                    key=f"cell_{x}_{y}",
                    use_container_width=True
                ):

                    if cell in selected:
                        selected.remove(cell)

                    elif len(selected) < 6:
                        selected.add(cell)

                    else:
                        st.warning("정사각형은 6개까지만 선택할 수 있어요.")

                    st.session_state.show_result = False
                    st.session_state.fold_progress = 0.0
                    st.rerun()

    st.caption("🟦 선택한 칸 / ⬜ 선택하지 않은 칸")

    st.markdown("### ② 내가 만든 전개도 확인하기")

    if selected:

        # 선택한 칸의 모눈을 보여 주기
        fig = go.Figure()

        for x in range(SIZE + 1):
            fig.add_trace(go.Scatter(
                x=[x, x],
                y=[0, SIZE],
                mode="lines",
                line=dict(color="#B8C9DD", width=1),
                showlegend=False,
                hoverinfo="skip"
            ))

        for y in range(SIZE + 1):
            fig.add_trace(go.Scatter(
                x=[0, SIZE],
                y=[y, y],
                mode="lines",
                line=dict(color="#B8C9DD", width=1),
                showlegend=False,
                hoverinfo="skip"
            ))

        for x, y in selected:
            fig.add_shape(
                type="rect",
                x0=x, y0=y,
                x1=x+1, y1=y+1,
                fillcolor="#68A8FF",
                line=dict(color="#2456A6", width=3)
            )

        fig.update_layout(
            height=350,
            margin=dict(l=5, r=5, t=5, b=5),
            xaxis=dict(range=[0, SIZE], visible=False),
            yaxis=dict(
                range=[0, SIZE],
                visible=False,
                scaleanchor="x"
            ),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    else:
        st.write("먼저 정사각형을 선택해 주세요.")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("선택 모두 지우기", use_container_width=True):
            st.session_state.selected_cells = set()
            st.session_state.show_result = False
            st.session_state.fold_progress = 0.0
            st.rerun()

    with col2:
        if st.button("접어보기", type="primary",
                     use_container_width=True):

            if len(selected) != 6:
                st.error("정사각형을 정확히 6개 선택해 주세요.")

            elif not is_connected(selected):
                st.error("선택한 정사각형들이 모두 이어져 있어야 해요.")

            else:
                st.session_state.show_result = True
                st.session_state.fold_progress = 0.0
                st.rerun()

    # 접어 보기
    if st.session_state.show_result:

        st.divider()

        st.markdown("### ③ 정육면체로 접어 보기")

        valid, message = check_net(selected)

        st.write(
            "슬라이더를 오른쪽으로 움직이면서 "
            "각 면이 위쪽으로 접히는 모습을 관찰해 보세요."
        )

        progress = st.slider(
            "접는 정도",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.fold_progress,
            step=0.02,
            key="create_fold_slider"
        )

        st.session_state.fold_progress = progress

        st.plotly_chart(
            draw_cube(selected, progress),
            use_container_width=True,
            config={
                "displayModeBar": False,
                "scrollZoom": False
            }
        )

        if progress == 1.0:

            if valid:
                st.success(
                    "🎉 성공! 내가 만든 모양은 정육면체의 전개도예요!"
                )

            else:
                st.error(
                    "아쉽지만 정육면체가 만들어지지 않아요."
                )

                st.info(message)

                st.write(
                    "겹치는 면이 있는지, 서로 다른 방향의 "
                    "6개 면이 만들어지는지 생각해 보세요."
                )

st.divider()

st.markdown("""
<div style="text-align:center; color:#55708E;">
    수학 탐험가 여러분! 여러 가지 전개도를 직접 만들며
    정육면체의 비밀을 찾아보세요! 🧊
</div>
""", unsafe_allow_html=True)
