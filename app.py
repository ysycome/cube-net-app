
import streamlit as st
import plotly.graph_objects as go
import numpy as np
from collections import deque

# --------------------------------
# 기본 설정
# --------------------------------
st.set_page_config(
    page_title="정육면체 전개도 탐험",
    page_icon="🧊",
    layout="wide"
)

st.title("🧊 정육면체 전개도 탐험")
st.subheader("전개도를 접으면 어떤 모양이 될까요?")

st.markdown("""
**학습 목표:** 정육면체의 전개도를 접어 보며
6개의 정사각형이 정육면체의 각 면이 되는 것을 이해해 봅시다!
""")

st.divider()

# --------------------------------
# 전개도 데이터
# --------------------------------
nets = {
    "기본 전개도": [
        (0, 0), (1, 0), (-1, 0),
        (0, 1), (0, -1), (0, 2)
    ],
    "계단 모양 전개도": [
        (0, 0), (1, 0), (2, 0),
        (1, 1), (2, 1), (2, 2)
    ],
    "잘못된 전개도 ①": [
        (0, 0), (1, 0), (2, 0),
        (0, 1), (1, 1), (2, 1)
    ],
    "잘못된 전개도 ②": [
        (0, 0), (1, 0), (2, 0),
        (3, 0), (4, 0), (5, 0)
    ],
    "잘못된 전개도 ③": [
        (0, 0), (1, 0), (2, 0),
        (3, 0), (1, 1), (1, 2)
    ]
}

# --------------------------------
# 3차원 벡터 계산
# --------------------------------
def add(a, b):
    return np.array(a, dtype=float) + np.array(b, dtype=float)

def scale(a, s):
    return np.array(a, dtype=float) * s

def get_folded_faces(cells):
    """전개도의 각 면이 접힌 뒤 놓일 위치 계산"""

    cells = set(cells)
    start = next(iter(cells))

    # 각 면의 중심, 오른쪽 방향, 위쪽 방향, 바깥쪽 방향
    basis = {
        start: (
            np.array([0., 0., 0.]),
            np.array([1., 0., 0.]),
            np.array([0., 1., 0.]),
            np.array([0., 0., 1.])
        )
    }

    queue = deque([start])

    directions = [
        (1, 0), (-1, 0), (0, 1), (0, -1)
    ]

    while queue:
        cell = queue.popleft()
        C, U, V, N = basis[cell]

        for dx, dy in directions:
            neighbor = (cell[0] + dx, cell[1] + dy)

            if neighbor not in cells:
                continue

            if neighbor in basis:
                continue

            if dx == 1:
                newU, newV, newN = -N, V, U
                newC = C + 0.5 * U + 0.5 * newU

            elif dx == -1:
                newU, newV, newN = N, V, -U
                newC = C - 0.5 * U - 0.5 * newU

            elif dy == 1:
                newU, newV, newN = U, -N, V
                newC = C + 0.5 * V + 0.5 * newV

            else:
                newU, newV, newN = U, N, -V
                newC = C - 0.5 * V - 0.5 * newV

            basis[neighbor] = (newC, newU, newV, newN)
            queue.append(neighbor)

    # 6개의 면이 서로 다른 방향을 향하는지 확인
    if len(basis) != 6:
        return None

    normals = []
    for C, U, V, N in basis.values():
        normals.append(tuple(np.round(N).astype(int)))

    if len(set(normals)) != 6:
        return None

    return basis


# --------------------------------
# 2차원 전개도 그리기
# --------------------------------
def draw_net(cells):
    fig = go.Figure()

    colors = [
        "#A8D8EA", "#AAE3B5", "#FFE29A",
        "#F7B7A3", "#C9B6E4", "#F5C2E7"
    ]

    for i, (x, y) in enumerate(cells):
        fig.add_shape(
            type="rect",
            x0=x - 0.5, y0=y - 0.5,
            x1=x + 0.5, y1=y + 0.5,
            fillcolor=colors[i % 6],
            line=dict(color="#334155", width=3)
        )

        fig.add_annotation(
            x=x, y=y,
            text=str(i + 1),
            showarrow=False,
            font=dict(size=23, color="#243247")
        )

    fig.update_layout(
        title="📄 정육면체의 전개도",
        xaxis=dict(visible=False, scaleanchor="y"),
        yaxis=dict(visible=False),
        height=400,
        showlegend=False,
        margin=dict(l=20, r=20, t=55, b=20)
    )

    return fig


# --------------------------------
# 3차원 접기 그림
# --------------------------------
def draw_cube_net(cells, fold):
    basis = get_folded_faces(cells)

    if basis is None:
        return None

    fig = go.Figure()

    colors = [
        "#A8D8EA", "#AAE3B5", "#FFE29A",
        "#F7B7A3", "#C9B6E4", "#F5C2E7"
    ]

    for i, cell in enumerate(cells):
        C, U, V, N = basis[cell]
        x, y = cell

        # 평면에 펼쳐진 면의 꼭짓점
        flat = [
            np.array([x-0.5, y-0.5, 0.]),
            np.array([x+0.5, y-0.5, 0.]),
            np.array([x+0.5, y+0.5, 0.]),
            np.array([x-0.5, y+0.5, 0.])
        ]

        # 접힌 상태의 면의 꼭짓점
        folded = [
            C - 0.5*U - 0.5*V,
            C + 0.5*U - 0.5*V,
            C + 0.5*U + 0.5*V,
            C - 0.5*U + 0.5*V
        ]

        # 접기 정도에 따른 중간 위치
        vertices = [
            flat[j] * (1-fold) + folded[j] * fold
            for j in range(4)
        ]

        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]
        zs = [v[2] for v in vertices]

        fig.add_trace(go.Mesh3d(
            x=xs,
            y=ys,
            z=zs,
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color=colors[i % 6],
            opacity=0.95,
            flatshading=True,
            showscale=False,
            hovertext=f"{i+1}번째 면",
            hoverinfo="text"
        ))

        # 각 면의 테두리
        fig.add_trace(go.Scatter3d(
            x=xs + [xs[0]],
            y=ys + [ys[0]],
            z=zs + [zs[0]],
            mode="lines",
            line=dict(color="#263445", width=5),
            showlegend=False,
            hoverinfo="skip"
        ))

        # 면의 번호
        center = np.mean(vertices, axis=0)
        fig.add_trace(go.Scatter3d(
            x=[center[0]],
            y=[center[1]],
            z=[center[2] + 0.015],
            mode="text",
            text=[str(i+1)],
            textfont=dict(size=16, color="#263445"),
            showlegend=False,
            hoverinfo="skip"
        ))

    fig.update_layout(
        title="🧊 전개도를 접어 보세요!",
        height=480,
        margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(
            xaxis=dict(visible=False, range=[-2.5, 2.5]),
            yaxis=dict(visible=False, range=[-2.5, 2.5]),
            zaxis=dict(visible=False, range=[-2.5, 2.5]),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.7, y=1.7, z=1.4))
        )
    )

    return fig


# --------------------------------
# 메뉴
# --------------------------------
menu = st.radio(
    "무엇을 해 볼까요?",
    ["전개도 접어 보기", "전개도 판별 퀴즈"],
    horizontal=True
)

st.divider()

# --------------------------------
# 활동 1. 전개도 접어 보기
# --------------------------------
if menu == "전개도 접어 보기":

    st.subheader("🔍 활동 1. 전개도를 접어 보아요!")

    selected = st.selectbox(
        "전개도를 선택하세요.",
        ["기본 전개도", "계단 모양 전개도"]
    )

    cells = nets[selected]
    basis = get_folded_faces(cells)

    left, right = st.columns(2)

    with left:
        st.plotly_chart(
            draw_net(cells),
            use_container_width=True
        )

    with right:
        st.markdown("### 접기 조절하기")

        fold = st.slider(
            "접기 정도를 조절해 보세요!",
            min_value=0,
            max_value=100,
            value=0,
            step=10
        )

        st.plotly_chart(
            draw_cube_net(cells, fold / 100),
            use_container_width=True,
            key="fold_view"
        )

    if fold == 0:
        st.info("아직 펼쳐져 있어요. 슬라이더를 움직여 보세요!")

    elif fold < 100:
        st.info("면들이 조금씩 올라오고 있어요! 계속 접어 볼까요?")

    else:
        st.success("🎉 완성! 6개의 면이 모여 정육면체가 되었어요!")

    if st.button("처음부터 다시 펼치기"):
        st.rerun()

    st.markdown("""
    **생각해 보기 💡**
    - 정육면체를 만들려면 면이 몇 개 필요할까요?
    - 전개도를 접으면 서로 마주 보는 면은 어떻게 될까요?
    """)

# --------------------------------
# 활동 2. 전개도 판별 퀴즈
# --------------------------------
else:

    st.subheader("📝 활동 2. 정육면체 전개도 찾기!")

    st.write(
        "다음 전개도 중에서 접었을 때 정육면체가 되는 것을 찾아보세요."
    )

    quiz_names = [
        "기본 전개도",
        "계단 모양 전개도",
        "잘못된 전개도 ①",
        "잘못된 전개도 ②",
        "잘못된 전개도 ③"
    ]

    for i, name in enumerate(quiz_names):
        with st.expander(f"전개도 {i+1}번 확인하기"):
            st.plotly_chart(
                draw_net(nets[name]),
                use_container_width=True,
                key=f"quiz_{i}"
            )

    answer = st.multiselect(
        "정육면체가 되는 전개도를 모두 선택하세요.",
        options=quiz_names
    )

    if st.button("정답 확인하기"):
        correct = [
            name for name in quiz_names
            if get_folded_faces(nets[name]) is not None
        ]

        if set(answer) == set(correct):
            st.success("🎉 정답입니다! 정말 잘했어요!")
            st.balloons()
        else:
            st.error("아쉽지만 다시 생각해 보세요!")
            st.write("힌트: 정육면체는 서로 다른 방향을 향하는 6개의 면이 필요해요.")

        with st.expander("정답과 해설 보기"):
            st.write("정답:", ", ".join(correct))
            st.write(
                "정육면체의 6개 면은 서로 겹치지 않고 "
                "각각 다른 방향을 향해야 해요."
            )

st.divider()

st.markdown("""
### ⭐ 오늘의 학습 정리

1. 정육면체는 정사각형 6개로 이루어져 있어요.
2. 전개도는 정육면체의 면을 잘라 평면 위에 펼친 모양이에요.
3. 모든 6개의 정사각형 배열이 정육면체의 전개도가 되는 것은 아니에요.

**참 잘했어요! 정육면체 전개도 탐험을 완료했어요! 👏**
""")
