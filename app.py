
import streamlit as st
import plotly.graph_objects as go
import numpy as np
from collections import deque

st.set_page_config(page_title="정육면체 전개도 탐험", layout="wide")

st.title("🧊 정육면체 전개도 탐험")
st.subheader("평면에서 입체로! 직접 접어 보아요.")
st.caption("초등학교 5학년 수학 | 성취기준 [6수03-04]")

# --------------------------------
# 전개도 접기 계산
# --------------------------------

def rotate(v, axis, angle):
    axis = np.array(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    v = np.array(v, dtype=float)
    return (
        v * np.cos(angle)
        + np.cross(axis, v) * np.sin(angle)
        + axis * np.dot(axis, v) * (1 - np.cos(angle))
    )


def get_faces(cells):
    cells = set(cells)
    if len(cells) != 6:
        return None

    root = next(iter(cells))
    # 각 면의 가로, 세로, 법선 방향
    info = {
        root: (
            np.array([1., 0., 0.]),
            np.array([0., 1., 0.]),
            np.array([0., 0., 1.])
        )
    }

    q = deque([root])
    while q:
        x, y = q.popleft()
        u, v, n = info[(x, y)]

        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nxt = (x + dx, y + dy)
            if nxt not in cells:
                continue

            if dx == 1:
                nu, nv, nn = -n, v, u
            elif dx == -1:
                nu, nv, nn = n, v, -u
            elif dy == 1:
                nu, nv, nn = u, -n, v
            else:
                nu, nv, nn = u, n, -v

            if nxt not in info:
                info[nxt] = (nu, nv, nn)
                q.append(nxt)

    if len(info) != 6:
        return None

    normals = [tuple(np.round(info[c][2]).astype(int)) for c in cells]
    return info, len(set(normals)) == 6


def make_figure(cells, angle):
    result = get_faces(cells)
    if result is None:
        return None

    info, valid = result
    t = np.radians(angle)
    fig = go.Figure()

    colors = [
        "#60A5FA", "#FBBF24", "#34D399",
        "#F472B6", "#A78BFA", "#FB923C"
    ]

    for i, (x, y) in enumerate(sorted(cells)):
        u, v, n = info[(x, y)]

        # 펼쳐진 상태에서 접힌 상태로 이동
        start = np.array([x, y, 0.])
        end = n * 0.5
        center = start * (1 - t / (np.pi / 2)) + end * (t / (np.pi / 2))

        # 면의 방향도 점차 회전
        flat_u = np.array([1., 0., 0.])
        flat_v = np.array([0., 1., 0.])

        uu = flat_u * (1 - t / (np.pi / 2)) + u * (t / (np.pi / 2))
        vv = flat_v * (1 - t / (np.pi / 2)) + v * (t / (np.pi / 2))

        uu /= np.linalg.norm(uu)
        vv /= np.linalg.norm(vv)

        corners = [
            center - uu/2 - vv/2,
            center + uu/2 - vv/2,
            center + uu/2 + vv/2,
            center - uu/2 + vv/2
        ]

        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        zs = [p[2] for p in corners]

        fig.add_trace(go.Mesh3d(
            x=xs, y=ys, z=zs,
            i=[0, 0], j=[1, 2], k=[2, 3],
            color=colors[i],
            opacity=0.95,
            flatshading=True,
            showscale=False,
            hoverinfo="skip"
        ))

        # 정사각형 테두리
        line = corners + [corners[0]]
        fig.add_trace(go.Scatter3d(
            x=[p[0] for p in line],
            y=[p[1] for p in line],
            z=[p[2] for p in line],
            mode="lines",
            line=dict(color="#263238", width=5),
            hoverinfo="skip",
            showlegend=False
        ))

    fig.update_layout(
        height=570,
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(visible=False, range=[-3.5, 3.5]),
            yaxis=dict(visible=False, range=[-3.5, 3.5]),
            zaxis=dict(visible=False, range=[-3.5, 3.5]),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.5, y=-2, z=1.5))
        ),
        showlegend=False
    )
    return fig, valid


def draw_net(cells):
    fig = go.Figure()
    for x, y in cells:
        fig.add_shape(
            type="rect",
            x0=x, y0=y, x1=x+1, y1=y+1,
            fillcolor="#60A5FA",
            line=dict(color="#1E3A8A", width=3)
        )
    fig.update_xaxes(visible=False, range=[
        min(x for x, y in cells)-1, max(x for x, y in cells)+2
    ])
    fig.update_yaxes(visible=False, range=[
        min(y for x, y in cells)-1, max(y for x, y in cells)+2
    ], scaleanchor="x")
    fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white"
    )
    return fig


# --------------------------------
# 예시 전개도
# --------------------------------

valid_net = {
    (0, 0), (1, 0), (2, 0),
    (1, 1), (1, 2), (1, 3)
}

invalid_net = {
    (0, 0), (1, 0), (2, 0),
    (0, 1), (1, 1), (2, 1)
}

tab1, tab2 = st.tabs(["🔎 전개도 찾기", "✏️ 전개도 만들기"])

with tab1:
    st.header("활동 1. 전개도일까요?")
    st.write("그림을 살펴보고 정육면체가 될 수 있는 전개도인지 생각해 봅시다.")

    examples = [
        ("그림 A", valid_net),
        ("그림 B", invalid_net)
    ]

    for name, cells in examples:
        with st.container(border=True):
            st.subheader(name)
            st.plotly_chart(draw_net(cells), use_container_width=True,
                            key=name)
            answer = get_faces(cells)[1]
            choice = st.radio(
                "정육면체의 전개도가 될까요?",
                ["전개도이다", "전개도가 아니다"],
                horizontal=True,
                key="answer_" + name
            )
            if st.button("정답 확인", key="check_" + name):
                if (choice == "전개도이다") == answer:
                    st.success("정답이에요! 참 잘했어요! 🎉")
                else:
                    st.info("다시 생각해 보세요. 면 6개가 겹치지 않고 정육면체를 만들 수 있는지 살펴봅시다.")

            if st.button("접어보기 " + name, key="fold_" + name):
                st.session_state["fold_example"] = name

            if st.session_state.get("fold_example") == name:
                angle = st.slider(
                    "접는 정도",
                    0, 90, 0, 5,
                    key="angle_" + name
                )
                result = make_figure(cells, angle)
                st.plotly_chart(result[0], use_container_width=True,
                                key="view_" + name)
                if not answer and angle == 90:
                    st.warning("면이 겹치거나 올바른 정육면체를 만들 수 없어요.")
                elif angle == 90:
                    st.success("정육면체가 완성되었어요!")

    st.info("💡 생각해 보기: 전개도를 접었을 때 어떤 면들이 서로 마주 보게 될까요?")


# --------------------------------
# 직접 전개도 만들기
# --------------------------------

with tab2:
    st.header("활동 2. 나만의 전개도를 만들어 봅시다!")
    st.write("아래 모눈에서 정사각형 6개를 선택하세요.")

    if "selected" not in st.session_state:
        st.session_state.selected = {
            (1, 1), (2, 1), (3, 1),
            (2, 2), (2, 3), (2, 4)
        }

    selected = st.session_state.selected

    cols = st.columns(5)
    for y in range(4, -1, -1):
        cols = st.columns(5)
        for x in range(5):
            with cols[x]:
                key = (x, y)
                is_on = key in selected
                if st.button(
                    "🟦" if is_on else "⬜",
                    key=f"cell_{x}_{y}",
                    use_container_width=True
                ):
                    if is_on:
                        selected.remove(key)
                    elif len(selected) < 6:
                        selected.add(key)
                    st.rerun()

    st.write(f"선택한 정사각형: **{len(selected)} / 6개**")
    st.plotly_chart(
        draw_net(selected) if selected else go.Figure(),
        use_container_width=True,
        key="my_net"
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 모두 지우기", use_container_width=True):
            st.session_state.selected = set()
            st.rerun()

    with c2:
        if st.button("📦 접어보기", type="primary",
                     use_container_width=True):
            if len(selected) != 6:
                st.warning("정사각형 6개를 선택해 주세요.")
            elif get_faces(selected) is None:
                st.warning("정사각형들이 서로 이어져 있어야 해요.")
            else:
                st.session_state.show_my_net = True

    if st.session_state.get("show_my_net", False):
        if len(selected) == 6 and get_faces(selected):
            result = get_faces(selected)
            if result[1]:
                st.success("면 6개가 서로 다른 방향을 향해요. 접어볼 수 있어요!")
            else:
                st.warning("접었을 때 면이 겹칠 수 있어요.")

            angle = st.slider(
                "📐 접는 각도",
                0, 90, 0, 5,
                key="my_angle"
            )
            result = make_figure(selected, angle)
            st.plotly_chart(
                result[0],
                use_container_width=True,
                key="my_cube"
            )
            if angle == 90:
                if result[1]:
                    st.success("완성! 정육면체가 되었어요! 🎉")
                else:
                    st.error("면이 겹쳐서 정육면체를 만들 수 없어요.")
        else:
            st.warning("연결된 정사각형 6개를 선택해 주세요.")

st.divider()
st.caption("수학 탐험을 마쳤나요? 전개도를 바꾸어 다시 도전해 보세요!")
