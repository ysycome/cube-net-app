import json
from collections import deque
import random

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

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
        margin=dict(l=12, r=12, t=12, b=12),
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
# 9. 브라우저 내 3D 접기 뷰어 (시점 100% 유지 + 잘림 방지)
# =====================================================

@st.cache_data
def build_fold_frames_data(cells_tuple, steps=21):
    cells = sorted(cells_tuple)
    local_vertices = [
        [-0.5, -0.5, 0],
        [0.5, -0.5, 0],
        [0.5, 0.5, 0],
        [-0.5, 0.5, 0]
    ]

    frames = []
    all_pts = []

    for s in range(steps):
        progress = s / (steps - 1)
        transforms = get_transforms(cells, progress)
        if transforms is None:
            frames.append([])
            continue

        step_faces = []
        for i, cell in enumerate(cells):
            if cell not in transforms:
                continue
            R, center = transforms[cell]
            vertices = np.array([
                center + R @ np.array(v)
                for v in local_vertices
            ])
            vertices[:, 0] *= -1
            vertices = vertices[[0, 3, 2, 1]]
            all_pts.append(vertices)

            step_faces.append({
                "x": vertices[:, 0].round(4).tolist(),
                "y": vertices[:, 1].round(4).tolist(),
                "z": vertices[:, 2].round(4).tolist(),
                "color": COLORS[i % len(COLORS)]
            })
        frames.append(step_faces)

    if not all_pts:
        bounds = {
            "x": [-2.5, 2.5],
            "y": [-2.5, 2.5],
            "z": [-2.5, 2.5]
        }
        return frames, bounds

    pts = np.vstack(all_pts)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = (mins + maxs) / 2
    radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
    half = max(radius * 1.15, 1.5)

    bounds = {
        "x": [float(center[0] - half), float(center[0] + half)],
        "y": [float(center[1] - half), float(center[1] + half)],
        "z": [float(center[2] - half), float(center[2] + half)]
    }
    return frames, bounds


def render_smooth_3d_viewer(
    cells,
    viewer_id="viewer",
    height=560,
    mode="explore",
    show_result_banner=False,
    answer=None,
    prediction=None,
    is_valid_net=None
):
    frames, bounds = build_fold_frames_data(tuple(sorted(cells)), steps=21)
    frames_json = json.dumps(frames)
    bounds_json = json.dumps(bounds)

    result_text = ""
    result_bg = "#eef6ff"
    result_border = "#90caf9"
    result_color = "#1e3a8a"

    if show_result_banner:
        if mode == "make":
            if is_valid_net:
                result_text = "정육면체로 접을 수 있는 전개도입니다!"
                result_bg = "#ecfdf5"
                result_border = "#6ee7b7"
                result_color = "#065f46"
            else:
                result_text = "이 전개도는 정육면체로 접을 수 없습니다."
                result_bg = "#fffbeb"
                result_border = "#fcd34d"
                result_color = "#92400e"
        elif answer is not None:
            net_text = (
                "이 전개도는 정육면체가 되는 전개도입니다."
                if answer
                else "이 전개도는 정육면체가 되지 않는 전개도입니다."
            )
            if prediction is not None:
                match_text = "예상과 같아요! " if prediction == answer else "예상과 달라요. "
            else:
                match_text = ""
            result_text = f"{match_text}{net_text}"
            if answer:
                result_bg = "#ecfdf5"
                result_border = "#6ee7b7"
                result_color = "#065f46"
            else:
                result_bg = "#fffbeb"
                result_border = "#fcd34d"
                result_color = "#92400e"

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
      <style>
        body {{
          margin: 0;
          padding: 0;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          overflow: hidden;
        }}
        .wrap {{
          width: 100%;
          box-sizing: border-box;
        }}
        .slider-row {{
          display: flex;
          align-items: center;
          padding: 6px 4px 4px 4px;
        }}
        input[type=range] {{
          width: 100%;
          accent-color: #ef4444;
          cursor: pointer;
          height: 6px;
        }}
        .result-banner {{
          display: none;
          margin: 6px 4px 0 4px;
          padding: 10px 14px;
          border-radius: 8px;
          font-size: 14px;
          font-weight: 600;
          background: {result_bg};
          border: 1px solid {result_border};
          color: {result_color};
        }}
        #plot-{viewer_id} {{
          width: 100%;
          height: {height}px;
        }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="slider-row">
          <input id="slider-{viewer_id}" type="range" min="0" max="20" step="1" value="0" />
        </div>
        <div id="result-{viewer_id}" class="result-banner">{result_text}</div>
        <div id="plot-{viewer_id}"></div>
      </div>

      <script>
        const frames = {frames_json};
        const bounds = {bounds_json};
        const showResult = {"true" if show_result_banner else "false"};
        const plotEl = document.getElementById("plot-{viewer_id}");
        const sliderEl = document.getElementById("slider-{viewer_id}");
        const resultEl = document.getElementById("result-{viewer_id}");

        function makeTraces(stepIdx) {{
          const faces = frames[stepIdx] || [];
          const traces = [];
          for (let i = 0; i < faces.length; i++) {{
            const f = faces[i];
            traces.push({{
              type: "mesh3d",
              x: f.x,
              y: f.y,
              z: f.z,
              i: [0, 0],
              j: [1, 2],
              k: [2, 3],
              color: f.color,
              opacity: 0.72,
              flatshading: true,
              showscale: false,
              hoverinfo: "skip"
            }});
            traces.push({{
              type: "scatter3d",
              x: [f.x[0], f.x[1], f.x[2], f.x[3], f.x[0]],
              y: [f.y[0], f.y[1], f.y[2], f.y[3], f.y[0]],
              z: [f.z[0], f.z[1], f.z[2], f.z[3], f.z[0]],
              mode: "lines",
              line: {{ color: "#333333", width: 5 }},
              hoverinfo: "skip",
              showlegend: false
            }});
          }}
          return traces;
        }}

        const layout = {{
          height: {height},
          margin: {{ l: 0, r: 0, t: 0, b: 0 }},
          showlegend: false,
          uirevision: "lock-camera-{viewer_id}",
          scene: {{
            uirevision: "lock-camera-{viewer_id}",
            dragmode: "orbit",
            aspectmode: "cube",
            domain: {{ x: [0, 1], y: [0, 1] }},
            xaxis: {{ visible: false, range: bounds.x }},
            yaxis: {{ visible: false, range: bounds.y }},
            zaxis: {{ visible: false, range: bounds.z }},
            camera: {{
              projection: {{ type: "orthographic" }},
              center: {{ x: 0, y: 0, z: 0 }},
              eye: {{ x: 1.55, y: 1.55, z: 0.85 }}
            }}
          }}
        }};

        Plotly.newPlot(plotEl, makeTraces(0), layout, {{
          displayModeBar: false,
          scrollZoom: false,
          responsive: true
        }});

        sliderEl.addEventListener("input", () => {{
          const idx = parseInt(sliderEl.value, 10);
          const nextTraces = makeTraces(idx);
          Plotly.react(plotEl, nextTraces, {{
            ...plotEl.layout,
            uirevision: "lock-camera-{viewer_id}",
            scene: {{
              ...plotEl.layout.scene,
              uirevision: "lock-camera-{viewer_id}",
              camera: plotEl._fullLayout.scene._scene.getCamera()
            }}
          }}, {{
            displayModeBar: false,
            scrollZoom: false,
            responsive: true
          }});

          if (showResult) {{
            resultEl.style.display = idx === 20 ? "block" : "none";
          }}
        }});
      </script>
    </body>
    </html>
    """
    extra_h = 90 if show_result_banner else 45
    components.html(html_code, height=height + extra_h, scrolling=False)


# =====================================================
# 10. 세션 상태
# =====================================================

if "examples" not in st.session_state:
    st.session_state.examples = prepare_examples()

if "selected_example" not in st.session_state:
    st.session_state.selected_example = None

if "explored_examples" not in st.session_state:
    st.session_state.explored_examples = set()

if "predictions" not in st.session_state:
    st.session_state.predictions = {}

if "make_cells" not in st.session_state:
    st.session_state.make_cells = set()

if "make_ready" not in st.session_state:
    st.session_state.make_ready = False


# =====================================================
# 11. 최상단 헤더 + 탭 구성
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
                        st.rerun()

    else:

        index = st.session_state.selected_example
        shape, answer = st.session_state.examples[index]
        current_pred = st.session_state.predictions.get(index)

        st.subheader(f"{index + 1}번 전개도 탐구")

        left, right = st.columns([1, 1.2], gap="large")

        with left:

            st.subheader("① 예상하기")

            st.info("이 전개도를 접으면 정육면체가 될까요?")

            st.plotly_chart(
                draw_net(shape, height=300),
                use_container_width=True,
                config=PLOT_CONFIG,
                key=f"selected_net_{index}"
            )

            yes_active = current_pred is True
            no_active = current_pred is False

            st.markdown(
                f"""
                <style>
                .st-key-pred_yes_box_{index} button {{
                    background-color: {"#e53935" if yes_active else "#f8fafc"} !important;
                    border-color: {"#b71c1c" if yes_active else "#cbd5e1"} !important;
                    color: {"#ffffff" if yes_active else "#1e293b"} !important;
                    font-weight: {"700" if yes_active else "500"} !important;
                }}
                .st-key-pred_no_box_{index} button {{
                    background-color: {"#e53935" if no_active else "#f8fafc"} !important;
                    border-color: {"#b71c1c" if no_active else "#cbd5e1"} !important;
                    color: {"#ffffff" if no_active else "#1e293b"} !important;
                    font-weight: {"700" if no_active else "500"} !important;
                }}
                </style>
                """,
                unsafe_allow_html=True
            )

            btn_yes, btn_no = st.columns(2, gap="small")

            with btn_yes:
                with st.container(key=f"pred_yes_box_{index}"):
                    if st.button(
                        "된다",
                        key=f"pred_yes_{index}",
                        use_container_width=True
                    ):
                        st.session_state.predictions[index] = True
                        st.rerun()

            with btn_no:
                with st.container(key=f"pred_no_box_{index}"):
                    if st.button(
                        "되지 않는다",
                        key=f"pred_no_{index}",
                        use_container_width=True
                    ):
                        st.session_state.predictions[index] = False
                        st.rerun()

        with right:

            st.subheader("② 접어보기")

            render_smooth_3d_viewer(
                shape,
                viewer_id=f"explore_{index}",
                height=520,
                mode="explore",
                show_result_banner=True,
                answer=answer,
                prediction=current_pred
            )


# =====================================================
# TAB 2. 전개도 만들기
# =====================================================

with tab2:

    st.subheader(
        "정사각형 6개를 선택하여 전개도를 만들어 봅시다."
    )

    left, right = st.columns([1, 1.2], gap="large")

    with left:

        st.subheader("① 정사각형 선택하기")

        st.info("모눈에서 정사각형 6개를 선택해 주세요.")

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

        if len(st.session_state.make_cells) == 6 and is_connected(st.session_state.make_cells):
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

            make_cells_sorted = sorted(st.session_state.make_cells)
            render_smooth_3d_viewer(
                make_cells_sorted,
                viewer_id="make_view",
                height=520,
                mode="make",
                show_result_banner=True,
                is_valid_net=is_cube_net(make_cells_sorted)
            )
