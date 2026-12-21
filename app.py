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
            dragmode="orbit",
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
