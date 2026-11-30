import plotly.graph_objects as go

# x, y, z 방향 길이
length, width, height = 4, 2, 3

vertices = [
    (0, 0, 0),
    (length, 0, 0),
    (length, width, 0),
    (0, width, 0),
    (0, 0, height),
    (length, 0, height),
    (length, width, height),
    (0, width, height),
]

# 튜플 하나가 삼각형 하나를 나타냅니다.
triangles = [
    (0, 2, 1), (0, 3, 2),  # 바닥
    (4, 5, 6), (4, 6, 7),  # 윗면
    (0, 1, 5), (0, 5, 4),  # 앞면
    (1, 2, 6), (1, 6, 5),  # 오른쪽
    (2, 3, 7), (2, 7, 6),  # 뒷면
    (3, 0, 4), (3, 4, 7),  # 왼쪽
]

x, y, z = zip(*vertices)
i, j, k = zip(*triangles)

fig = go.Figure(go.Mesh3d(
    x=x, y=y, z=z,
    i=i, j=j, k=k,
    color="royalblue",
    flatshading=True,
))

fig.update_layout(scene_aspectmode="data")
fig.write_html("cuboid.html", auto_open=True)