(() => {
  const graph = document.getElementById("{plot_id}");
  let settings = graph.layout.meta.cameraPreview;
  const subtract = (a, b) => a.map((x, i) => x - b[i]);
  const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
  const cross = ([ax, ay, az], [bx, by, bz]) =>
    [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];

  const controls = document.createElement("fieldset");
  controls.style.cssText = "display:flex;flex-wrap:wrap;gap:12px 20px;align-items:center;margin:12px;padding:10px 14px;border:1px solid #cbd5e1;border-radius:8px;font:14px system-ui;color:#17263b";
  controls.innerHTML = `
    <legend>가상 카메라 위치 (m)</legend>
    <label>X <input type="range" min="-1" max="1" step="any"><output></output></label>
    <label>Y <input type="range" min="-1" max="1" step="any"><output></output></label>
    <label>Z <input type="range" min="0.4" max="2.2" step="any"><output></output></label>
    <button type="button" data-reset>계산 위치로 돌아가기</button>
    <button type="button" data-recalculate hidden>Python으로 재계산</button>
    <span role="status" style="flex-basis:100%"></span>
  `;
  graph.before(controls);
  const sliders = [...controls.querySelectorAll("input")];
  const outputs = [...controls.querySelectorAll("output")];
  const status = controls.querySelector("[role=status]");
  const reset = controls.querySelector("[data-reset]");
  const recalculate = controls.querySelector("[data-recalculate]");
  recalculate.hidden = !settings.recalculateUrl;

  function syncSliders() {
    sliders.forEach((slider, i) => { slider.value = settings.initial[i]; });
    outputs.forEach((output, i) => { output.value = settings.initial[i].toFixed(2); });
  }

  const sliderPosition = () => sliders.map(input => Number(input.value));

  function project(position) {
    const { vertices, faces, intrinsics, rotation, imageSize: [width, height] } = settings;
    const points = vertices.map(vertex => rotation.map(axis => dot(axis, subtract(vertex, position))));
    const center = points[0].map((_, i) => points.reduce((sum, point) => sum + point[i], 0) / points.length);
    const pixels = points.map(point => {
      if (point[2] <= 0) return null;
      const [u, v, w] = intrinsics.map(row => dot(row, point));
      return [u / w, v / w];
    });
    const visible = new Set();
    const edges = new Map();
    for (const face of faces) {
      const [a, b, c] = face.map(i => points[i]);
      const normal = cross(subtract(b, a), subtract(c, a));
      const sign = dot(normal, subtract(a, center)) < 0 ? -1 : 1;
      if (sign * dot(normal, a) >= 0) continue;
      face.forEach((index, i) => {
        visible.add(index);
        const pair = [index, face[(i + 1) % face.length]].sort((j, k) => j - k);
        edges.set(pair.join(","), pair);
      });
    }
    const segments = [];
    for (const [a, b] of edges.values()) {
      if (pixels[a] && pixels[b]) segments.push(pixels[a], pixels[b], [null, null]);
    }
    const markers = [...visible].map(i => pixels[i]).filter(pixel =>
      pixel && pixel[0] >= -0.5 && pixel[0] <= width - 0.5
            && pixel[1] >= -0.5 && pixel[1] <= height - 0.5
    );
    return [segments, markers];
  }

  let pending;
  let previewTask;
  function update(position) {
    pending = position;
    if (!previewTask) {
      previewTask = renderPending().finally(() => { previewTask = null; });
    }
    return previewTask;
  }

  async function renderPending() {
    while (pending) {
      const current = pending;
      pending = null;
      const { initial, traces } = settings;
      const moved = current.some((value, i) => Math.abs(value - initial[i]) > 1e-9);
      outputs.forEach((output, i) => { output.value = current[i].toFixed(2); });
      status.textContent = moved
        ? "카메라 미리보기. 이동·복원 결과는 마지막으로 계산한 카메라 위치 기준입니다."
        : "이동·복원 결과와 카메라 위치가 일치합니다.";
      const [segments, markers] = project(current);
      const xyz = ["x", "y", "z"].map((_, axis) => traces.camera.map(trace =>
        trace.offsets.map(point => point[axis] + current[axis])
      ));
      await Plotly.restyle(graph, {x: xyz[0], y: xyz[1], z: xyz[2]}, traces.camera.map(trace => trace.index));
      await Plotly.restyle(graph, {
        x: [segments.map(p => p[0]), markers.map(p => p[0])],
        y: [segments.map(p => p[1]), markers.map(p => p[1])],
      }, [traces.edges, traces.vertices]);
      const detectionOverlays = [traces.detections, traces.anchors].filter(Number.isInteger);
      if (detectionOverlays.length) {
        await Plotly.restyle(graph, {visible: !moved}, detectionOverlays);
      }
    }
  }

  sliders.forEach(slider => slider.addEventListener("input", () => update(sliderPosition())));
  reset.addEventListener("click", () => {
    syncSliders();
    update(settings.initial);
  });
  recalculate.addEventListener("click", async () => {
    const position = sliderPosition();
    for (const control of [...sliders, reset, recalculate]) control.disabled = true;
    try {
      await previewTask;
      status.textContent = "Python에서 이동과 스케일을 다시 계산하는 중입니다…";
      const response = await fetch(settings.recalculateUrl, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(position),
      });
      if (!response.ok) throw new Error(await response.text());
      const figure = await response.json();
      await Plotly.react(graph, figure.data, figure.layout, {responsive: true});
      settings = figure.layout.meta.cameraPreview;
      syncSliders();
      status.textContent = "새 카메라 위치에서 Python 계산을 완료했습니다.";
    } catch (error) {
      status.textContent = "재계산 실패: " + error.message;
    } finally {
      for (const control of [...sliders, reset, recalculate]) control.disabled = false;
    }
  });

  syncSliders();
  status.textContent = settings.recalculateUrl
    ? "위치를 조절한 뒤 Python으로 재계산을 누르세요."
    : "파일 미리보기 모드입니다. Python 재계산은 --serve로 실행하세요.";
})();
