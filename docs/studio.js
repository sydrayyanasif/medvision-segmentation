"use strict";
const $ = (id) => document.getElementById(id),
  sum = (a) => a.reduce((a, b) => a + b, 0),
  fmt = (x) => x.toFixed(3);
addEventListener(
  "error",
  (e) => ($("error").textContent = e.message || "Unable to load resource"),
);
addEventListener(
  "unhandledrejection",
  (e) => ($("error").textContent = String(e.reason)),
);
function save(name, url) {
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
}
function csv(name, arr) {
  const keys = Object.keys(arr[0]),
    url = URL.createObjectURL(
      new Blob(
        [
          [
            keys.join(","),
            ...arr.map((r) => keys.map((k) => r[k]).join(",")),
          ].join("\n"),
        ],
        { type: "text/csv" },
      ),
    );
  save(name + ".csv", url);
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
const models = ["UNet", "GatedUNet"];
let cases,
  nets,
  serial = 0;
async function init() {
  ort.env.wasm.numThreads = 1;
  const r = await fetch("cases.bin");
  if (!r.ok) throw Error("Test data unavailable");
  cases = new Float32Array(await r.arrayBuffer());
  nets = await Promise.all(
    models.map((name) =>
      ort.InferenceSession.create(name + ".onnx", {
        executionProviders: ["wasm"],
      }),
    ),
  );
  await refresh();
}
async function predict(x) {
  return Promise.all(
    nets.map(
      async (net) =>
        (await net.run({ image: new ort.Tensor("float32", x, [1, 1, 64, 64]) }))
          .output.data,
    ),
  );
}
function paint(canvas, n, pixels) {
  canvas.width = canvas.height = n;
  let ctx = canvas.getContext("2d"),
    im = ctx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const c = pixels(i);
    if (typeof c === "number") im.data.fill(c * 255, i * 4, i * 4 + 3);
    else im.data.set(c, i * 4);
    im.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}

let preds, x, y, results;
for (const [j, title] of [
  "Input",
  "Reference",
  "U-Net",
  "Gated U-Net",
].entries())
  $("views").innerHTML +=
    '<figure><figcaption id="title' +
    j +
    '">' +
    title +
    '</figcaption><canvas width="64" height="64" id="im' +
    j +
    '"></canvas></figure>';
function render() {
  if (!preds) return;
  const t = +$("t").value,
    opacity = +$("opacity").value / 100,
    mode = $("view").value;
  $("cut").value = t.toFixed(2);
  $("alpha").value = Math.round(opacity * 100) + "%";
  const overlay = (i, c, a = opacity) =>
    c.map((v) => x[i] * 255 * (1 - a) + v * a);
  paint($("im0"), 64, (i) => x[i]);
  paint($("im1"), 64, (i) => (y[i] ? overlay(i, [63, 244, 135]) : x[i]));
  const blue = [36, 206, 255];
  results = preds.map((p, j) => {
    let tp = 0,
      fp = 0,
      fn = 0;
    $("title" + (2 + j)).textContent =
      mode === "diff"
        ? j
          ? "Absolute difference"
          : "Mean probability"
        : j
          ? "Gated U-Net"
          : "U-Net";
    paint($("im" + (2 + j)), 64, (i) => {
      const flag = p[i] >= t;
      if (flag) y[i] ? tp++ : fp++;
      else if (y[i]) fn++;
      if (mode === "error")
        return flag && !y[i]
          ? overlay(i, [255, 92, 42])
          : !flag && y[i]
            ? overlay(i, [255, 65, 202])
            : x[i];
      if (mode === "diff")
        return overlay(
          i,
          j ? [255, 197, 18] : blue,
          opacity *
            (j
              ? Math.abs(preds[0][i] - preds[1][i])
              : (preds[0][i] + preds[1][i]) / 2),
        );
      return overlay(
        i,
        blue,
        opacity * (mode === "prob" ? p[i] : Number(flag)),
      );
    });
    return {
      model: models[j],
      sample: +$("n").value - 1,
      threshold: t,
      Dice: (2 * tp) / (2 * tp + fp + fn || 1),
      IoU: tp / (tp + fp + fn || 1),
      Precision: tp / (tp + fp || 1),
      Recall: tp / (tp + fn || 1),
      FP: fp,
      FN: fn,
    };
  });
  $("metrics").innerHTML =
    "<table><tr><th></th><th>U-Net</th><th>Gated</th></tr>" +
    Object.keys(results[0])
      .slice(3)
      .map(
        (k) =>
          "<tr><th>" +
          k +
          "</th>" +
          results
            .map((r) => "<td>" + (k.length === 2 ? r[k] : fmt(r[k])) + "</td>")
            .join("") +
          "</tr>",
      )
      .join("") +
    "</table>";
  $("download").disabled = false;
}
async function refresh() {
  if (!nets) return;
  const j = +$("n").value - 1,
    v = ++serial;
  if (!$("library").children.length)
    for (let k = 0; k < 32; k++) {
      const b = document.createElement("button"),
        c = document.createElement("canvas");
      b.append(c, String(k + 1).padStart(2, "0"));
      b.onclick = () => change(k + 1);
      $("library").append(b);
      paint(c, 64, (i) => cases[k * 8192 + i]);
    }
  const input = cases.slice(j * 8192, j * 8192 + 4096);
  const z = await predict(input);
  if (v !== serial) return;
  x = input;
  y = cases.slice(j * 8192 + 4096, (j + 1) * 8192);
  preds = z.map((a) => a.map((v) => 1 / (1 + Math.exp(-v))));
  $("case").textContent = "Case " + String(j + 1).padStart(2, "0") + " / 32";
  Array.from($("library").children).forEach((b, k) =>
    b.setAttribute("aria-pressed", k === j),
  );
  $("probe").textContent = "Point at any image to read both probabilities.";
  render();
}
function change(i) {
  $("n").value = ((i + 31) % 32) + 1;
  refresh();
}
$("next").onclick = () => change(+$("n").value + 1);
$("prev").onclick = () => change(+$("n").value - 1);
$("n").oninput = refresh;
$("t").oninput = $("opacity").oninput = $("view").onchange = render;
$("download").onclick = () => csv("synthetic-" + $("n").value, results);
$("reset").onclick = () => {
  $("t").value = 0.5;
  $("opacity").value = 65;
  $("view").value = "mask";
  render();
};
for (const c of document.querySelectorAll("figure canvas"))
  c.onpointermove = (e) => {
    if (!preds) return;
    const r = c.getBoundingClientRect(),
      a = Math.min(63, Math.floor(((e.clientX - r.left) * 64) / r.width)),
      b = Math.min(63, Math.floor(((e.clientY - r.top) * 64) / r.height)),
      i = b * 64 + a;
    $("probe").textContent =
      "(" +
      a +
      ", " +
      b +
      ")   /   U-Net " +
      fmt(preds[0][i]) +
      "   /   Gated " +
      fmt(preds[1][i]) +
      "   /   Target " +
      y[i];
  };
init();
