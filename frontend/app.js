"use strict";

const $ = (id) => document.getElementById(id);
const drawing = $("drawingCanvas");
const ctx = drawing.getContext("2d", {willReadFrequently: true});
const preview = $("mnistPreview");
const previewCtx = preview.getContext("2d");
const image = $("uploadedImage");
let mode = "draw";
let isDrawing = false;
let hasInk = false;
let uploadedBitmap = null;

function clearDrawing() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, drawing.width, drawing.height);
  hasInk = false;
  renderPreview(new Float32Array(784));
  clearResult();
}
function clearResult() {
  $("prediction").textContent = "—";
  $("prediction").classList.add("empty");
  $("confidence").textContent = "Результат появится здесь";
  $("latency").textContent = "—";
  displayProbabilities(Array(10).fill(0), -1);
}
function message(text, isOk = false) {
  $("message").textContent = text;
  $("message").classList.toggle("ok", isOk);
}
function canvasCoords(event) {
  const rect = drawing.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * drawing.width / rect.width,
    y: (event.clientY - rect.top) * drawing.height / rect.height
  };
}
function startDrawing(event) {
  if (mode !== "draw") return;
  event.preventDefault();
  drawing.setPointerCapture(event.pointerId);
  isDrawing = true;
  const p = canvasCoords(event);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.arc(p.x, p.y, Number($("brushRange").value) / 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  hasInk = true;
  message("");
}
function moveDrawing(event) {
  if (!isDrawing) return;
  event.preventDefault();
  const p = canvasCoords(event);
  ctx.lineWidth = Number($("brushRange").value);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#ffffff";
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
}
function stopDrawing(event) {
  if (!isDrawing) return;
  isDrawing = false;
  ctx.closePath();
  if (drawing.hasPointerCapture(event.pointerId)) drawing.releasePointerCapture(event.pointerId);
  try { renderPreview(preprocess()); } catch (_) { /* incomplete drawing */ }
}

drawing.addEventListener("pointerdown", startDrawing);
drawing.addEventListener("pointermove", moveDrawing);
drawing.addEventListener("pointerup", stopDrawing);
drawing.addEventListener("pointercancel", stopDrawing);
$("clearBtn").addEventListener("click", () => {clearDrawing(); message("");});

function selectMode(newMode) {
  mode = newMode;
  const drawMode = mode === "draw";
  $("drawPane").hidden = !drawMode;
  $("uploadPane").hidden = drawMode;
  $("drawTab").classList.toggle("active", drawMode);
  $("uploadTab").classList.toggle("active", !drawMode);
  $("drawTab").setAttribute("aria-selected", String(drawMode));
  $("uploadTab").setAttribute("aria-selected", String(!drawMode));
  clearResult(); message("");
  try {renderPreview(preprocess());} catch (_) {renderPreview(new Float32Array(784));}
}
$("drawTab").addEventListener("click", () => selectMode("draw"));
$("uploadTab").addEventListener("click", () => selectMode("upload"));

async function loadFile(file) {
  if (!file) return;
  if (!/^image\/(png|jpeg|webp|bmp)$/.test(file.type)) {
    message("Поддерживаются PNG, JPG, WEBP и BMP."); return;
  }
  if (file.size > 12 * 1024 * 1024) {
    message("Слишком большой файл (максимум 12 МБ)."); return;
  }
  try {
    const bmp = await createImageBitmap(file);
    if (uploadedBitmap) uploadedBitmap.close();
    uploadedBitmap = bmp;
    if (image.dataset.url) URL.revokeObjectURL(image.dataset.url);
    const url = URL.createObjectURL(file);
    image.dataset.url = url;
    image.src = url;
    $("fileName").textContent = file.name;
    $("uploadPreview").hidden = false;
    message(""); clearResult();
    renderPreview(preprocess());
  } catch (error) {
    message("Не удалось прочитать изображение: " + error.message);
  }
}
$("fileInput").addEventListener("change", (e) => loadFile(e.target.files[0]));
const dropzone = $("dropzone");
dropzone.addEventListener("dragover", (e) => {e.preventDefault(); dropzone.classList.add("drag-over");});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
dropzone.addEventListener("drop", (e) => {e.preventDefault(); dropzone.classList.remove("drag-over"); loadFile(e.dataTransfer.files[0]);});

// Convert either canvas or photo to white digit on black background,
// crop ink, fit it inside a 20x20 region, center by intensity centroid.
function preprocess() {
  if (mode === "draw" && !hasInk) throw new Error("Нарисуй цифру перед распознаванием.");
  if (mode === "upload" && !uploadedBitmap) throw new Error("Сначала загрузи изображение цифры.");

  const src = document.createElement("canvas");
  const maxSide = 512;
  const inputW = mode === "draw" ? drawing.width : uploadedBitmap.width;
  const inputH = mode === "draw" ? drawing.height : uploadedBitmap.height;
  const scale = Math.min(1, maxSide / Math.max(inputW, inputH));
  src.width = Math.max(1, Math.round(inputW * scale));
  src.height = Math.max(1, Math.round(inputH * scale));
  const sctx = src.getContext("2d", {willReadFrequently: true});
  sctx.fillStyle = "#ffffff";
  sctx.fillRect(0, 0, src.width, src.height);
  sctx.drawImage(mode === "draw" ? drawing : uploadedBitmap, 0, 0, src.width, src.height);
  const {data} = sctx.getImageData(0, 0, src.width, src.height);
  const w = src.width, h = src.height;
  const gray = new Float32Array(w * h);
  let borderSum = 0, borderN = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = y * w + x, i = p * 4;
      const v = (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) / 255;
      gray[p] = v;
      if (x < w * .05 || x >= w * .95 || y < h * .05 || y >= h * .95) {
        borderSum += v; borderN++;
      }
    }
  }
  const lightBackground = mode === "upload" && borderSum / Math.max(borderN, 1) > .5;
  const ink = new Float32Array(w * h);
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      // Remove near-background noise; retain antialiasing for smooth resizing.
      let intensity = lightBackground ? 1 - gray[p] : gray[p];
      intensity = Math.max(0, Math.min(1, (intensity - .10) / .90));
      ink[p] = intensity;
      if (intensity > .17) {
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      }
    }
  }
  if (maxX < minX || maxY < minY) throw new Error("Не удалось найти цифру. Сделай её крупнее и контрастнее.");
  const croppedW = maxX - minX + 1, croppedH = maxY - minY + 1;
  const factor = 20 / Math.max(croppedW, croppedH);
  const scaledW = Math.max(1, Math.round(croppedW * factor));
  const scaledH = Math.max(1, Math.round(croppedH * factor));
  const crop = document.createElement("canvas");
  crop.width = croppedW; crop.height = croppedH;
  const cropCtx = crop.getContext("2d");
  const cropData = cropCtx.createImageData(croppedW, croppedH);
  for (let y = 0; y < croppedH; y++) {
    for (let x = 0; x < croppedW; x++) {
      const v = Math.round(ink[(minY + y) * w + minX + x] * 255);
      const i = (y * croppedW + x) * 4;
      cropData.data[i] = cropData.data[i + 1] = cropData.data[i + 2] = v;
      cropData.data[i + 3] = 255;
    }
  }
  cropCtx.putImageData(cropData, 0, 0);
  const output = document.createElement("canvas");
  output.width = 28; output.height = 28;
  const octx = output.getContext("2d", {willReadFrequently: true});
  octx.fillStyle = "black"; octx.fillRect(0, 0, 28, 28);
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = "high";
  octx.drawImage(crop, Math.round((28 - scaledW) / 2), Math.round((28 - scaledH) / 2), scaledW, scaledH);
  const pix = octx.getImageData(0, 0, 28, 28).data;
  const first = new Float32Array(784);
  let mass = 0, sx = 0, sy = 0;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const p = y * 28 + x;
    first[p] = pix[p * 4] / 255;
    mass += first[p]; sx += x * first[p]; sy += y * first[p];
  }
  if (mass === 0) throw new Error("Не удалось подготовить изображение.");
  const dx = Math.round(13.5 - sx / mass), dy = Math.round(13.5 - sy / mass);
  const result = new Float32Array(784);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const nx = x + dx, ny = y + dy;
    if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28) result[ny * 28 + nx] = first[y * 28 + x];
  }
  return result;
}

function renderPreview(data) {
  const imageData = previewCtx.createImageData(28, 28);
  data.forEach((v, i) => {
    const byte = Math.round(Math.max(0, Math.min(1, v)) * 255);
    const p = i * 4;
    imageData.data[p] = imageData.data[p + 1] = imageData.data[p + 2] = byte;
    imageData.data[p + 3] = 255;
  });
  previewCtx.putImageData(imageData, 0, 0);
}
function softmax(logits) {
  const max = Math.max(...logits);
  const exponentials = logits.map((x) => Math.exp(x - max));
  const sum = exponentials.reduce((a, b) => a + b, 0);
  return exponentials.map((x) => x / sum);
}
function displayProbabilities(probs, best) {
  $("probabilities").innerHTML = probs.map((p, i) => `
    <div class="prob-row ${i === best ? "best" : ""}">
      <span class="prob-label">${i}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${(p * 100).toFixed(4)}%"></div></div>
      <span class="prob-value">${(p * 100).toFixed(2)}%</span>
    </div>`).join("");
}

async function checkHealth() {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 2500);
    let response;
    try { response = await fetch("/health", {cache: "no-store", signal: controller.signal}); }
    finally { clearTimeout(timeout); }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const result = await response.json();
    if (result.status !== "ok") throw new Error("Некорректный ответ");
    $("status").className = "status-pill online";
    $("statusText").textContent = "InferForge онлайн";
  } catch (_) {
    $("status").className = "status-pill offline";
    $("statusText").textContent = "C++ сервер недоступен";
  }
}

async function predict() {
  let values;
  try { values = preprocess(); renderPreview(values); }
  catch (error) { message(error.message); return; }
  message("");
  $("predictBtn").disabled = true;
  $("predictBtn").textContent = "Обрабатываем…";
  const start = performance.now();
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 12000);
    let response;
    try {
      response = await fetch("/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model_id: "mnist_mlp", input: Array.from(values)}),
        signal: controller.signal
      });
    } finally {clearTimeout(timeout);}
    const elapsed = performance.now() - start;
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || result.message || `HTTP ${response.status}`);
    const logits = result.output;
    if (!Array.isArray(logits) || logits.length !== 10 || !logits.every((v) => typeof v === "number" && Number.isFinite(v))) {
      throw new Error("Неверный формат ответа модели: ожидаются 10 чисел logits.");
    }
    const probs = softmax(logits);
    const best = probs.indexOf(Math.max(...probs));
    $("prediction").textContent = String(best);
    $("prediction").classList.remove("empty");
    $("confidence").textContent = `Уверенность модели: ${(probs[best] * 100).toFixed(2)}%`;
    $("latency").textContent = `${elapsed.toFixed(1)} мс`;
    displayProbabilities(probs, best);
    message("Готово: предсказание получено от C++-сервера.", true);
  } catch (error) {
    message(`Ошибка инференса: ${error.message}. Убедись, что C++ сервер запущен.`);
  } finally {
    $("predictBtn").disabled = false;
    $("predictBtn").innerHTML = 'Распознать цифру <span aria-hidden="true">→</span>';
    checkHealth();
  }
}
$("predictBtn").addEventListener("click", predict);
clearDrawing();
checkHealth();
setInterval(checkHealth, 15000);
