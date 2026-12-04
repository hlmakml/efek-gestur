import {
  FilesetResolver,
  GestureRecognizer,
  ImageSegmenter
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// Elemen DOM
const video = document.getElementById("webcam");
const canvas = document.getElementById("outputCanvas");
const ctx = canvas.getContext("2d", { alpha: false, desynchronized: true });

const startOverlay = document.getElementById("startOverlay");
const startBtn = document.getElementById("startBtn");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const switchCamBtn = document.getElementById("switchCamBtn");

const gestureBadge = document.getElementById("gestureBadge");
const gestureIcon = document.getElementById("gestureIcon");
const gestureLabel = document.getElementById("gestureLabel");

const recordBtn = document.getElementById("recordBtn");
const audioInput = document.getElementById("audioInput");
const audioFileName = document.getElementById("audioFileName");
const bgAudio = document.getElementById("bgAudio");
const clearEffectBtn = document.getElementById("clearEffectBtn");
const chipButtons = document.querySelectorAll(".chip-btn");

// State Aplikasi
let gestureRecognizer = null;
let imageSegmenter = null;
let facingMode = "user"; // "user" = kamera depan, "environment" = kamera belakang
let currentStream = null;
let lastVideoTime = -1;
let frameIndex = 0; // untuk membatasi deteksi gestur tiap 2 frame
let lastGestureResults = null;
let lastSegMask = null;
let segFrameIndex = 0; // untuk membatasi segmentasi tiap 2 frame
let maskImgData = null; // ImageData mask yang dipakai ulang

let activeEffect = "NONE"; // NONE | HEART | METAL | THUMB_DOWN | THUMB_UP
let manualOverride = false;
let holdCounter = 0;
let candidateEffect = "NONE";
const HOLD_THRESHOLD = 4; // Stabilisasi agar efek tidak berkedip

// Canvas tambahan untuk segmentasi background diskotik
const personCanvas = document.createElement("canvas");
const personCtx = personCanvas.getContext("2d", { alpha: false, desynchronized: true });
const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");

// Pool Partikel Efek
let heartBubbles = [];
let rainDrops = [];
let fireworks = [];
let fireParticles = [];
let lightningAlpha = 0;
let discoPhase = 0;

// 1. Inisialisasi Model MediaPipe (Gesture Recognizer + Selfie Segmenter)
async function initModels() {
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55
    });

    // Opsional: Selfie Segmenter untuk mengubah background saat gestur Metal
    try {
      imageSegmenter = await ImageSegmenter.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        outputCategoryMask: true,
        outputConfidenceMasks: false
      });
    } catch (segErr) {
      console.warn("Segmenter dilewati, memakai mode overlay diskotik:", segErr);
    }

    statusDot.classList.add("ready");
    statusText.textContent = "AI Siap";
    startBtn.disabled = false;
    startBtn.textContent = "Mulai Kamera";
  } catch (err) {
    console.error(err);
    statusText.textContent = "Gagal memuat model AI";
    startBtn.textContent = "Muat Ulang Halaman";
    startBtn.disabled = false;
    startBtn.onclick = () => location.reload();
  }
}

// 2. Mengaktifkan Kamera (Mendukung Android, iOS Safari & Desktop)
async function startCamera() {
  if (currentStream) {
    currentStream.getTracks().forEach((t) => t.stop());
  }

  try {
    // Minta frame LANDSCAPE sesuai sensor kamera (bukan portrait 720x1280).
    // Meminta portrait membuat browser memotong (crop) tengah sensor -> kamera
    // terlihat sangat zoom. Landscape + object-fit: contain menampilkan
    // seluruh bidang pandang seperti aplikasi kamera biasa.
    // Resolusi juga diturunkan ke 640x360 agar deteksi AI lebih ringan.
    currentStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode,
        width: { ideal: 640 },
        height: { ideal: 360 },
        aspectRatio: { ideal: 16 / 9 }
      },
      audio: false
    });

    video.srcObject = currentStream;
    await video.play();

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 360;
    personCanvas.width = canvas.width;
    personCanvas.height = canvas.height;
    maskCanvas.width = canvas.width;
    maskCanvas.height = canvas.height;

    startOverlay.classList.add("hidden");
    statusText.textContent = facingMode === "user" ? "Kamera Depan" : "Kamera Belakang";
    requestAnimationFrame(renderLoop);
  } catch (err) {
    alert("Tidak dapat mengakses kamera. Pastikan izin kamera aktif dan dibuka via HTTPS/localhost.");
    console.error(err);
  }
}

startBtn.addEventListener("click", startCamera);

switchCamBtn.addEventListener("click", () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  startCamera();
});

// 3. Deteksi Gestur Gabungan (Klasifikasi AI + Geometri Landmark Tangan)
function detectCustomAndBuiltinGesture(results) {
  const landmarksList = results.landmarks || [];
  const gesturesList = results.gestures || [];

  // A. Cek Love Dua Tangan (ujung telunjuk bertemu & ujung ibu jari bertemu)
  if (landmarksList.length === 2) {
    const h1 = landmarksList[0];
    const h2 = landmarksList[1];
    const indexDist = Math.hypot(h1[8].x - h2[8].x, h1[8].y - h2[8].y);
    const thumbDist = Math.hypot(h1[4].x - h2[4].x, h1[4].y - h2[4].y);
    if (indexDist < 0.13 && thumbDist < 0.13) {
      return "HEART";
    }
  }

  // B. Cek per tangan
  for (let i = 0; i < landmarksList.length; i++) {
    const lm = landmarksList[i];
    const topCategory = gesturesList[i]?.[0]?.categoryName || "None";

    // Posisi ujung jari vs sendi tengah (PIP)
    const indexUp = lm[8].y < lm[6].y;
    const middleUp = lm[12].y < lm[10].y;
    const ringUp = lm[16].y < lm[14].y;
    const pinkyUp = lm[20].y < lm[18].y;

    // 1. Finger Heart (ujung jempol & ujung telunjuk bersentuhan, 3 jari lain menekuk)
    const pinchDist = Math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y);
    if (pinchDist < 0.065 && !middleUp && !ringUp && !pinkyUp) {
      return "HEART";
    }

    // 2. Tanda Metal (telunjuk & kelingking naik, jari tengah & manis turun)
    if (indexUp && pinkyUp && !middleUp && !ringUp) {
      return "METAL";
    }
    if (topCategory === "ILoveYou") {
      return "METAL";
    }

    // 3. Jempol ke Atas & Jempol ke Bawah
    if (topCategory === "Thumb_Up") {
      return "THUMB_UP";
    }
    if (topCategory === "Thumb_Down") {
      return "THUMB_DOWN";
    }
  }

  return "NONE";
}

// Ikon SVG gaya iOS (stroke tipis, tanpa emoji) agar tampil sama di semua perangkat
const svgIcon = (inner) => `<svg class="svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`;
const ICONS = {
  HAND: svgIcon('<path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>'),
  HEART: svgIcon('<path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/>'),
  METAL: svgIcon('<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>'),
  THUMB_DOWN: svgIcon('<path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H6.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3z"/><path d="M17 2h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"/>'),
  THUMB_UP: svgIcon('<path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3z"/><path d="M7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"/>')
};

function updateBadgeUI(effect) {
  const map = {
    NONE: { icon: ICONS.HAND, label: "Tunjukkan Gestur Tangan", active: false },
    HEART: { icon: ICONS.HEART, label: "Love: Buih-buih Hati", active: true },
    METAL: { icon: ICONS.METAL, label: "Metal: Mode Diskotik", active: true },
    THUMB_DOWN: { icon: ICONS.THUMB_DOWN, label: "Jempol Bawah: Hujan", active: true },
    THUMB_UP: { icon: ICONS.THUMB_UP, label: "Jempol Atas: Kembang Api", active: true }
  };
  const info = map[effect] || map.NONE;
  gestureIcon.innerHTML = info.icon;
  gestureLabel.textContent = info.label;
  gestureBadge.classList.toggle("active", info.active);
}

// 4. Renderer Efek Visual
function drawDiscoBackground(w, h) {
  discoPhase += 0.06;
  const hue1 = (discoPhase * 45) % 360;
  const hue2 = (hue1 + 140) % 360;

  // Latar gelap berdenyut
  const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.25, 20, w * 0.5, h * 0.5, h * 0.8);
  bgGrad.addColorStop(0, `hsla(${hue1}, 85%, 28%, 0.95)`);
  bgGrad.addColorStop(0.55, `hsla(${hue2}, 80%, 14%, 0.96)`);
  bgGrad.addColorStop(1, "rgba(7, 8, 18, 0.98)");
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, w, h);

  // Sorotan Laser Diskotik dari Atas
  ctx.save();
  ctx.globalCompositeOperation = "screen";
  for (let i = 0; i < 5; i++) {
    const angle = Math.sin(discoPhase + i * 1.3) * 0.65;
    const beamHue = (hue1 + i * 65) % 360;
    ctx.beginPath();
    ctx.moveTo(w * 0.5, 0);
    ctx.lineTo(w * 0.5 + Math.tan(angle - 0.14) * h, h);
    ctx.lineTo(w * 0.5 + Math.tan(angle + 0.14) * h, h);
    ctx.closePath();
    ctx.fillStyle = `hsla(${beamHue}, 100%, 60%, 0.24)`;
    ctx.fill();
  }

  // Bola Disko di Atas Tengah
  const ballY = h * 0.11;
  const ballR = Math.min(w, h) * 0.065;
  ctx.beginPath();
  ctx.arc(w * 0.5, ballY, ballR, 0, Math.PI * 2);
  ctx.fillStyle = "#e2e8f0";
  ctx.fill();

  // Kilau partikel lantai dansa
  for (let i = 0; i < 18; i++) {
    const sx = ((Math.sin(discoPhase * 0.7 + i * 2.1) + 1) * 0.5) * w;
    const sy = ((Math.cos(discoPhase * 0.5 + i * 1.7) + 1) * 0.5) * h;
    ctx.beginPath();
    ctx.arc(sx, sy, 3 + (i % 4), 0, Math.PI * 2);
    ctx.fillStyle = `hsla(${(hue1 + i * 20) % 360}, 100%, 75%, 0.65)`;
    ctx.fill();
  }
  ctx.restore();
}

function spawnAndDrawHearts(w, h) {
  if (heartBubbles.length < 28 && Math.random() < 0.45) {
    heartBubbles.push({
      x: Math.random() * w,
      y: h + 30,
      size: 16 + Math.random() * 26,
      speedY: 1.8 + Math.random() * 2.6,
      wobbleOffset: Math.random() * Math.PI * 2,
      hue: 330 + Math.random() * 35
    });
  }

  for (let i = heartBubbles.length - 1; i >= 0; i--) {
    const b = heartBubbles[i];
    b.y -= b.speedY;
    b.wobbleOffset += 0.04;
    const drawX = b.x + Math.sin(b.wobbleOffset) * 18;

    drawHeartShape(drawX, b.y, b.size, b.hue);

    if (b.y < -50) {
      heartBubbles.splice(i, 1);
    }
  }
}

function drawHeartShape(x, y, size, hue) {
  ctx.save();
  ctx.translate(x, y);
  const s = size / 30;
  ctx.scale(s, s);

  ctx.beginPath();
  ctx.moveTo(0, 8);
  ctx.bezierCurveTo(-18, -10, -32, 10, 0, 28);
  ctx.bezierCurveTo(32, 10, 18, -10, 0, 8);
  ctx.closePath();

  // Buih transparan + tepi bercahaya
  const grad = ctx.createRadialGradient(-5, 2, 2, 0, 10, 26);
  grad.addColorStop(0, `hsla(${hue}, 100%, 88%, 0.78)`);
  grad.addColorStop(0.65, `hsla(${hue}, 95%, 62%, 0.42)`);
  grad.addColorStop(1, `hsla(${hue}, 100%, 55%, 0.85)`);

  ctx.fillStyle = grad;
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
  ctx.stroke();

  // Kilau gelembung
  ctx.beginPath();
  ctx.arc(-8, 4, 3, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
  ctx.fill();

  ctx.restore();
}

function spawnAndDrawRain(w, h) {
  // Nuansa kelabu mendung
  ctx.fillStyle = "rgba(15, 26, 48, 0.36)";
  ctx.fillRect(0, 0, w, h);

  // Kilatan petir sesekali
  if (Math.random() < 0.015) {
    lightningAlpha = 0.55;
  }
  if (lightningAlpha > 0) {
    ctx.fillStyle = `rgba(220, 238, 255, ${lightningAlpha})`;
    ctx.fillRect(0, 0, w, h);
    lightningAlpha -= 0.06;
  }

  while (rainDrops.length < 90) {
    rainDrops.push({
      x: Math.random() * (w + 100),
      y: Math.random() * h,
      len: 16 + Math.random() * 22,
      speed: 12 + Math.random() * 10
    });
  }

  ctx.strokeStyle = "rgba(185, 218, 255, 0.68)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (const r of rainDrops) {
    ctx.moveTo(r.x, r.y);
    ctx.lineTo(r.x - 4, r.y + r.len);
    r.x -= 2.2;
    r.y += r.speed;
    if (r.y > h) {
      r.y = -25;
      r.x = Math.random() * (w + 100);
    }
  }
  ctx.stroke();
}

function spawnAndDrawFireworks(w, h) {
  if (Math.random() < 0.075 && fireworks.length < 5) {
    fireworks.push({
      x: w * (0.2 + Math.random() * 0.6),
      y: h,
      targetY: h * (0.16 + Math.random() * 0.34),
      speedY: 9 + Math.random() * 4,
      hue: Math.floor(Math.random() * 360)
    });
  }

  // Roket naik
  for (let i = fireworks.length - 1; i >= 0; i--) {
    const fw = fireworks[i];
    fw.y -= fw.speedY;

    ctx.beginPath();
    ctx.arc(fw.x, fw.y, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = `hsl(${fw.hue}, 100%, 70%)`;
    ctx.fill();

    if (fw.y <= fw.targetY) {
      // Meledak menjadi partikel
      const count = 36;
      for (let p = 0; p < count; p++) {
        const angle = (Math.PI * 2 * p) / count + Math.random() * 0.15;
        const speed = 1.5 + Math.random() * 5.2;
        fireParticles.push({
          x: fw.x,
          y: fw.y,
          vx: Math.cos(angle) * speed,
          vy: Math.sin(angle) * speed,
          alpha: 1,
          hue: (fw.hue + Math.random() * 40) % 360
        });
      }
      fireworks.splice(i, 1);
    }
  }

  // Percikan ledakan
  ctx.save();
  ctx.globalCompositeOperation = "screen";
  for (let i = fireParticles.length - 1; i >= 0; i--) {
    const pt = fireParticles[i];
    pt.x += pt.vx;
    pt.y += pt.vy;
    pt.vy += 0.08; // Gravitasi
    pt.vx *= 0.98;
    pt.alpha -= 0.022;

    if (pt.alpha <= 0) {
      fireParticles.splice(i, 1);
      continue;
    }

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = `hsla(${pt.hue}, 100%, 65%, ${pt.alpha})`;
    ctx.fill();
  }
  ctx.restore();
}

// 5. Loop Render Utama
function renderLoop() {
  const w = canvas.width;
  const h = canvas.height;
  const now = performance.now();

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    frameIndex++;

    // Deteksi Gestur jika tidak sedang mode kunci manual.
    // Dijalankan tiap 2 frame saja (hasil terakhir dipakai ulang) agar
    // model AI tidak membebani HP dan video tidak patah-patah.
    if (!manualOverride && gestureRecognizer) {
      if (frameIndex % 2 === 0) {
        lastGestureResults = gestureRecognizer.recognizeForVideo(video, now);
      }
      if (lastGestureResults) {
        const detected = detectCustomAndBuiltinGesture(lastGestureResults);

        if (detected === candidateEffect) {
          holdCounter++;
          if (holdCounter >= HOLD_THRESHOLD && activeEffect !== detected) {
            activeEffect = detected;
            updateBadgeUI(activeEffect);
          }
        } else {
          candidateEffect = detected;
          holdCounter = 0;
        }
      }
    }

    // Gambar frame video (mirror jika kamera depan)
    ctx.save();
    if (facingMode === "user") {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }

    // Jika efek METAL aktif & segmenter tersedia, ganti background menjadi diskotik.
    // Segmentasi dijalankan tiap 2 frame dan mask terakhir dipakai ulang.
    // Cutout orang memakai compositing 'destination-in' (tanpa getImageData
    // per frame yang berat) agar tidak patah-patah.
    if (activeEffect === "METAL" && imageSegmenter) {
      segFrameIndex++;
      if (segFrameIndex % 2 === 0) {
        const segResult = imageSegmenter.segmentForVideo(video, now);
        lastSegMask = segResult.categoryMask;
      }
      const mask = lastSegMask;

      if (mask) {
        // Gambar background diskotik pada koordinat normal
        ctx.restore();
        drawDiscoBackground(w, h);

        // Siapkan cutout subjek pengguna
        personCtx.save();
        personCtx.clearRect(0, 0, w, h);
        if (facingMode === "user") {
          personCtx.translate(w, 0);
          personCtx.scale(-1, 1);
        }
        personCtx.drawImage(video, 0, 0, w, h);
        personCtx.restore();

        // Bangun mask ke maskCanvas (0 = orang pada selfie_segmenter)
        const maskData = mask.getAsUint8Array();
        if (!maskImgData || maskImgData.width !== w || maskImgData.height !== h) {
          maskImgData = maskCtx.createImageData(w, h);
        }
        const d = maskImgData.data;
        for (let i = 0; i < maskData.length; i++) {
          d[i * 4 + 3] = maskData[i] === 0 ? 255 : 0;
        }
        maskCtx.putImageData(maskImgData, 0, 0);

        // Potong personCanvas mengikuti mask, lalu gambar ke canvas utama
        personCtx.save();
        personCtx.globalCompositeOperation = "destination-in";
        personCtx.drawImage(maskCanvas, 0, 0);
        personCtx.restore();
        ctx.drawImage(personCanvas, 0, 0, w, h);
      } else {
        ctx.drawImage(video, 0, 0, w, h);
        ctx.restore();
      }
    } else {
      ctx.drawImage(video, 0, 0, w, h);
      ctx.restore();
    }

    // Render layer efek sesuai gestur aktif
    if (activeEffect === "HEART") {
      spawnAndDrawHearts(w, h);
    } else if (activeEffect === "METAL" && !imageSegmenter) {
      ctx.save();
      ctx.globalAlpha = 0.55;
      drawDiscoBackground(w, h);
      ctx.restore();
    } else if (activeEffect === "THUMB_DOWN") {
      spawnAndDrawRain(w, h);
    } else if (activeEffect === "THUMB_UP") {
      spawnAndDrawFireworks(w, h);
    }
  }

  requestAnimationFrame(renderLoop);
}

// 6. Kontrol Tombol Manual & Audio Backsound
chipButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const chosen = btn.dataset.effect;
    manualOverride = true;
    activeEffect = chosen;
    updateBadgeUI(activeEffect);
    chipButtons.forEach((b) => b.classList.remove("selected"));
    btn.classList.add("selected");
  });
});

clearEffectBtn.addEventListener("click", () => {
  manualOverride = false;
  activeEffect = "NONE";
  updateBadgeUI("NONE");
  chipButtons.forEach((b) => b.classList.remove("selected"));
});

audioInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  audioFileName.textContent = file.name;
  bgAudio.src = URL.createObjectURL(file);
});

// 7. Rekam Video Langsung ke File (Untuk Diunggah ke TikTok)
let mediaRecorder = null;
let recordedChunks = [];

recordBtn.addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    recordBtn.classList.remove("recording");
    bgAudio.pause();
    return;
  }

  const canvasStream = canvas.captureStream(30);
  recordedChunks = [];

  // Mulai putar audio backsound jika pengguna sudah memilih lagu
  if (bgAudio.src) {
    bgAudio.currentTime = 0;
    bgAudio.play().catch(() => {});
  }

  const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
    ? "video/webm;codecs=vp9"
    : "video/webm";

  mediaRecorder = new MediaRecorder(canvasStream, { mimeType });
  mediaRecorder.ondataavailable = (e) => {
    if (e.data.size > 0) recordedChunks.push(e.data);
  };

  mediaRecorder.onstop = () => {
    const blob = new Blob(recordedChunks, { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `efek-gestur-tiktok-${Date.now()}.webm`;
    a.click();
  };

  mediaRecorder.start();
  recordBtn.classList.add("recording");
});

initModels();
