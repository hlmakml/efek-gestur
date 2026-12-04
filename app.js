// MediaPipe dimuat dinamis di initModels() agar aplikasi tetap jalan
// dalam mode manual kalau CDN/model AI tidak terjangkau.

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
let lastSegMask = null;
let maskImgData = null; // ImageData mask yang dipakai ulang

let activeEffect = "NONE"; // NONE | HEART | METAL | THUMB_DOWN | THUMB_UP
let manualOverride = false;
let candidateEffect = "NONE";
let candidateSince = 0; // waktu kandidat gestur pertama kali terlihat
let lastInferTime = 0; // throttle deteksi gestur (ms)
let lastSegTime = 0; // throttle segmentasi (ms)
const INFER_INTERVAL = 150; // deteksi gestur tiap 150ms sudah cukup
const SEG_INTERVAL = 200; // segmentasi tiap 200ms sudah cukup
const HOLD_MS = 150; // gestur harus stabil 150ms agar efek tidak berkedip

// Canvas tambahan untuk segmentasi background diskotik
const personCanvas = document.createElement("canvas");
const personCtx = personCanvas.getContext("2d", { alpha: false, desynchronized: true });
const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");

// Kanvas kecil untuk AI (320x180): deteksi gestur & segmentasi diproses di
// resolusi rendah (4x lebih sedikit piksel) sementara tampilan tetap 640x360
const aiCanvas = document.createElement("canvas");
aiCanvas.width = 320;
aiCanvas.height = 180;
const aiCtx = aiCanvas.getContext("2d", { alpha: false, desynchronized: true });

// Kanvas kecil untuk background diskotik (dirender kecil lalu diperbesar)
const discoCanvas = document.createElement("canvas");
discoCanvas.width = 320;
discoCanvas.height = 180;
const discoCtx = discoCanvas.getContext("2d", { alpha: false });

// Sprite hati yang digambar sekali di awal (bukan gradient+path tiap frame)
function makeHeartSprite(hue) {
  const c = document.createElement("canvas");
  c.width = 72;
  c.height = 52;
  const g = c.getContext("2d");
  g.translate(36, 18);
  g.beginPath();
  g.moveTo(0, 8);
  g.bezierCurveTo(-18, -10, -32, 10, 0, 28);
  g.bezierCurveTo(32, 10, 18, -10, 0, 8);
  g.closePath();
  const grad = g.createRadialGradient(-5, 2, 2, 0, 10, 26);
  grad.addColorStop(0, `hsla(${hue}, 100%, 88%, 0.78)`);
  grad.addColorStop(0.65, `hsla(${hue}, 95%, 62%, 0.42)`);
  grad.addColorStop(1, `hsla(${hue}, 100%, 55%, 0.85)`);
  g.fillStyle = grad;
  g.fill();
  g.lineWidth = 1.6;
  g.strokeStyle = "rgba(255, 255, 255, 0.75)";
  g.stroke();
  g.beginPath();
  g.arc(-8, 4, 3, 0, Math.PI * 2);
  g.fillStyle = "rgba(255, 255, 255, 0.85)";
  g.fill();
  return c;
}
const heartSprites = [makeHeartSprite(330), makeHeartSprite(350), makeHeartSprite(5)];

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
    // Import dinamis: kalau CDN tidak terjangkau, modul tetap jalan dan
    // aplikasi jatuh ke mode manual (bukan halaman mati total)
    const visionLib = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
    const vision = await visionLib.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    // Coba GPU dulu; kalau gagal di HP tertentu, jatuh ke CPU
    try {
      gestureRecognizer = await visionLib.GestureRecognizer.createFromOptions(vision, {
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
    } catch (gpuErr) {
      console.warn("GPU delegate gagal, memakai CPU:", gpuErr);
      gestureRecognizer = await visionLib.GestureRecognizer.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
          delegate: "CPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55
      });
    }

    // Opsional: Selfie Segmenter untuk mengubah background saat gestur Metal
    try {
      imageSegmenter = await visionLib.ImageSegmenter.createFromOptions(vision, {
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
    // AI gagal dimuat (CDN/model tidak terjangkau): aplikasi tetap jalan
    // dalam mode manual. Semua efek bisa dipicu lewat tombol; hanya
    // deteksi gestur otomatis dan ganti background Metal yang nonaktif.
    gestureRecognizer = null;
    imageSegmenter = null;
    statusDot.classList.add("ready");
    statusText.textContent = "Mode Manual (AI tidak aktif)";
    startBtn.disabled = false;
    startBtn.textContent = "Mulai Kamera";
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
    if (!gestureRecognizer) {
      gestureLabel.textContent = "Mode Manual — pilih efek di bawah";
    }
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
  METAL: svgIcon('<path d="M7 21V8Q7 4.5 8.25 4.5Q9.5 4.5 9.5 8v2.5Q12 12.5 14.5 10.5V8Q14.5 6 15.75 6Q17 6 17 8v13H7Z"/><path d="M7.5 17Q12 14 16.5 12.5"/>'),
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
  // Render di kanvas kecil 320x180 lalu diperbesar: gradient & beam
  // full-screen tiap frame di resolusi penuh adalah sumber lag utama.
  const dw = discoCanvas.width;
  const dh = discoCanvas.height;
  const g = discoCtx;
  discoPhase += 0.06;
  const hue1 = (discoPhase * 45) % 360;
  const hue2 = (hue1 + 140) % 360;

  // Latar gelap berdenyut
  const bgGrad = g.createRadialGradient(dw * 0.5, dh * 0.25, 10, dw * 0.5, dh * 0.5, dh * 0.8);
  bgGrad.addColorStop(0, `hsla(${hue1}, 85%, 28%, 0.95)`);
  bgGrad.addColorStop(0.55, `hsla(${hue2}, 80%, 14%, 0.96)`);
  bgGrad.addColorStop(1, "rgba(7, 8, 18, 0.98)");
  g.fillStyle = bgGrad;
  g.fillRect(0, 0, dw, dh);

  // Sorotan Laser Diskotik dari Atas
  g.save();
  g.globalCompositeOperation = "screen";
  for (let i = 0; i < 5; i++) {
    const angle = Math.sin(discoPhase + i * 1.3) * 0.65;
    const beamHue = (hue1 + i * 65) % 360;
    g.beginPath();
    g.moveTo(dw * 0.5, 0);
    g.lineTo(dw * 0.5 + Math.tan(angle - 0.14) * dh, dh);
    g.lineTo(dw * 0.5 + Math.tan(angle + 0.14) * dh, dh);
    g.closePath();
    g.fillStyle = `hsla(${beamHue}, 100%, 60%, 0.24)`;
    g.fill();
  }

  // Bola Disko di Atas Tengah
  const ballY = dh * 0.11;
  const ballR = Math.min(dw, dh) * 0.065;
  g.beginPath();
  g.arc(dw * 0.5, ballY, ballR, 0, Math.PI * 2);
  g.fillStyle = "#e2e8f0";
  g.fill();

  // Kilau partikel lantai dansa
  for (let i = 0; i < 18; i++) {
    const sx = ((Math.sin(discoPhase * 0.7 + i * 2.1) + 1) * 0.5) * dw;
    const sy = ((Math.cos(discoPhase * 0.5 + i * 1.7) + 1) * 0.5) * dh;
    g.beginPath();
    g.arc(sx, sy, 3 + (i % 4), 0, Math.PI * 2);
    g.fillStyle = `hsla(${(hue1 + i * 20) % 360}, 100%, 75%, 0.65)`;
    g.fill();
  }
  g.restore();

  // Perbesar ke kanvas utama (dipercepat GPU, sedikit blur tidak masalah)
  ctx.drawImage(discoCanvas, 0, 0, w, h);
}

function spawnAndDrawHearts(w, h) {
  if (heartBubbles.length < 24 && Math.random() < 0.4) {
    heartBubbles.push({
      x: Math.random() * w,
      y: h + 30,
      size: 16 + Math.random() * 26,
      speedY: 1.8 + Math.random() * 2.6,
      wobbleOffset: Math.random() * Math.PI * 2,
      sprite: Math.floor(Math.random() * heartSprites.length)
    });
  }

  for (let i = heartBubbles.length - 1; i >= 0; i--) {
    const b = heartBubbles[i];
    b.y -= b.speedY;
    b.wobbleOffset += 0.04;
    const drawX = b.x + Math.sin(b.wobbleOffset) * 18;

    // Gambar sprite yang sudah jadi (jauh lebih ringan dari gradient+path)
    const dw = b.size * 2.1;
    const dh = dw * (52 / 72);
    ctx.drawImage(heartSprites[b.sprite], drawX - dw / 2, b.y - dh / 2, dw, dh);

    if (b.y < -50) {
      heartBubbles.splice(i, 1);
    }
  }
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

  while (rainDrops.length < 70) {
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
      // Meledak menjadi partikel (dibatasi total 160 agar tidak berat)
      const count = 30;
      for (let p = 0; p < count && fireParticles.length < 160; p++) {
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

    // Deteksi gestur terpisah dari render: AI jalan tiap 150ms di kanvas
    // kecil 320x180 (4x lebih ringan), sementara video tetap dirender
    // tiap frame supaya gerakan terlihat mulus.
    if (!manualOverride && gestureRecognizer && now - lastInferTime >= INFER_INTERVAL) {
      lastInferTime = now;
      aiCtx.drawImage(video, 0, 0, aiCanvas.width, aiCanvas.height);
      const results = gestureRecognizer.recognizeForVideo(aiCanvas, now);
      const detected = detectCustomAndBuiltinGesture(results);

      if (detected === candidateEffect) {
        if (now - candidateSince >= HOLD_MS && activeEffect !== detected) {
          activeEffect = detected;
          updateBadgeUI(activeEffect);
        }
      } else {
        candidateEffect = detected;
        candidateSince = now;
      }
    }

    // Gambar frame video (mirror jika kamera depan)
    ctx.save();
    if (facingMode === "user") {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }

    // Jika efek METAL aktif & segmenter tersedia, ganti background menjadi diskotik.
    // Segmentasi jalan tiap 200ms di kanvas kecil 320x180 dan mask terakhir
    // dipakai ulang. Cutout orang memakai compositing 'destination-in'
    // (tanpa getImageData per frame yang berat) agar tidak patah-patah.
    if (activeEffect === "METAL" && imageSegmenter) {
      if (now - lastSegTime >= SEG_INTERVAL) {
        lastSegTime = now;
        aiCtx.drawImage(video, 0, 0, aiCanvas.width, aiCanvas.height);
        const segResult = imageSegmenter.segmentForVideo(aiCanvas, now);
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

        // Bangun mask ke maskCanvas (0 = orang pada selfie_segmenter).
        // Mask kini 320x180 (4x lebih sedikit piksel) lalu diperbesar.
        const maskData = mask.getAsUint8Array();
        const mw = mask.width || aiCanvas.width;
        const mh = mask.height || aiCanvas.height;
        if (maskCanvas.width !== mw || maskCanvas.height !== mh) {
          maskCanvas.width = mw;
          maskCanvas.height = mh;
        }
        if (!maskImgData || maskImgData.width !== mw || maskImgData.height !== mh) {
          maskImgData = maskCtx.createImageData(mw, mh);
        }
        const d = maskImgData.data;
        for (let i = 0; i < maskData.length; i++) {
          d[i * 4 + 3] = maskData[i] === 0 ? 255 : 0;
        }
        maskCtx.putImageData(maskImgData, 0, 0);

        // Potong personCanvas mengikuti mask, lalu gambar ke canvas utama
        personCtx.save();
        personCtx.globalCompositeOperation = "destination-in";
        personCtx.drawImage(maskCanvas, 0, 0, w, h);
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
