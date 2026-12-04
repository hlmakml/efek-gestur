# Projek Efek Gestur Kamera Lintas Perangkat (Android, iOS & PC)

Projek web interaktif berbasis **HTML5 Canvas + JavaScript + MediaPipe Tasks Vision** yang meniru fitur *Camera Reactions* iPhone agar dapat berjalan di **semua perangkat** (Android, iPhone, dan Laptop/PC).

## Daftar Gestur & Efek
1. **Tanda Love (`🫶` Dua Tangan atau `🫰` Finger Heart)** -> Memunculkan buih-buih hati melayang.
2. **Tanda Metal (`🤘`)** -> Mengubah latar belakang menjadi panggung diskotik dengan lampu sorot & bola disko.
3. **Jempol ke Bawah (`👎`)** -> Memunculkan hujan deras, nuansa mendung, dan kilatan petir.
4. **Jempol ke Atas (`👍`)** -> Memunculkan ledakan kembang api warna-warni.

## Cara Menjalankan Projek
Browser membatasi akses kamera (`getUserMedia`) jika file HTML dibuka langsung lewat `file://`. Gunakan salah satu cara berikut:

### 1. Melalui VS Code (Paling Mudah di PC/Laptop)
1. Ekstrak folder `efek-gestur-tiktok`.
2. Buka folder di **Visual Studio Code**.
3. Klik kanan pada `index.html` lalu pilih **Open with Live Server**.

### 2. Menguji Langsung di HP Android & iPhone
- Unggah keempat file (`index.html`, `style.css`, `app.js`, `README.md`) ke layanan hosting gratis ber-HTTPS seperti **GitHub Pages**, **Netlify**, atau **Vercel**.
- Buka tautan HTTPS tersebut di Chrome (Android) atau Safari (iPhone), izinkan kamera, lalu arahkan gestur tangan ke layar.
- Tekan tombol **Rekam (lingkaran merah)** di bagian bawah untuk menyimpan video hasil efek dan mengunggahnya ke TikTok dengan backsound *"Kau Goreskan Luka Hati"*.

## Catatan Tentang TikTok Effect House
File projek bawaan TikTok Effect House (`.ehproj`) hanya dapat dibuat dan dikompilasi dari dalam aplikasi desktop **TikTok Effect House** karena menggunakan format serialisasi internal milik TikTok. Jika Anda juga ingin memublikasikan filter ini langsung di dalam aplikasi TikTok, gunakan susunan node *Visual Scripting* (`Hand Gesture Detection` -> `Set Visibility`) yang telah dijelaskan sebelumnya di dalam aplikasi Effect House.
