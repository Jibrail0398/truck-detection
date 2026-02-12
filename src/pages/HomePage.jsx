import React, { useRef, useState, useEffect } from 'react';
import { LoadModel } from '../services/Model';
import { StartWebcam } from '../services/Camera';

const HomePage = () => {
    const [loading, setLoading] = useState(true);
    const [model, setModel] = useState(null);
    const modelPath = "/best_float32.tflite"; // Pastikan file ada di folder public
    
    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const requestRef = useRef(null);
    
    // Flag untuk mencegah proses tumpang tindih (Bottleneck)
    const isProcessing = useRef(false);

    // Konfigurasi Threshold
    const THRESHOLD = 0.50; // Yakin 50% baru gambar

    const detectFrame = async (loadedModel) => {
        // 1. Cek apakah Video Siap & Model Ada
        if (!videoRef.current || videoRef.current.readyState !== 4 || !loadedModel) {
            requestRef.current = requestAnimationFrame(() => detectFrame(loadedModel));
            return;
        }

        // 2. Cek apakah sedang memproses frame sebelumnya? Jika ya, skip frame ini.
        if (isProcessing.current) {
            requestRef.current = requestAnimationFrame(() => detectFrame(loadedModel));
            return;
        }

        isProcessing.current = true; // Kunci pintu

        const video = videoRef.current;
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        const tf = window.tf;

        // --- SINKRONISASI UKURAN CANVAS ---
        // Kita set ukuran canvas SAMA PERSIS dengan resolusi asli video webcam
        // Agar koordinat gambarnya pas
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
        }

        // Bersihkan canvas dari frame sebelumnya
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // --- A. PRE-PROCESSING ---
        const inputTensor = tf.tidy(() => {
            const img = tf.browser.fromPixels(video);
            // Resize ke 640x640 (Sesuai Model YOLO)
            const resized = tf.image.resizeBilinear(img, [640, 640]); 
            const casted = tf.cast(resized, 'float32');
            const normalized = casted.div(255.0);
            return normalized.expandDims(0);
        });

        try {
            // --- B. INFERENSI ---
            const prediction = loadedModel.predict(inputTensor);
            const data = await prediction.data(); // Ambil data Async
            const [batch, rows, cols] = prediction.shape; // [1, 5, 8400]

            // --- C. POST-PROCESSING (Logika dari ImagePage) ---
            let boxes = [];
            let scores = [];

            for (let i = 0; i < cols; i++) {
                // Baris 4 = Score
                const score = data[(4 * cols) + i];

                if (score > THRESHOLD) {
                    let cx = data[(0 * cols) + i];
                    let cy = data[(1 * cols) + i];
                    let w = data[(2 * cols) + i];
                    let h = data[(3 * cols) + i];

                    // Normalisasi jika outputnya Pixel (misal > 1.0)
                    if (cx > 1.0) {
                        cx /= 640; cy /= 640; w /= 640; h /= 640;
                    }

                    // Konversi Center -> Corner [y1, x1, y2, x2]
                    const y1 = cy - (h / 2);
                    const x1 = cx - (w / 2);
                    const y2 = cy + (h / 2);
                    const x2 = cx + (w / 2);

                    boxes.push([y1, x1, y2, x2]);
                    scores.push(score);
                }
            }

            // --- D. NMS & GAMBAR KE LAYAR ---
            if (boxes.length > 0) {
                const boxTensor = tf.tensor2d(boxes);
                const scoreTensor = tf.tensor1d(scores);
                
                // NMS: Buang kotak tumpuk
                const nmsIndices = await tf.image.nonMaxSuppressionAsync(boxTensor, scoreTensor, 5, 0.5, 0.5);
                const indices = nmsIndices.dataSync();

                // Loop gambar kotak
                indices.forEach(idx => {
                    const box = boxes[idx]; // [y1, x1, y2, x2] (0-1)
                    const score = scores[idx];

                    // Skala ke ukuran Asli Video Webcam (Canvas)
                    const startY = box[0] * canvas.height;
                    const startX = box[1] * canvas.width;
                    const endY = box[2] * canvas.height;
                    const endX = box[3] * canvas.width;
                    const width = endX - startX;
                    const height = endY - startY;

                    // Gambar Kotak
                    ctx.strokeStyle = '#00FF00'; // Hijau
                    ctx.lineWidth = 4;
                    ctx.strokeRect(startX, startY, width, height);

                    // Gambar Label
                    ctx.fillStyle = '#00FF00';
                    const text = `Truk ${(score * 100).toFixed(0)}%`;
                    const font = "18px Arial";
                    ctx.font = font;
                    const textWidth = ctx.measureText(text).width;
                    ctx.fillRect(startX, startY - 25, textWidth + 10, 25);

                    ctx.fillStyle = 'black';
                    ctx.fillText(text, startX + 5, startY - 7);
                });

                // Cleanup NMS Tensor
                boxTensor.dispose();
                scoreTensor.dispose();
                nmsIndices.dispose();
            }

            // Cleanup Prediction Tensor
            prediction.dispose();
            if(inputTensor) inputTensor.dispose();

        } catch (error) {
            console.error("Error Frame:", error);
            if(inputTensor) inputTensor.dispose();
        } finally {
            isProcessing.current = false; // Buka kunci pintu untuk frame berikutnya
        }

        // Loop lagi!
        requestRef.current = requestAnimationFrame(() => detectFrame(loadedModel));
    };

    // --- INISIALISASI ---
    useEffect(() => {
        const init = async () => {
            try {
                // 1. Load Model
                console.log("Loading Model...");
                const loadedModel = await LoadModel(modelPath);
                setModel(loadedModel);
                setLoading(false);

                // 2. Start Webcam
                console.log("Starting Webcam...");
                await StartWebcam(videoRef);

                // 3. Mulai Loop Deteksi
                console.log("Starting Detection Loop...");
                detectFrame(loadedModel);

            } catch (error) {
                console.error("Gagal Init:", error);
                setLoading(false);
            }
        };

        init();

        // Cleanup saat keluar halaman
        return () => {
            if (requestRef.current) cancelAnimationFrame(requestRef.current);
            // Matikan webcam opsional
            if (videoRef.current && videoRef.current.srcObject) {
                const tracks = videoRef.current.srcObject.getTracks();
                tracks.forEach(track => track.stop());
            }
        }
    }, []);

    return (
        <div style={{ position: 'relative', width: '100vw', height: '100vh', overflow: 'hidden', backgroundColor: 'black' }}>
            {loading && (
                <div style={{
                    position:'absolute', top:'50%', left:'50%', transform:'translate(-50%, -50%)',
                    zIndex:20, color:'white', textAlign: 'center', background: 'rgba(0,0,0,0.7)', padding: '20px', borderRadius: '10px'
                }}>
                    <h2>⏳ Memuat AI...</h2>
                    <p>Siapkan Truk-nya!</p>
                </div>
            )}
            
            {/* Video Webcam */}
            <video
                ref={videoRef}
                style={{
                    position: 'absolute', top: 0, left: 0, width: '100%', height: '100%',
                    objectFit: 'cover', // Agar full screen HP
                }}
                muted
                playsInline
            />

            {/* Canvas Overlay (Transparan) */}
            <canvas
                ref={canvasRef}
                style={{
                    position: 'absolute', top: 0, left: 0, width: '100%', height: '100%',
                    pointerEvents: 'none' // Klik tembus ke video
                }}
            />
        </div>
    );
}

export default HomePage;