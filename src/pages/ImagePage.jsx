import React, { useState, useRef, useEffect } from 'react';
import { LoadModel } from '../services/Model';

const ImagePage = () => {
    const [imageSrc, setImageSrc] = useState(null);
    const [model, setModel] = useState(null);
    const [loading, setLoading] = useState(false);
    const [status, setStatus] = useState("Silakan upload gambar");
    
    const imageRef = useRef(null);
    const canvasRef = useRef(null);
    const modelPath = "/best_float32.tflite"; 

    // Konfigurasi Threshold
    const THRESHOLD = 0.50; // Minimal yakin 50% baru digambar

    useEffect(() => {
        const init = async () => {
            setLoading(true);
            try {
                const loadedModel = await LoadModel(modelPath);
                setModel(loadedModel);
                setLoading(false);
                setStatus("Model Siap! Silakan pilih gambar.");
            } catch (error) {
                console.error(error);
                setStatus("Gagal memuat model.");
                setLoading(false);
            }
        };
        init();
    }, []);

    const onImageUpload = (e) => {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (res) => {
                setImageSrc(res.target.result);
                setStatus("Gambar dimuat. Klik 'Deteksi'...");
                
                // Bersihkan canvas
                const canvas = canvasRef.current;
                if(canvas){
                    const ctx = canvas.getContext('2d');
                    ctx.clearRect(0, 0, canvas.width, canvas.height);
                }
            };
            reader.readAsDataURL(file);
        }
    };

    const detectImage = async () => {
        if (!model || !imageRef.current) return;

        setStatus("Sedang memproses...");
        const tf = window.tf;
        const img = imageRef.current;
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');

        // 1. Pastikan ukuran Canvas SAMA PERSIS dengan Gambar di Layar
        // Ini langkah paling krusial agar gambar dan kotak sinkron
        canvas.width = img.clientWidth;
        canvas.height = img.clientHeight;
        
        // Bersihkan canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // A. Pre-processing
        const inputTensor = tf.tidy(() => {
            const fromPixels = tf.browser.fromPixels(img);
            const resized = tf.image.resizeBilinear(fromPixels, [640, 640]);
            const casted = tf.cast(resized, 'float32');
            const normalized = casted.div(255.0);
            return normalized.expandDims(0);
        });

        try {
            // B. Inference
            const prediction = await model.predict(inputTensor);
            const data = await prediction.data(); // Download data GPU -> CPU
            const [batch, rows, cols] = prediction.shape; // [1, 5, 8400]
            
            let boxes = [];
            let scores = [];
            
            // Loop semua anchors
            for (let i = 0; i < cols; i++) {
                // Baris ke-4 adalah Score (Confidence)
                const score = data[(4 * cols) + i]; 

                if (score > THRESHOLD) {
                    let cx = data[(0 * cols) + i];
                    let cy = data[(1 * cols) + i];
                    let w = data[(2 * cols) + i];
                    let h = data[(3 * cols) + i];

                    // --- LOGIKA CERDAS: AUTO-DETECT SCALE ---
                    // Cek apakah output model berupa Pixel (0-640) atau Normalized (0-1)?
                    // Jika cx > 1, berarti formatnya Pixel -> Harus dibagi 640
                    // Jika cx <= 1, berarti formatnya Normalized -> JANGAN dibagi 640
                    
                    if (cx > 1.0) {
                        cx = cx / 640;
                        cy = cy / 640;
                        w = w / 640;
                        h = h / 640;
                    }

                    // Konversi: Center (cx,cy) -> Corner (y1,x1,y2,x2)
                    // TFJS NMS butuh urutan [y1, x1, y2, x2]
                    const y1 = cy - (h / 2);
                    const x1 = cx - (w / 2);
                    const y2 = cy + (h / 2);
                    const x2 = cx + (w / 2);

                    boxes.push([y1, x1, y2, x2]); 
                    scores.push(score);
                }
            }

            if (boxes.length === 0) {
                setStatus("Tidak ada objek yang lolos threshold.");
                console.log("Semua deteksi di bawah threshold.");
                return;
            }

            // D. NMS (Non-Maximum Suppression) - Buang kotak tumpuk
            const boxTensor = tf.tensor2d(boxes);
            const scoreTensor = tf.tensor1d(scores);
            const nmsIndices = await tf.image.nonMaxSuppressionAsync(boxTensor, scoreTensor, 5, 0.5, 0.5);
            const indices = nmsIndices.dataSync(); // Array index pemenang

            setStatus(`Ditemukan ${indices.length} Objek!`);

            // E. Menggambar ke Canvas
            indices.forEach(idx => {
                const box = boxes[idx]; // [y1, x1, y2, x2] (Sudah normalized 0-1)
                const score = scores[idx];

                // Kembalikan ke ukuran pixel LAYAR (bukan 640)
                const startY = box[0] * canvas.height;
                const startX = box[1] * canvas.width;
                const endY = box[2] * canvas.height;
                const endX = box[3] * canvas.width;
                
                const width = endX - startX;
                const height = endY - startY;

                // --- DEBUGGING LOG (PENTING) ---
                // Cek console, apakah angkanya masuk akal? 
                // Misal: startX: 100, width: 200 (Masuk akal)
                // Kalau: startX: 0.005, width: 0.01 (Salah skala)
                console.log(`Menggambar Box ${idx}:`, { startX, startY, width, height, score });

                // Gambar Kotak
                ctx.beginPath();
                ctx.strokeStyle = '#00FF00'; // Hijau Terang
                ctx.lineWidth = 4;
                ctx.rect(startX, startY, width, height);
                ctx.stroke();

                // Gambar Label
                ctx.fillStyle = '#00FF00';
                ctx.fillRect(startX, startY - 25, 100, 25);
                ctx.fillStyle = 'black';
                ctx.font = "bold 16px Arial";
                ctx.fillText(`${(score * 100).toFixed(0)}%`, startX + 5, startY - 5);
            });

            // Cleanup
            prediction.dispose();
            inputTensor.dispose();
            boxTensor.dispose();
            scoreTensor.dispose();
            nmsIndices.dispose();

        } catch (error) {
            console.error("Gagal deteksi:", error);
            setStatus("Error menggambar.");
            inputTensor.dispose();
        }
    };

    return (
        <div style={{ padding: 20, textAlign: 'center', fontFamily:'sans-serif' }}>
            <h2>🚛 Deteksi Truk (Static Test)</h2>
            
            <div style={{ marginBottom: 20 }}>
                <input type="file" accept="image/*" onChange={onImageUpload} />
                <button 
                    onClick={detectImage} 
                    disabled={!model || !imageSrc}
                    style={{ 
                        marginLeft: 10, padding: '10px 20px', cursor: 'pointer',
                        background: '#007bff', color: 'white', border: 'none', borderRadius: '5px'
                    }}
                >
                    🔍 Mulai Deteksi
                </button>
            </div>

            <p style={{ fontWeight: 'bold', color: 'blue' }}>Status: {loading ? "Loading Model..." : status}</p>

            {/* Container Gambar & Canvas */}
            <div style={{ position: 'relative', display: 'inline-block', border: '2px solid #333' }}>
                {imageSrc && (
                    <>
                        <img 
                            ref={imageRef}
                            src={imageSrc} 
                            alt="Preview" 
                            width="640" // Kita kunci lebar tampilan agar konsisten
                            style={{ maxWidth: '100%', height: 'auto', display: 'block' }}
                        />
                        <canvas 
                            ref={canvasRef}
                            style={{ 
                                position: 'absolute', 
                                top: 0, 
                                left: 0, 
                                width: '100%', 
                                height: '100%',
                                pointerEvents: 'none' 
                            }}
                        />
                    </>
                )}
            </div>
        </div>
    );
};

export default ImagePage;