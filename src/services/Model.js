// HAPUS baris import ini!
// import * as tf from "@tensorflow/tfjs"; 

let isProcessing = false;

export const DetectFrame = async (requestRef, videoRef, loadedModel) => {
    // Ambil tf dari window (CDN)
    const tf = window.tf; 
    
    if (isProcessing) {
        requestRef.current = requestAnimationFrame(() => DetectFrame(requestRef, videoRef, loadedModel));
        return;
    }

    if (videoRef.current && videoRef.current.readyState === 4 && loadedModel) {
        const video = videoRef.current;
        let img = null;
        let resized = null;
        let normalized = null;
        let inputTensor = null;
        let prediction = null;

        try {
            isProcessing = true;

            // --- A. PRE-PROCESSING ---
            // Gunakan tf dari window
            img = tf.browser.fromPixels(video);
            resized = tf.image.resizeBilinear(img, [640, 640]);
            
            // Casting ke float32 sangat penting untuk TFLite
            const casted = tf.cast(resized, 'float32');
            normalized = casted.div(255.0);
            inputTensor = normalized.expandDims(0);
            
            // Bersihkan tensor perantara manual
            casted.dispose();

            // --- B. PREDIKSI ---
            prediction = loadedModel.predict(inputTensor);

            // --- C. DEBUG OUTPUT ---
            if (Math.random() < 0.05) { 
                const outputLog = Array.isArray(prediction) ? prediction[0] : prediction;
                console.log("✅ Output Shape:", outputLog.shape);
            }

        } catch (error) {
            console.error("⚠️ Error Deteksi:", error);
        } finally {
            // Cleanup
            if (img) img.dispose();
            if (resized) resized.dispose();
            if (normalized) normalized.dispose();
            if (inputTensor) inputTensor.dispose();

            if (prediction) {
                if (Array.isArray(prediction)) {
                    prediction.forEach(t => t.dispose());
                } else {
                    prediction.dispose();
                }
            }
            isProcessing = false;
        }
    }

    requestRef.current = requestAnimationFrame(() => {
        DetectFrame(requestRef, videoRef, loadedModel);
    });
};

export const LoadModel = async (path) => {
    try {
        const tflite = window.tflite; // Ambil dari CDN
        const tf = window.tf; // Ambil dari CDN

        if (!tflite || !tf) {
            throw new Error("Library TFJS / TFLite belum dimuat di index.html!");
        }
        
        console.log(`📂 Sedang load model dari: ${path}`);
        tflite.setWasmPath('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.9/dist/');
        
        const model = await tflite.loadTFLiteModel(path);
        
        // --- WARMUP (Pemanasan) ---
        // Kita tes modelnya sekali pakai data kosong untuk memastikan dia jalan
        console.log("🔥 Warming up model...");
        const dummyInput = tf.zeros([1, 640, 640, 3]);
        const dummyOutput = model.predict(dummyInput);
        
        if(Array.isArray(dummyOutput)) dummyOutput.forEach(t=>t.dispose());
        else dummyOutput.dispose();
        dummyInput.dispose();
        
        console.log("✅ Model siap digunakan!");
        return model;
        
    } catch (e) {
        console.error(`❌ Gagal load model: ${e}`);
        throw e;
    }
}