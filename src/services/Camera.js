export const StartWebcam = async (videoRef) => {
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: false,
            video: {
                facingMode: 'environment' // Pakai kamera belakang (jika di HP)
            }
        });
        
        if (videoRef.current) {
            videoRef.current.srcObject = stream;
            // Tunggu sampai video benar-benar siap (metadata loaded)
            videoRef.current.onloadedmetadata = () => {
                videoRef.current.play();
            };
        }
    }
};