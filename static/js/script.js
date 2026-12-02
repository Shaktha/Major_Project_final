const imageInput = document.getElementById("imageInput");
const fileName = document.getElementById("fileName");

const uploadArea = document.getElementById("uploadArea");

function showFileName() {
    if (imageInput.files.length > 0) fileName.textContent = imageInput.files[0].name;
}

if (imageInput) {
    imageInput.addEventListener("change", showFileName);
}

// Drag and drop a photo onto the upload area
if (uploadArea && imageInput) {
    ["dragenter", "dragover"].forEach((type) => uploadArea.addEventListener(type, (event) => {
        event.preventDefault();
        uploadArea.classList.add("dragging");
    }));
    ["dragleave", "drop"].forEach((type) => uploadArea.addEventListener(type, (event) => {
        event.preventDefault();
        uploadArea.classList.remove("dragging");
    }));
    uploadArea.addEventListener("drop", (event) => {
        const files = event.dataTransfer && event.dataTransfer.files;
        if (files && files.length) {
            imageInput.files = files;
            showFileName();
        }
    });
}

const modeButtons = document.querySelectorAll(".mode-button");
const uploadMode = document.getElementById("uploadMode");
const cameraMode = document.getElementById("cameraMode");

function selectMode(mode) {
    const button = document.querySelector(`.mode-button[data-mode="${mode}"]`);
    if (button) button.click();
}

document.querySelectorAll("[data-open-camera]").forEach((link) => {
    link.addEventListener("click", () => selectMode("camera"));
});

modeButtons.forEach((button) => {
    button.addEventListener("click", () => {
        modeButtons.forEach((item) => item.classList.remove("active"));
        button.classList.add("active");
        const mode = button.dataset.mode;
        if (mode === "camera") {
            uploadMode.classList.remove("active");
            cameraMode.classList.add("active");
        } else {
            cameraMode.classList.remove("active");
            uploadMode.classList.add("active");
            if (typeof stopCamera === "function") stopCamera();
        }
    });
});

const video = document.getElementById("cameraVideo");
const canvas = document.getElementById("cameraCanvas");
const startCameraBtn = document.getElementById("startCameraBtn");
const liveAnalyzeBtn = document.getElementById("liveAnalyzeBtn");
const stopCameraBtn = document.getElementById("stopCameraBtn");
const cameraStatus = document.getElementById("cameraStatus");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");
const liveBadge = document.getElementById("liveBadge");
const liveEmotion = document.getElementById("liveEmotion");
const liveEmotionIcon = document.getElementById("liveEmotionIcon");
const liveConfidence = document.getElementById("liveConfidence");
const liveConfidenceFill = document.getElementById("liveConfidenceFill");
const liveMessage = document.getElementById("liveMessage");
const liveRiskCard = document.getElementById("liveRiskCard");
const liveRiskIcon = document.getElementById("liveRiskIcon");
const liveRiskLevel = document.getElementById("liveRiskLevel");
const liveRiskDescription = document.getElementById("liveRiskDescription");

const faceBox = document.getElementById("faceBox");
const liveResult = document.getElementById("liveResult");

// Colour the live readout and face box with the current emotion's colour
function setEmotionColour(emotion) {
    [liveResult, faceBox].forEach((el) => {
        if (!el) return;
        if (emotion) el.style.setProperty("--emo", `var(--${emotion})`);
        else el.style.removeProperty("--emo");
    });
}

let cameraStream = null;
let analysisTimer = null;
let analysisBusy = false;

// Temporal smoothing: average the probabilities of the last few frames so the
// live label does not flicker between emotions on single noisy frames.
const SMOOTHING_FRAMES = 5;
let scoreHistory = [];
let riskRules = null;

const emotionIcons = {
    angry: "😠", disgust: "🤢", fear: "😨", happy: "😊",
    neutral: "😐", sad: "😢", surprise: "😲"
};
const EMOTION_ORDER = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"];

function capitalize(text) {
    return text.charAt(0).toUpperCase() + text.slice(1);
}

function smoothScores(scores) {
    scoreHistory.push(scores);
    if (scoreHistory.length > SMOOTHING_FRAMES) scoreHistory.shift();
    const averaged = {};
    EMOTION_ORDER.forEach((emotion) => {
        const total = scoreHistory.reduce((sum, item) => sum + Number(item[emotion] || 0), 0);
        averaged[emotion] = total / scoreHistory.length;
    });
    return averaged;
}

// Same rule as calculate_risk_indicator() in predict.py, applied to smoothed scores.
function riskFromScores(scores, confidence) {
    if (!riskRules) return null;
    const negative = riskRules.negative_emotions.reduce((sum, e) => sum + Number(scores[e] || 0), 0);
    if (confidence < riskRules.uncertain_below_confidence) {
        return {class: "uncertain", icon: "○", level: "Uncertain",
                description: "Model confidence is low, so the expression should not be strongly interpreted."};
    }
    if (negative >= riskRules.high_negative_affect) {
        return {class: "high", icon: "!", level: "High",
                description: `Strong negative facial expression pattern (${negative.toFixed(0)}% negative affect).`};
    }
    if (negative >= riskRules.moderate_negative_affect) {
        return {class: "moderate", icon: "•", level: "Moderate",
                description: `Noticeable negative facial expression pattern (${negative.toFixed(0)}% negative affect).`};
    }
    return {class: "low", icon: "✓", level: "Low",
            description: "No elevated expression-alert pattern was detected by this project heuristic."};
}

function showFaceBox(box) {
    if (!faceBox || !video) return;
    if (!box || !video.videoWidth) {
        faceBox.classList.remove("visible");
        return;
    }
    // The video uses object-fit: cover, so map frame coordinates to the displayed area.
    const cw = video.clientWidth, ch = video.clientHeight;
    const vw = video.videoWidth, vh = video.videoHeight;
    const scale = Math.max(cw / vw, ch / vh);
    const offsetX = (cw - vw * scale) / 2;
    const offsetY = (ch - vh * scale) / 2;
    faceBox.style.left = `${box.x * scale + offsetX}px`;
    faceBox.style.top = `${box.y * scale + offsetY}px`;
    faceBox.style.width = `${box.width * scale}px`;
    faceBox.style.height = `${box.height * scale}px`;
    faceBox.classList.add("visible");
}

function setCameraStatus(text, online = false) {
    if (!cameraStatus) return;
    cameraStatus.innerHTML = `<span class="status-dot ${online ? "online" : "offline"}"></span>${text}`;
}

function updateRisk(risk) {
    if (!risk || !liveRiskCard) return;
    liveRiskCard.classList.remove("low", "moderate", "high", "uncertain");
    liveRiskCard.classList.add(risk.class || "uncertain");
    liveRiskIcon.textContent = risk.icon || "○";
    liveRiskLevel.textContent = risk.level || "Uncertain";
    liveRiskDescription.textContent = risk.description || "Waiting for a confident prediction.";
}

function updateLiveResult(data) {
    if (!data.success) {
        scoreHistory = [];
        showFaceBox(null);
        setEmotionColour(null);
        liveEmotion.textContent = "No face";
        liveEmotionIcon.textContent = "—";
        liveConfidence.textContent = "0.00%";
        liveConfidenceFill.style.width = "0%";
        liveMessage.textContent = data.message || "No clear face detected.";
        updateRisk({class: "uncertain", icon: "○", level: "Uncertain", description: "A clear face is required for the indicator."});
        return;
    }

    if (data.risk_rules) riskRules = data.risk_rules;
    const scores = smoothScores(data.scores || {});
    const emotion = EMOTION_ORDER.reduce((best, e) => (scores[e] > scores[best] ? e : best), EMOTION_ORDER[0]);
    const confidence = scores[emotion];

    setEmotionColour(emotion);
    liveEmotion.textContent = capitalize(emotion);
    liveEmotionIcon.textContent = emotionIcons[emotion] || "🙂";
    liveConfidence.textContent = confidence.toFixed(2) + "%";
    liveConfidenceFill.style.width = Math.min(confidence, 100) + "%";
    liveMessage.textContent = `Face found. Averaged over the last ${scoreHistory.length} frame(s).`;
    showFaceBox(data.face_box);
    updateRisk(riskFromScores(scores, confidence) || data.risk);
    updateMiniScores(scores);
}

function updateMiniScores(scores) {
    const container = document.getElementById("liveScores");
    if (!container) return;
    const top = EMOTION_ORDER.reduce((best, e) => (Number(scores[e] || 0) > Number(scores[best] || 0) ? e : best), EMOTION_ORDER[0]);
    container.innerHTML = EMOTION_ORDER.map((emotion) => {
        const value = Number(scores[emotion] || 0);
        const isTop = emotion === top && value > 0;
        return `<div class="score-mini emo-${emotion}${isTop ? " top" : ""}">
            <span>${emotionIcons[emotion]} ${capitalize(emotion)}</span><b>${value.toFixed(1)}%</b>
            <i style="width:${Math.min(value, 100)}%"></i></div>`;
    }).join("");
}

async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        liveMessage.textContent = "Camera access is not supported by this browser.";
        return;
    }
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
            audio: false
        });
        video.srcObject = cameraStream;
        await video.play();
        cameraPlaceholder.classList.add("hidden");
        startCameraBtn.disabled = true;
        liveAnalyzeBtn.disabled = false;
        stopCameraBtn.disabled = false;
        setCameraStatus("Camera ready", true);
        liveMessage.textContent = "Camera ready. Press “Start live analysis”.";
    } catch (error) {
        console.error("Camera error:", error);
        setCameraStatus("Camera off", false);
        if (error.name === "NotAllowedError") liveMessage.textContent = "Camera access is blocked. Allow it in the browser's address bar, then press “Start camera” again.";
        else if (error.name === "NotFoundError") liveMessage.textContent = "No camera was found on this device.";
        else liveMessage.textContent = "The camera could not be opened. Close other apps using it and try again.";
    }
}

async function analyzeCurrentFrame() {
    if (!cameraStream || analysisBusy || video.readyState < 2) return;
    analysisBusy = true;
    try {
        const width = video.videoWidth || 640;
        const height = video.videoHeight || 480;
        canvas.width = width;
        canvas.height = height;
        const context = canvas.getContext("2d");
        context.save();
        context.translate(width, 0);
        context.scale(-1, 1);
        context.drawImage(video, 0, 0, width, height);
        context.restore();
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.78));
        if (!blob) return;
        const formData = new FormData();
        formData.append("frame", blob, "camera_frame.jpg");
        const response = await fetch("/predict_camera", { method: "POST", body: formData });
        const data = await response.json();
        if (!cameraStream) return;  // camera was stopped while waiting
        updateLiveResult(data);
    } catch (error) {
        console.error("Live prediction error:", error);
        liveMessage.textContent = "The Flask server is not responding. Check that python app.py is still running.";
    } finally {
        analysisBusy = false;
    }
}

function startLiveAnalysis() {
    if (!cameraStream || analysisTimer) return;
    liveAnalyzeBtn.disabled = true;
    liveBadge.classList.add("active");
    setCameraStatus("Live analysis", true);
    liveMessage.textContent = "Analysing…";
    analyzeCurrentFrame();
    analysisTimer = setInterval(analyzeCurrentFrame, 900);
}

function stopCamera() {
    if (analysisTimer) {
        clearInterval(analysisTimer);
        analysisTimer = null;
    }
    if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
        cameraStream = null;
    }
    if (video) video.srcObject = null;
    scoreHistory = [];
    showFaceBox(null);
    updateMiniScores({});
    if (liveBadge) liveBadge.classList.remove("active");
    if (startCameraBtn) startCameraBtn.disabled = false;
    if (liveAnalyzeBtn) liveAnalyzeBtn.disabled = true;
    if (stopCameraBtn) stopCameraBtn.disabled = true;
    if (cameraPlaceholder) cameraPlaceholder.classList.remove("hidden");
    setCameraStatus("Camera off", false);
    setEmotionColour(null);
    if (liveEmotion) liveEmotion.textContent = "Waiting";
    if (liveEmotionIcon) liveEmotionIcon.textContent = "—";
    if (liveConfidence) liveConfidence.textContent = "0.00%";
    if (liveConfidenceFill) liveConfidenceFill.style.width = "0%";
    if (liveMessage) liveMessage.textContent = "Start the camera to begin.";
    updateRisk({class: "uncertain", icon: "○", level: "Uncertain", description: "Waiting for a confident prediction."});
}

if (startCameraBtn) startCameraBtn.addEventListener("click", startCamera);
if (liveAnalyzeBtn) liveAnalyzeBtn.addEventListener("click", startLiveAnalysis);
if (stopCameraBtn) stopCameraBtn.addEventListener("click", stopCamera);
window.addEventListener("beforeunload", stopCamera);
if (document.getElementById("liveScores")) updateMiniScores({});
