// Variables globales
let model = null;
let webcam = null;
let ctx = null;
let maxPredictions = 2;
let isDetecting = false;

// Contadores
let manosArribaCount = 0;
let manosAbajoCount = 0;
let lastPrediction = null;

// Elementos del DOM
const videoElement = document.getElementById("video");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const resetBtn = document.getElementById("resetBtn");
const loadingElement = document.getElementById("loading");
const statusIndicator = document.getElementById("statusIndicator");
const manosArribaCountElement = document.getElementById("manosArribaCount");
const manosAbajoCountElement = document.getElementById("manosAbajoCount");
const confidenceElement = document.getElementById("confidence");

// URL del modelo de Teachable Machine (POSE)
const MODEL_URL = "https://teachablemachine.withgoogle.com/models/u4aHF6b98/";

// Canvas para mostrar la pose
let canvas = null;

// Inicialización
document.addEventListener("DOMContentLoaded", async () => {
  try {
    // Esperar a que TensorFlow.js esté completamente cargado
    await tf.ready();
    console.log("TensorFlow.js está listo");
    console.log("Backend:", tf.getBackend());

    setupEventListeners();
    hideLoading();
    updateStatus("Listo para iniciar", "");
  } catch (error) {
    console.error("Error al inicializar:", error);
    showError("Error al iniciar. Por favor, recarga la página.");
  }
});

// Configurar event listeners
function setupEventListeners() {
  startBtn.addEventListener("click", init);
  stopBtn.addEventListener("click", stopCamera);
  resetBtn.addEventListener("click", resetCounters);
}

// Inicializar modelo y cámara
async function init() {
  try {
    showLoading();
    updateStatus("Cargando modelo de gestos...", "");

    // Cargar el modelo POSE de Teachable Machine
    const modelURL = MODEL_URL + "model.json";
    const metadataURL = MODEL_URL + "metadata.json";

    model = await tmPose.load(modelURL, metadataURL);
    maxPredictions = model.getTotalClasses();

    console.log("Modelo de pose cargado exitosamente");
    console.log("Clases:", maxPredictions);

    // Configurar la webcam - tamaño 640x480
    const size = 480;
    const flip = true; // efecto espejo
    webcam = new tmPose.Webcam(640, size, flip);
    await webcam.setup(); // solicitar acceso a la webcam
    await webcam.play();

    window.requestAnimationFrame(loop);

    // Ocultar el video HTML5 nativo
    videoElement.style.display = "none";

    // Crear canvas para mostrar la webcam y la pose
    const videoContainer = document.querySelector(".video-container");
    canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = size;
    canvas.style.width = "100%";
    canvas.style.height = "300px";
    canvas.style.objectFit = "cover";
    canvas.style.display = "block";
    canvas.style.borderRadius = "10px";

    videoContainer.insertBefore(canvas, videoContainer.firstChild);
    ctx = canvas.getContext("2d");

    hideLoading();
    startBtn.disabled = true;
    stopBtn.disabled = false;

    updateStatus("Detectando poses...", "detecting");
    isDetecting = true;
  } catch (error) {
    console.error("Error al inicializar:", error);
    hideLoading();
    showError("No se pudo acceder a la cámara. Verifica los permisos.");
  }
}

// Loop de predicción
async function loop() {
  if (!isDetecting || !webcam) return;

  webcam.update(); // actualizar el frame de la webcam
  await predict();
  window.requestAnimationFrame(loop);
}

// Realizar predicción de pose
async function predict() {
  try {
    // Predicción del modelo de pose
    const { pose, posenetOutput } = await model.estimatePose(webcam.canvas);
    const predictions = await model.predict(posenetOutput);

    // Dibujar la webcam en el canvas
    ctx.drawImage(webcam.canvas, 0, 0);

    // Dibujar los puntos clave y el esqueleto (opcional, para visualización)
    if (pose) {
      drawPose(pose);
    }

    // Encontrar la predicción con mayor probabilidad
    let maxPrediction = predictions[0];
    for (let i = 1; i < predictions.length; i++) {
      if (predictions[i].probability > maxPrediction.probability) {
        maxPrediction = predictions[i];
      }
    }

    const predictedClass = maxPrediction.className;
    const confidence = maxPrediction.probability * 100;

    // Solo actualizar si la confianza es alta (más del 60%)
    if (confidence > 60) {
      updatePrediction(predictedClass, confidence);
    }
  } catch (error) {
    console.error("Error en la predicción:", error);
  }
}

// Dibujar la pose (puntos clave y esqueleto)
function drawPose(pose) {
  if (!ctx) return;

  // Dibujar puntos clave
  if (pose.keypoints) {
    for (let i = 0; i < pose.keypoints.length; i++) {
      const keypoint = pose.keypoints[i];
      // Solo dibujar si la confianza es alta
      if (keypoint.score > 0.5) {
        ctx.beginPath();
        ctx.arc(keypoint.position.x, keypoint.position.y, 5, 0, 2 * Math.PI);
        ctx.fillStyle = "#00FF00";
        ctx.fill();
      }
    }
  }

  // Dibujar el esqueleto
  if (pose.skeleton) {
    for (let i = 0; i < pose.skeleton.length; i++) {
      const skeleton = pose.skeleton[i];
      const [part1, part2] = skeleton;

      if (part1.score > 0.5 && part2.score > 0.5) {
        ctx.beginPath();
        ctx.moveTo(part1.position.x, part1.position.y);
        ctx.lineTo(part2.position.x, part2.position.y);
        ctx.strokeStyle = "#00FF00";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
  }
}

// Actualizar predicción y contadores
function updatePrediction(className, confidence) {
  // Normalizar nombres de clases
  const normalizedClass = className.trim();

  // Actualizar indicador de estado
  if (
    normalizedClass === "Manos Arriba" ||
    normalizedClass.toLowerCase().includes("arriba")
  ) {
    updateStatus("🙌 Manos Arriba", "manos-arriba");
    if (lastPrediction !== "Manos Arriba") {
      manosArribaCount++;
      updateCounters();
      animateCounter(manosArribaCountElement);
    }
    lastPrediction = "Manos Arriba";
  } else if (
    normalizedClass === "Manos Abajo" ||
    normalizedClass.toLowerCase().includes("abajo")
  ) {
    updateStatus("👇 Manos Abajo", "manos-abajo");
    if (lastPrediction !== "Manos Abajo") {
      manosAbajoCount++;
      updateCounters();
      animateCounter(manosAbajoCountElement);
    }
    lastPrediction = "Manos Abajo";
  } else {
    // Para cualquier otra clase
    updateStatus(normalizedClass, "detecting");
    if (lastPrediction !== normalizedClass) {
      lastPrediction = normalizedClass;
    }
  }

  // Actualizar confianza
  confidenceElement.textContent = Math.round(confidence) + "%";
}

// Animar contador cuando cambia
function animateCounter(element) {
  element.style.transform = "scale(1.3)";
  element.style.color = "#4CAF50";
  setTimeout(() => {
    element.style.transform = "scale(1)";
    element.style.color = "#333";
  }, 300);
}

// Actualizar contadores en la interfaz
function updateCounters() {
  manosArribaCountElement.textContent = manosArribaCount;
  manosAbajoCountElement.textContent = manosAbajoCount;
}

// Actualizar indicador de estado
function updateStatus(text, className) {
  const statusText = statusIndicator.querySelector(".status-text");
  if (statusText) {
    statusText.textContent = text;
  }

  // Limpiar clases anteriores
  statusIndicator.className = "status-indicator";

  // Agregar nueva clase si existe
  if (className) {
    statusIndicator.classList.add(className);
  }
}

// Detener la cámara
async function stopCamera() {
  isDetecting = false;

  if (webcam) {
    await webcam.stop();
    webcam = null;
  }

  // Remover el canvas
  if (canvas && canvas.parentNode) {
    canvas.parentNode.removeChild(canvas);
    canvas = null;
  }

  // Mostrar el video HTML5 nativo de nuevo
  videoElement.style.display = "block";

  startBtn.disabled = false;
  stopBtn.disabled = true;

  updateStatus("Cámara detenida", "");
}

// Resetear contadores
function resetCounters() {
  manosArribaCount = 0;
  manosAbajoCount = 0;
  lastPrediction = null;
  updateCounters();
  updateStatus("✓ Contador reseteado", "");

  // Mostrar confirmación
  showNotification("Contadores reseteados", "success");
}

// Mostrar/ocultar loading
function hideLoading() {
  loadingElement.classList.add("hidden");
}

function showLoading() {
  loadingElement.classList.remove("hidden");
}

// Mostrar error
function showError(message) {
  showNotification(message, "error");
  hideLoading();
}

// Mostrar notificación
function showNotification(message, type = "info") {
  // Crear elemento de notificación
  const notification = document.createElement("div");
  notification.className = `notification ${type}`;
  notification.textContent = message;

  // Estilos
  notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 15px 20px;
        border-radius: 5px;
        color: white;
        font-weight: bold;
        z-index: 1001;
        animation: slideIn 0.3s ease;
        max-width: 300px;
    `;

  // Color según tipo
  if (type === "error") {
    notification.style.background = "#f44336";
  } else if (type === "success") {
    notification.style.background = "#4CAF50";
  } else {
    notification.style.background = "#2196F3";
  }

  // Agregar al DOM
  document.body.appendChild(notification);

  // Remover después de 3 segundos
  setTimeout(() => {
    notification.style.animation = "slideOut 0.3s ease";
    setTimeout(() => {
      if (notification.parentNode) {
        notification.parentNode.removeChild(notification);
      }
    }, 300);
  }, 3000);
}

// Agregar estilos de animación
const style = document.createElement("style");
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes slideOut {
        from { transform: translateX(0); opacity: 1; }
        to { transform: translateX(100%); opacity: 0; }
    }
    
    .stat-number {
        transition: transform 0.3s ease, color 0.3s ease;
    }
`;
document.head.appendChild(style);

// Manejar errores globales
window.addEventListener("error", (event) => {
  console.error("Error global:", event.error);
});

// Limpiar recursos al cerrar la página
window.addEventListener("beforeunload", () => {
  if (webcam) {
    webcam.stop();
  }
});
