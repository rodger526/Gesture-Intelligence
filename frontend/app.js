
const video = document.querySelector("#video");
const canvas = document.querySelector("#overlay");
const ctx = canvas.getContext("2d");
const startBtn = document.querySelector("#start");
const stopBtn = document.querySelector("#stop");

let stream = null;
let socket = null;
let running = false;
let sending = false;
let lastSent = 0;
const lastEventTimes = new Map();
const EVENT_DEBOUNCE = 700;
const $ = id => document.getElementById(id);
const connections = $("connection");

const links = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17]
];

const handColors = {
  Left: "#5ce1d5",
  Right: "#ffbd69",
  Desconocida: "#b9a0ff"
};

async function start() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 960 },
        height: { ideal: 720 },
        facingMode: "user"
      },
      audio: false
    });

    video.srcObject = stream;
    await video.play();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    $("placeholder").style.display = "none";
    $("camera-state").textContent = "CÁMARA ACTIVA";
    $("tracking-tag").textContent = "INICIANDO SEGUIMIENTO";

    startBtn.disabled = true;
    stopBtn.disabled = false;
    running = true;

    socket = new WebSocket(
      `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/vision`
    );

    socket.binaryType = "arraybuffer";

    socket.onopen = () => {
      connections.textContent = "MOTOR CONECTADO";
      requestAnimationFrame(sendFrame);
    };

    socket.onmessage = event => {
      try {
        const data = JSON.parse(event.data);
        update(data, performance.now() - lastSent);
      } catch (error) {
        console.error("Error procesando respuesta:", error);
      } finally {
        sending = false;
      }
    };

    socket.onerror = error => {
      console.error("WebSocket error:", error);
      connections.textContent = "ERROR DE CONEXIÓN";
    };

    socket.onclose = () => {
      sending = false;
      if (running) {
        connections.textContent = "CONEXIÓN INTERRUMPIDA";
      }
    };

  } catch (error) {
    alert(
      "No se pudo activar la cámara. Verifica los permisos.\n\n" +
      error.message
    );
    stop();
  }
}

function stop() {
  running = false;
  sending = false;

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }

  if (socket) {
    socket.close();
  }

  stream = null;
  socket = null;
  video.srcObject = null;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  $("placeholder").style.display = "flex";
  $("camera-state").textContent = "CÁMARA DESCONECTADA";
  $("tracking-tag").textContent = "SIN SEGUIMIENTO";
  connections.textContent = "SISTEMA EN ESPERA";

  $("gesture").textContent = "Esperando gesto";
  $("detail").textContent = "Activa la cámara y muestra tus manos.";
  $("signal").textContent = "—";
  $("meter").style.width = "0%";
  $("fps").textContent = "—";
  $("latency").textContent = "—";

  startBtn.disabled = false;
  stopBtn.disabled = true;
}

function sendFrame() {
  if (!running) return;

  if (
    socket &&
    socket.readyState === WebSocket.OPEN &&
    !sending &&
    performance.now() - lastSent > 85
  ) {
    sending = true;
    lastSent = performance.now();

    const temp = document.createElement("canvas");
    temp.width = 480;
    temp.height = 360;

    temp.getContext("2d").drawImage(video, 0, 0, 480, 360);

    temp.toBlob(async blob => {
      if (blob && socket?.readyState === WebSocket.OPEN) {
        try {
          socket.send(await blob.arrayBuffer());
        } catch (error) {
          sending = false;
          console.error("Error enviando frame:", error);
        }
      } else {
        sending = false;
      }
    }, "image/jpeg", 0.68);
  }

  requestAnimationFrame(sendFrame);
}

// Actualiza la interfaz con todas las manos recibidas.
function update(data, latency) {
  $("fps").textContent = data.server_fps ?? "—";
  $("latency").textContent = Math.round(latency);

  const hands = Array.isArray(data.hands)
    ? data.hands
    : data.detected
      ? [{
          handedness: data.handedness || "Desconocida",
          gesture: data.gesture,
          detail: data.detail,
          landmarks: data.landmarks,
          confidence: data.confidence,
          event: data.event,
          gesture_event: data.gesture_event,
          motion_event: data.motion_event
        }]
      : [];

  if (hands.length > 0) {
    $("tracking-tag").textContent =
      `${hands.length} ${hands.length === 1 ? "MANO DETECTADA" : "MANOS DETECTADAS"}`;

    $("signal").textContent = `${hands.length}/2`;

    $("gesture").textContent = hands.map(hand =>
      `${hand.handedness}: ${hand.gesture || "Detectando..."}`
    ).join(" | ");

    $("detail").textContent = hands.map(hand => {
      const movement = hand.motion_event
        ? `Movimiento: ${hand.motion_event}`
        : "Seguimiento activo";

      return `${hand.handedness}: ${hand.detail || movement}`;
    }).join(" · ");

    const averageConfidence =
      hands.reduce(
        (sum, hand) => sum + (hand.confidence || 0),
        0
      ) / hands.length;

    $("meter").style.width =
      `${Math.max(0, Math.min(100, averageConfidence * 100))}%`;

    drawHands(hands);

    hands.forEach(registerHandEvent);

  } else {
    $("tracking-tag").textContent = "BUSCANDO MANOS";
    $("gesture").textContent = "Buscando mano...";
    $("detail").textContent =
      "Coloca una o ambas manos frente a la cámara.";

    $("signal").textContent = "BUSCANDO";
    $("meter").style.width = "0%";

    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
}

// Dibuja todas las manos en el mismo canvas.
function drawHands(hands) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  hands.forEach(hand => {
    if (!hand.landmarks || hand.landmarks.length !== 21) return;

    const points = hand.landmarks;
    const color = handColors[hand.handedness] || handColors.Desconocida;

    ctx.lineWidth = 3;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;

    // Dibujar conexiones.
    links.forEach(([a, b]) => {
      ctx.beginPath();

      ctx.moveTo(
        points[a].x * canvas.width,
        points[a].y * canvas.height
      );

      ctx.lineTo(
        points[b].x * canvas.width,
        points[b].y * canvas.height
      );

      ctx.stroke();
    });

    // Dibujar puntos.
    points.forEach(point => {
      ctx.beginPath();

      ctx.arc(
        point.x * canvas.width,
        point.y * canvas.height,
        4,
        0,
        Math.PI * 2
      );

      ctx.fill();
    });

    // Identificación de la mano.
    const wrist = points[0];

    const label = hand.track_id !== undefined
      ? `${hand.handedness} #${hand.track_id}`
      : hand.handedness;

    ctx.font = "bold 16px Arial";
    ctx.fillStyle = color;

    ctx.fillText(
      `${label}: ${hand.gesture || "Detectando..."}`,
      wrist.x * canvas.width + 10,
      wrist.y * canvas.height + 25
    );

    // Mostrar movimiento detectado.
    if (hand.motion_event) {
      ctx.font = "bold 13px Arial";

      ctx.fillText(
        hand.motion_event,
        wrist.x * canvas.width + 10,
        wrist.y * canvas.height + 45
      );
    }
  });
}

function registerHandEvent(hand) {
  // El movimiento tiene prioridad sobre el evento estático.
  const event =
    hand.motion_event ||
    hand.gesture_event ||
    hand.event;

  if (!event) return;

  const identity =
    hand.track_id ??
    hand.id ??
    hand.handedness ??
    "mano";

  const key = `${identity}:${event}`;
  const now = performance.now();

  const previous = lastEventTimes.get(key) ?? 0;

  if (now - previous < EVENT_DEBOUNCE) {
    return;
  }

  lastEventTimes.set(key, now);

  addEvent(`${hand.handedness}: ${event}`);
}

function addEvent(name) {
  const list = $("events");
  const empty = list.querySelector(".empty");

  if (empty) empty.remove();

  const li = document.createElement("li");
  const label = document.createElement("b");
  const time = document.createElement("span");

  label.textContent = name;
  time.textContent = new Date().toLocaleTimeString();

  li.append(label, time);
  list.prepend(li);

  while (list.children.length > 5) {
    list.lastElementChild.remove();
  }
}

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", stop);
window.addEventListener("beforeunload", stop);
