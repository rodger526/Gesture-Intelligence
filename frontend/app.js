const video = document.querySelector("#video");
const canvas = document.querySelector("#overlay");
const ctx = canvas.getContext("2d");
const startBtn = document.querySelector("#start");
const stopBtn = document.querySelector("#stop");
let stream = null, socket = null, running = false, sending = false, lastSent = 0;
const $ = id => document.getElementById(id);
const connections = $("connection");

async function start() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:960},height:{ideal:720}, facingMode:"user"},audio:false});
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    $("placeholder").style.display = "none";
    $("camera-state").textContent = "CÁMARA ACTIVA";
    $("tracking-tag").textContent = "● INICIANDO SEGUIMIENTO";
    startBtn.disabled = true; stopBtn.disabled = false; running = true;
    socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/vision`);
    socket.binaryType = "arraybuffer";
    socket.onopen = () => { connections.textContent = "MOTOR CONECTADO"; requestAnimationFrame(sendFrame); };
    socket.onmessage = e => { const data = JSON.parse(e.data); update(data, performance.now()-lastSent); sending = false; };
    socket.onclose = () => { if(running) connections.textContent = "CONEXIÓN INTERRUMPIDA"; };
  } catch(err) {
    alert("No se pudo activar la cámara. Verifica los permisos del navegador y que estés usando localhost o HTTPS.\n\n" + err.message);
    stop();
  }
}
function stop() {
  running = false;
  if(stream) stream.getTracks().forEach(t=>t.stop());
  if(socket) socket.close();
  stream=null; socket=null; video.srcObject=null;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  $("placeholder").style.display="flex"; $("camera-state").textContent="CÁMARA DESCONECTADA";
  $("tracking-tag").textContent="● SIN SEGUIMIENTO"; connections.textContent="SISTEMA EN ESPERA";
  $("gesture").textContent="Esperando gesto"; $("detail").textContent="Activa la cámara y muestra tu mano.";
  $("signal").textContent="—"; $("meter").style.width="0%"; $("fps").textContent="—"; $("latency").textContent="—";
  startBtn.disabled=false; stopBtn.disabled=true;
}
function sendFrame() {
  if(!running) return;
  if(socket && socket.readyState===WebSocket.OPEN && !sending && performance.now()-lastSent>85) {
    sending=true; lastSent=performance.now();
    const temp=document.createElement("canvas"); temp.width=480; temp.height=360;
    temp.getContext("2d").drawImage(video,0,0,480,360);
    temp.toBlob(async blob=>{ if(blob && socket?.readyState===WebSocket.OPEN) socket.send(await blob.arrayBuffer()); else sending=false; },"image/jpeg",0.68);
  }
  requestAnimationFrame(sendFrame);
}
const links=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function update(data, latency) {
  $("fps").textContent=data.server_fps ?? "—"; $("latency").textContent=Math.round(latency);
  if(data.detected) {
    $("tracking-tag").textContent="● MANO DETECTADA"; $("gesture").textContent=data.gesture;
    $("detail").textContent=data.detail || "Seguimiento activo"; $("signal").textContent="ACTIVA"; $("meter").style.width="92%";
    draw(data.landmarks);
    if(data.event) addEvent(data.event);
  } else {
    $("tracking-tag").textContent="● BUSCANDO MANO"; $("gesture").textContent=data.gesture;
    $("detail").textContent=data.detail || "Coloca una mano frente a la cámara"; $("signal").textContent="BUSCANDO"; $("meter").style.width="18%";
    ctx.clearRect(0,0,canvas.width,canvas.height);
  }
}
function draw(points) {
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.lineWidth=3; ctx.strokeStyle="#5ce1d5"; ctx.fillStyle="#e9fffb";
  links.forEach(([a,b])=>{ctx.beginPath();ctx.moveTo(points[a].x*canvas.width,points[a].y*canvas.height);ctx.lineTo(points[b].x*canvas.width,points[b].y*canvas.height);ctx.stroke();});
  points.forEach(p=>{ctx.beginPath();ctx.arc(p.x*canvas.width,p.y*canvas.height,4,0,Math.PI*2);ctx.fill();});
}
function addEvent(name) {
  const list=$("events"); const empty=list.querySelector(".empty"); if(empty) empty.remove();
  const li=document.createElement("li"), label=document.createElement("b"), time=document.createElement("span");
  label.textContent=name; time.textContent=new Date().toLocaleTimeString();
  li.append(label,time); list.prepend(li); while(list.children.length>5) list.lastElementChild.remove();
}
startBtn.addEventListener("click",start); stopBtn.addEventListener("click",stop);
window.addEventListener("beforeunload",stop);
