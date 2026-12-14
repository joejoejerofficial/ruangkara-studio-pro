let ort = null;
const ORT_MODULE_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/ort.min.mjs";

const MODEL_URL = "https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/htdemucs_fp16weights.onnx";
const SAMPLE_RATE = 44100;
const SEGMENT_SECONDS = 7.8;
const N_SAMPLES = Math.round(SEGMENT_SECONDS * SAMPLE_RATE);
const CHANNELS = 2;
const OVERLAP = Math.floor(N_SAMPLES / 4);
const STRIDE = N_SAMPLES - OVERLAP;
const STEMS = ["drums", "bass", "other", "vocals"];
const $ = (id) => document.getElementById(id);

let audioContext = null;
let originalBuffer = null;
let stemBuffers = null;
let session = null;
let currentSources = [];
let currentGains = {};
let currentChain = null;
let muteState = { drums:false, bass:false, other:false, vocals:true };
let soloState = { drums:false, bass:false, other:false, vocals:false };
let isBusy = false;

const setStatus = (message, type="") => {
  const el = $("status"); el.textContent = message; el.className = `status ${type}`.trim();
};
const setProgress = (message, percent=null, indeterminate=false) => {
  $("progressWrap").style.display = "block";
  $("progressText").textContent = message;
  $("progressPct").textContent = percent === null ? "…" : `${Math.round(percent)}%`;
  $("progressBar").classList.toggle("indeterminate", indeterminate);
  $("progressFill").style.width = percent === null ? "35%" : `${Math.max(0,Math.min(100,percent))}%`;
};
const clearProgress = () => { $("progressWrap").style.display = "none"; $("progressBar").classList.remove("indeterminate"); };
const dbToGain = (db) => db <= -59 ? 0 : Math.pow(10, db / 20);
const currentStemDb = (name) => Number($(`gain-${name}`).value);

function getAudioContext() {
  if (!audioContext) audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate:SAMPLE_RATE });
  return audioContext;
}

function drawWaveform(buffer) {
  const canvas = $("waveform");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const data = buffer.getChannelData(0);
  const w = canvas.width, h = canvas.height, step = Math.max(1, Math.floor(data.length / w));
  ctx.clearRect(0,0,w,h); ctx.strokeStyle = "#53e1e8"; ctx.lineWidth = 1; ctx.beginPath();
  for (let x=0; x<w; x++) {
    let min=1, max=-1;
    for (let i=0; i<step; i++) { const v=data[x*step+i] ?? 0; if(v<min)min=v; if(v>max)max=v; }
    ctx.moveTo(x,(1+min)*h/2); ctx.lineTo(x,(1+max)*h/2);
  }
  ctx.stroke();
}

function makeTransitionWindow(segment, overlap) {
  const w = new Float32Array(segment).fill(1);
  for (let i=0; i<overlap; i++) {
    const v = i / overlap;
    w[i] = v;
    w[segment - 1 - i] = v;
  }
  return w;
}

async function decodeAndPrepare(file) {
  if (file.size > 100 * 1024 * 1024) throw new Error("Fail melebihi 100 MB. Cuba fail audio yang lebih kecil.");
  const ctx = getAudioContext();
  if (ctx.state === "suspended") await ctx.resume();
  const raw = await file.arrayBuffer();
  let decoded = await ctx.decodeAudioData(raw.slice(0));
  if (decoded.numberOfChannels > 2) throw new Error("Fail multichannel / surround belum disokong. Gunakan fail mono atau stereo.");
  if (decoded.sampleRate !== SAMPLE_RATE) {
    const length = Math.ceil(decoded.duration * SAMPLE_RATE);
    const offline = new OfflineAudioContext(2, length, SAMPLE_RATE);
    const source = offline.createBufferSource(); source.buffer = decoded; source.connect(offline.destination); source.start(0);
    decoded = await offline.startRendering();
  }
  if (decoded.duration > 240) throw new Error("Untuk build iPhone ini, had awal ialah 4 minit. Cuba klip lebih pendek dahulu; sokongan lagu penuh akan diuji selepas kestabilan memori disahkan.");
  originalBuffer = decoded;
  $("fileMeta").style.display = "block";
  $("fileMeta").innerHTML = `<b>${escapeHtml(file.name)}</b><br>${decoded.duration.toFixed(1)} saat · ${decoded.numberOfChannels} saluran · ${decoded.sampleRate.toLocaleString()} Hz · ${(file.size/1024/1024).toFixed(1)} MB` + '<canvas id="waveform" width="760" height="108"></canvas>';
  drawWaveform(decoded);
  $("separateBtn").disabled = false;
  $("clearBtn").disabled = false;
  setStatus("Lagu sedia. Tekan MULA AI SEPARATION untuk memisahkan 4 stem.", "good");
}

function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }

async function loadModel() {
  if (session) return;
  if (!ort) {
    setStatus("Menyambung enjin AI ONNX…");
    ort = await import(ORT_MODULE_URL);
  }
  setProgress("Memuat turun model AI (±166 MB) dan menyediakan enjin…", null, true);
  // Multi-threaded WASM requires cross-origin isolation headers. GitHub Pages
  // does not provide these by default, so fall back safely to one thread.
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.max(1, Math.min(navigator.hardwareConcurrency || 2, 4))
    : 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
  session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders:["wasm"],
    graphOptimizationLevel:"all"
  });
}

async function separateAllStems() {
  if (!originalBuffer) throw new Error("Sila pilih lagu terlebih dahulu.");
  const total = originalBuffer.length;
  const mix = [
    originalBuffer.getChannelData(0),
    originalBuffer.numberOfChannels > 1 ? originalBuffer.getChannelData(1) : originalBuffer.getChannelData(0)
  ];
  const ctx = getAudioContext();
  const buffers = {};
  const output = {};
  for (const name of STEMS) {
    buffers[name] = ctx.createBuffer(2, total, SAMPLE_RATE);
    output[name] = [buffers[name].getChannelData(0), buffers[name].getChannelData(1)];
  }
  const weight = new Float32Array(total);
  const win = makeTransitionWindow(N_SAMPLES, OVERLAP);
  const chunkBuf = new Float32Array(CHANNELS * N_SAMPLES);
  const nChunks = Math.max(1, Math.ceil(total / STRIDE));

  for (let i=0; i<nChunks; i++) {
    const start = i * STRIDE;
    const end = Math.min(start + N_SAMPLES, total);
    const chunkLength = end - start;
    chunkBuf.fill(0);
    for (let c=0; c<CHANNELS; c++) {
      chunkBuf.subarray(c*N_SAMPLES, c*N_SAMPLES+chunkLength).set(mix[c].subarray(start,end));
    }
    setProgress(`AI sedang mengasingkan stem — segmen ${i+1}/${nChunks}`, ((i)/nChunks)*100, false);
    const tensor = new ort.Tensor("float32", chunkBuf, [1, CHANNELS, N_SAMPLES]);
    const result = await session.run({ mix:tensor });
    if (!result.stems || !result.stems.data) throw new Error("Output model tidak lengkap. Sila cuba lagi.");
    const data = result.stems.data;
    for (let stem=0; stem<4; stem++) {
      for (let c=0; c<CHANNELS; c++) {
        const rowStart = (stem*CHANNELS+c)*N_SAMPLES;
        const out = output[STEMS[stem]][c];
        for (let s=0; s<chunkLength; s++) out[start+s] += data[rowStart+s] * win[s];
      }
    }
    for (let s=0; s<chunkLength; s++) weight[start+s] += win[s];
    // Keep the page responsive between inference chunks.
    await new Promise(resolve => requestAnimationFrame(() => resolve()));
  }
  for (const name of STEMS) {
    for (let c=0; c<CHANNELS; c++) {
      const arr = output[name][c];
      for (let s=0; s<total; s++) arr[s] /= Math.max(weight[s], 1e-8);
    }
  }
  stemBuffers = buffers;
}

function updateStemButtons() {
  for (const name of STEMS) {
    $(`mute-${name}`).classList.toggle("active", muteState[name]);
    $(`solo-${name}`).classList.toggle("active", soloState[name]);
    const db = currentStemDb(name);
    $(`db-${name}`).textContent = db <= -59 ? "OFF" : `${db>0?"+":""}${db} dB`;
  }
}
function stemIsAudible(name) {
  const anySolo = STEMS.some(n => soloState[n]);
  return !muteState[name] && (!anySolo || soloState[name]);
}
function updateLiveGains() {
  for (const name of STEMS) {
    if (currentGains[name]) {
      const value = stemIsAudible(name) ? dbToGain(currentStemDb(name)) : 0;
      currentGains[name].gain.setTargetAtTime(value, getAudioContext().currentTime, .025);
    }
  }
  updateStemButtons();
}
function getMasterSettings() {
  return {
    bass:Number($("bassEQ").value),
    clarity:Number($("clarityEQ").value),
    air:Number($("airEQ").value)
  };
}
function createMasterChain(ctx) {
  const input = ctx.createGain();
  const bass = ctx.createBiquadFilter(); bass.type="lowshelf"; bass.frequency.value=110;
  const clarity = ctx.createBiquadFilter(); clarity.type="peaking"; clarity.frequency.value=3600; clarity.Q.value=.85;
  const air = ctx.createBiquadFilter(); air.type="highshelf"; air.frequency.value=10500;
  const compressor = ctx.createDynamicsCompressor(); compressor.threshold.value=-18; compressor.knee.value=12; compressor.ratio.value=2.4; compressor.attack.value=.012; compressor.release.value=.22;
  const limiter = ctx.createDynamicsCompressor(); limiter.threshold.value=-1.2; limiter.knee.value=0; limiter.ratio.value=20; limiter.attack.value=.003; limiter.release.value=.09;
  input.connect(bass); bass.connect(clarity); clarity.connect(air); air.connect(compressor); compressor.connect(limiter); limiter.connect(ctx.destination);
  const s = getMasterSettings(); bass.gain.value=s.bass; clarity.gain.value=s.clarity; air.gain.value=s.air;
  return {input,bass,clarity,air,compressor,limiter};
}
function updateMasterChain() {
  const s = getMasterSettings();
  $("bassEQv").textContent = `${s.bass>0?"+":""}${s.bass} dB`;
  $("clarityEQv").textContent = `${s.clarity>0?"+":""}${s.clarity} dB`;
  $("airEQv").textContent = `${s.air>0?"+":""}${s.air} dB`;
  if (currentChain) {
    currentChain.bass.gain.setTargetAtTime(s.bass,getAudioContext().currentTime,.03);
    currentChain.clarity.gain.setTargetAtTime(s.clarity,getAudioContext().currentTime,.03);
    currentChain.air.gain.setTargetAtTime(s.air,getAudioContext().currentTime,.03);
  }
}

function stopPlayback() {
  for (const source of currentSources) { try { source.stop(); } catch {} try { source.disconnect(); } catch {} }
  currentSources = [];
  currentGains = {};
  currentChain = null;
  $("playStatus").textContent = "Playback dihentikan.";
}
function startStemPlayback(includeVocals=false) {
  if (!stemBuffers) return;
  stopPlayback();
  const ctx = getAudioContext();
  if (ctx.state === "suspended") ctx.resume();
  if (includeVocals) { muteState.vocals=false; $("gain-vocals").value="0"; }
  else { muteState.vocals=true; $("gain-vocals").value="-60"; }
  const chain = createMasterChain(ctx); currentChain=chain;
  const when = ctx.currentTime + .06;
  for (const name of STEMS) {
    const source = ctx.createBufferSource(); source.buffer=stemBuffers[name];
    const gain = ctx.createGain(); gain.gain.value = stemIsAudible(name) ? dbToGain(currentStemDb(name)) : 0;
    source.connect(gain); gain.connect(chain.input); source.start(when);
    currentSources.push(source); currentGains[name]=gain;
  }
  currentSources[0].onended = () => { currentSources=[]; currentGains={}; currentChain=null; $("playStatus").textContent="Playback selesai."; };
  updateStemButtons(); updateMasterChain();
  $("playStatus").textContent = includeVocals ? "Memainkan mix dengan vokal." : "Memainkan instrumental karaoke.";
}
function startOriginalPlayback() {
  if (!originalBuffer) return;
  stopPlayback();
  const ctx=getAudioContext(); if(ctx.state==="suspended")ctx.resume();
  const chain=createMasterChain(ctx); currentChain=chain;
  const source=ctx.createBufferSource(); source.buffer=originalBuffer; source.connect(chain.input); source.start(ctx.currentTime+.05);
  currentSources=[source]; source.onended=()=>{currentSources=[];currentChain=null;$("playStatus").textContent="Playback lagu asal selesai.";};
  $("playStatus").textContent="Memainkan rakaman asal tanpa pemisahan.";
}

function setKaraokePreset() {
  for (const name of STEMS) { $(`gain-${name}`).value = name==="vocals" ? -60 : 0; muteState[name]=name==="vocals"; soloState[name]=false; }
  updateStemButtons(); updateLiveGains();
}
function setOriginalPreset() {
  for (const name of STEMS) { $(`gain-${name}`).value=0; muteState[name]=false; soloState[name]=false; }
  updateStemButtons(); updateLiveGains();
}

async function renderOfflineMix() {
  const length=stemBuffers.drums.length;
  const offline=new OfflineAudioContext(2,length,SAMPLE_RATE);
  const chain=createMasterChain(offline);
  for (const name of STEMS) {
    const source=offline.createBufferSource(); source.buffer=stemBuffers[name];
    const gain=offline.createGain(); gain.gain.value=stemIsAudible(name)?dbToGain(currentStemDb(name)):0;
    source.connect(gain); gain.connect(chain.input); source.start(0);
  }
  return await offline.startRendering();
}
function encodeWav(buffer, bits=24) {
  const channels=2, frames=buffer.length, bytesPerSample=bits/8, dataBytes=frames*channels*bytesPerSample;
  const ab=new ArrayBuffer(44+dataBytes), view=new DataView(ab);
  const write=(offset,str)=>{for(let i=0;i<str.length;i++)view.setUint8(offset+i,str.charCodeAt(i));};
  write(0,"RIFF");view.setUint32(4,36+dataBytes,true);write(8,"WAVE");write(12,"fmt ");view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,channels,true);view.setUint32(24,SAMPLE_RATE,true);view.setUint32(28,SAMPLE_RATE*channels*bytesPerSample,true);view.setUint16(32,channels*bytesPerSample,true);view.setUint16(34,bits,true);write(36,"data");view.setUint32(40,dataBytes,true);
  const left=buffer.getChannelData(0),right=buffer.getChannelData(1);let offset=44;
  for(let i=0;i<frames;i++)for(const sample of [left[i],right[i]]){
    const v=Math.max(-1,Math.min(1,sample));
    if(bits===16){view.setInt16(offset,v<0?v*0x8000:v*0x7fff,true);offset+=2;}
    else {let n=Math.round(v<0?v*0x800000:v*0x7fffff);if(n<0)n+=0x1000000;view.setUint8(offset,n&255);view.setUint8(offset+1,(n>>8)&255);view.setUint8(offset+2,(n>>16)&255);offset+=3;}
  }
  return new Blob([ab],{type:"audio/wav"});
}
function encodeMp3(buffer, bitrate=320) {
  if (!window.lamejs || !window.lamejs.Mp3Encoder) throw new Error("MP3 encoder tidak berjaya dimuatkan. Pilih WAV atau cuba sambungan internet lain.");
  const encoder=new window.lamejs.Mp3Encoder(2,SAMPLE_RATE,bitrate);
  const left=buffer.getChannelData(0),right=buffer.getChannelData(1),parts=[];
  const block=1152;
  for(let i=0;i<buffer.length;i+=block){
    const end=Math.min(i+block,buffer.length),l=new Int16Array(end-i),r=new Int16Array(end-i);
    for(let j=i;j<end;j++){const a=Math.max(-1,Math.min(1,left[j])),b=Math.max(-1,Math.min(1,right[j]));l[j-i]=a<0?a*32768:a*32767;r[j-i]=b<0?b*32768:b*32767;}
    const encoded=encoder.encodeBuffer(l,r);if(encoded.length)parts.push(new Uint8Array(encoded));
  }
  const tail=encoder.flush();if(tail.length)parts.push(new Uint8Array(tail));
  return new Blob(parts,{type:"audio/mpeg"});
}
function saveBlob(blob, filename) {
  const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=filename;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
}

// Keep a visible native file input for iPhone Safari. Avoid transparent overlays.
$("audioFile").addEventListener("change", async e=>{
  const file=e.currentTarget.files && e.currentTarget.files.length ? e.currentTarget.files[0] : null;
  if(!file){ setStatus("Tiada fail dipilih. Tekan Choose File dan pilih lagu melalui Browse > On My iPhone / iCloud Drive."); return; }
  stopPlayback();stemBuffers=null;$("mixerSection").classList.add("hidden");$("masterSection").classList.add("hidden");$("listenSection").classList.add("hidden");$("exportSection").classList.add("hidden");
  $("separateBtn").disabled=true;$("clearBtn").disabled=true;setStatus("Membaca fail audio…");
  try{await decodeAndPrepare(file);}catch(err){console.error("RuangKara file decode error:",err);setStatus(`Fail dipilih tetapi tidak dapat dibaca: ${err.message||String(err)}. Cuba MP3 atau WAV yang biasa.`,"bad");$("audioFile").value="";}
});

$("dropZone").addEventListener("dragover",e=>{e.preventDefault();$("dropZone").style.borderColor="var(--cyan)";});
$("dropZone").addEventListener("dragleave",()=>{$("dropZone").style.borderColor="";});
$("dropZone").addEventListener("drop",async e=>{e.preventDefault();$("dropZone").style.borderColor="";const file=e.dataTransfer.files?.[0];if(!file)return;$("audioFile").files=e.dataTransfer.files;$("audioFile").dispatchEvent(new Event("change"));});

$("separateBtn").addEventListener("click",async()=>{
  if(isBusy||!originalBuffer)return;isBusy=true;$("separateBtn").disabled=true;$("clearBtn").disabled=true;
  try{
    setStatus("Menyediakan model AI. Kali pertama mungkin mengambil masa kerana model sekitar 166 MB…");
    await loadModel();
    setProgress("Model sedia. Menganalisis audio…",0,false);
    await separateAllStems();
    setProgress("Pemisahan selesai.",100,false);
    setKaraokePreset();
    $("mixerSection").classList.remove("hidden");$("masterSection").classList.remove("hidden");$("listenSection").classList.remove("hidden");$("exportSection").classList.remove("hidden");
    setStatus("Berjaya! Empat stem telah diasingkan. Dengar dahulu sebelum eksport.","good");
  }catch(err){console.error(err);setStatus(`Tidak berjaya: ${err.message||err}. Cuba klip lebih pendek atau gunakan komputer untuk pemprosesan.`,"bad");}
  finally{isBusy=false;$("separateBtn").disabled=!originalBuffer;$("clearBtn").disabled=!originalBuffer;}
});

for(const name of STEMS){
  $(`gain-${name}`).addEventListener("input",()=>{updateStemButtons();updateLiveGains();});
  $(`mute-${name}`).addEventListener("click",()=>{muteState[name]=!muteState[name];updateLiveGains();});
  $(`solo-${name}`).addEventListener("click",()=>{soloState[name]=!soloState[name];updateLiveGains();});
}
for(const id of ["bassEQ","clarityEQ","airEQ"])$(id).addEventListener("input",updateMasterChain);
$("karaokePreset").addEventListener("click",setKaraokePreset);
$("originalPreset").addEventListener("click",setOriginalPreset);
$("resetMix").addEventListener("click",()=>{setKaraokePreset();for(const id of ["bassEQ","clarityEQ","airEQ"])$(id).value=0;updateMasterChain();});
$("playKaraoke").addEventListener("click",()=>startStemPlayback(false));
$("playOriginal").addEventListener("click",startOriginalPlayback);
$("stopBtn").addEventListener("click",stopPlayback);
$("vocalToggle").addEventListener("click",()=>{const on=muteState.vocals;muteState.vocals=!on;$("gain-vocals").value=on?0:-60;$("vocalToggle").textContent=`Vokal: ${on?"ON":"OFF"}`;updateLiveGains();});
$("exportBtn").addEventListener("click",async()=>{
  if(!stemBuffers)return;const btn=$("exportBtn");btn.disabled=true;$("exportStatus").textContent="Merender mix dan menyediakan fail eksport…";
  try{
    const rendered=await renderOfflineMix();const format=$("exportFormat").value;let blob,ext;
    if(format==="wav24"){blob=encodeWav(rendered,24);ext="wav";}
    else if(format==="wav16"){blob=encodeWav(rendered,16);ext="wav";}
    else if(format==="mp3_320"){blob=encodeMp3(rendered,320);ext="mp3";}
    else{blob=encodeMp3(rendered,192);ext="mp3";}
    const base=(originalBuffer&&$("fileMeta").textContent.match(/^[^\n]+/)?.[0]||"ruangkara").replace(/\.[^.]+$/ ,"").replace(/[^a-z0-9-_]+/gi,"_").slice(0,48)||"ruangkara";
    saveBlob(blob,`${base}_karaoke_mix.${ext}`);$("exportStatus").textContent=`Siap! Fail ${ext.toUpperCase()} telah dijana.`;
  }catch(err){console.error(err);$("exportStatus").textContent=`Eksport gagal: ${err.message||err}`;}
  finally{btn.disabled=false;}
});

$("clearBtn").addEventListener("click",()=>{
  stopPlayback();originalBuffer=null;stemBuffers=null;$("audioFile").value="";$("fileMeta").style.display="none";$("fileMeta").textContent="";
  for(const id of ["mixerSection","masterSection","listenSection","exportSection"])$(id).classList.add("hidden");
  $("separateBtn").disabled=true;$("clearBtn").disabled=true;clearProgress();setStatus("Pilih lagu untuk bermula.");$("playStatus").textContent="Pilih mod untuk mendengar hasil.";$("exportStatus").textContent="Export akan menggunakan tetapan mixer dan master chain semasa.";
});

// Keep the browser's audio context alive only after an explicit user gesture.
document.addEventListener("visibilitychange",()=>{if(document.hidden)stopPlayback();});

window.addEventListener("error", event => {
  console.error("RuangKara runtime error:", event.error || event.message);
  const status = document.getElementById("status");
  if (status) { status.textContent = "Ralat aplikasi: " + (event.message || "Sila refresh halaman dan cuba lagi."); status.className = "status bad"; }
});
window.addEventListener("unhandledrejection", event => { console.error("RuangKara async error:", event.reason); });
document.addEventListener("DOMContentLoaded", () => {
  const status = document.getElementById("status");
  if (status) status.textContent = "Sedia. Tekan Choose File untuk memilih lagu daripada Files.";
});
