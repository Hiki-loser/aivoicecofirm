#!/usr/bin/env python3
"""AI Fake Voice Detector — Web Demo.

Usage:
    python demo.py --model models/model_svm.pkl
    python demo.py --model models/model_svm.pkl --port 8080

Open http://localhost:5000 in your browser, upload an audio file,
and get instant real/fake classification with confidence scores.
"""

import argparse
import base64
import io
import os
import sys
import warnings
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from flask import Flask, request, jsonify, send_from_directory

from src.detector import AIVoiceDetector

app = Flask(__name__)
detector = None

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI 语音真伪检测器</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
  min-height: 100vh; color: #e0e0e0;
}
.container { max-width: 800px; margin: 0 auto; padding: 40px 20px; }
.header { text-align: center; margin-bottom: 40px; }
.header h1 { font-size: 2.2em; font-weight: 700; color: #fff; margin-bottom: 8px; }
.header p { color: #888; font-size: 1.05em; }

.upload-zone {
  border: 3px dashed #444;
  border-radius: 20px;
  padding: 60px 30px;
  text-align: center;
  cursor: pointer;
  transition: all 0.3s;
  background: rgba(255,255,255,0.03);
  margin-bottom: 30px;
}
.upload-zone:hover, .upload-zone.dragover {
  border-color: #6c5ce7;
  background: rgba(108,92,231,0.08);
}
.upload-icon { font-size: 3em; margin-bottom: 15px; }
.upload-zone h3 { color: #ccc; margin-bottom: 8px; }
.upload-zone p { color: #666; font-size: 0.9em; }
input[type="file"] { display: none; }

.file-info {
  display: none;
  background: rgba(255,255,255,0.05);
  border-radius: 12px;
  padding: 16px 20px;
  margin-bottom: 20px;
  align-items: center;
  gap: 12px;
}
.file-info.show { display: flex; }
.file-info .name { flex: 1; color: #fff; font-weight: 500; }
.file-info .size { color: #888; font-size: 0.9em; }

.btn {
  display: inline-block;
  padding: 14px 40px;
  border: none; border-radius: 12px;
  font-size: 1.1em; font-weight: 600;
  cursor: pointer;
  transition: all 0.3s;
}
.btn-primary {
  background: linear-gradient(135deg, #6c5ce7, #a855f7);
  color: #fff;
  width: 100%;
}
.btn-primary:hover { transform: translateY(-1px); box-shadow: 0 8px 25px rgba(108,92,231,0.4); }
.btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; box-shadow: none; }

.result { display: none; margin-top: 30px; }
.result.show { display: block; }

.result-card {
  border-radius: 20px;
  padding: 30px;
  text-align: center;
  margin-bottom: 20px;
}
.result-card.real { background: linear-gradient(135deg, rgba(0,200,83,0.15), rgba(0,230,118,0.08)); border: 1px solid rgba(0,200,83,0.3); }
.result-card.fake { background: linear-gradient(135deg, rgba(255,23,68,0.15), rgba(255,82,82,0.08)); border: 1px solid rgba(255,23,68,0.3); }

.result-label { font-size: 2em; font-weight: 800; margin-bottom: 8px; }
.real .result-label { color: #00e676; }
.fake .result-label { color: #ff5252; }

.confidence-bar {
  background: rgba(255,255,255,0.1);
  border-radius: 20px;
  height: 40px;
  margin: 20px 0;
  position: relative;
  overflow: hidden;
}
.confidence-fill {
  height: 100%;
  border-radius: 20px;
  transition: width 0.6s ease;
  display: flex; align-items: center;
  padding-left: 16px;
  font-weight: 700;
  font-size: 0.95em;
  color: #fff;
}
.confidence-fill.real-fill { background: linear-gradient(90deg, #00c853, #00e676); float: left; }
.confidence-fill.fake-fill { background: linear-gradient(90deg, #d50000, #ff5252); float: right; }

.prob-row {
  display: flex;
  justify-content: space-between;
  padding: 10px 0;
  border-bottom: 1px solid rgba(255,255,255,0.06);
}
.prob-row:last-child { border-bottom: none; }
.prob-row .label { color: #aaa; }
.prob-row .value { font-weight: 600; color: #fff; }

.spinner {
  display: none;
  width: 40px; height: 40px;
  margin: 20px auto;
  border: 3px solid rgba(255,255,255,0.15);
  border-top-color: #6c5ce7;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}
.spinner.show { display: block; }
@keyframes spin { to { transform: rotate(360deg); } }

.plot-container { display: none; margin-top: 20px; }
.plot-container.show { display: block; }
.plot-container img { width: 100%; border-radius: 12px; }

.footer { text-align: center; color: #555; font-size: 0.85em; margin-top: 50px; }

.mode-tabs { display: flex; gap: 8px; margin-bottom: 20px; }
.mode-tab {
  flex: 1; padding: 12px;
  text-align: center; cursor: pointer;
  border-radius: 12px;
  border: 1px solid #333;
  background: rgba(255,255,255,0.03);
  color: #888; font-weight: 600;
  transition: all 0.3s;
}
.mode-tab.active { background: rgba(108,92,231,0.15); border-color: #6c5ce7; color: #a78bfa; }

.recorder { display: none; }
.recorder.show { display: block; }
.recorder-box {
  border: 2px solid #333;
  border-radius: 20px;
  padding: 40px 30px;
  text-align: center;
  background: rgba(255,255,255,0.03);
  margin-bottom: 20px;
}
.recorder-box.recording {
  border-color: #ff5252;
  background: rgba(255,23,68,0.06);
  animation: pulse-border 1.5s infinite;
}
@keyframes pulse-border {
  0%, 100% { border-color: #ff5252; }
  50% { border-color: rgba(255,23,68,0.3); }
}
.record-icon {
  width: 72px; height: 72px;
  border-radius: 50%;
  background: #ff5252;
  margin: 0 auto 20px;
  display: flex; align-items: center; justify-content: center;
  cursor: pointer;
  transition: all 0.3s;
  box-shadow: 0 4px 20px rgba(255,23,68,0.3);
}
.record-icon:hover { transform: scale(1.05); }
.record-icon.recording { animation: pulse-icon 1s infinite; }
@keyframes pulse-icon {
  0%, 100% { box-shadow: 0 4px 20px rgba(255,23,68,0.3); }
  50% { box-shadow: 0 4px 40px rgba(255,23,68,0.6); }
}
.record-icon .dot {
  width: 28px; height: 28px;
  border-radius: 4px;
  background: #fff;
  transition: all 0.3s;
}
.record-icon.recording .dot { border-radius: 50%; }
.record-timer { font-size: 2em; font-weight: 700; color: #fff; margin-bottom: 8px; }
.record-hint { color: #666; font-size: 0.9em; }
.record-hint.recording { color: #ff5252; }

.wave-viz {
  display: flex; align-items: flex-end;
  justify-content: center;
  gap: 3px;
  height: 48px;
  margin: 15px 0;
}
.wave-bar {
  width: 4px;
  border-radius: 2px;
  background: #444;
  transition: height 0.1s;
}
.wave-bar.active { background: #ff5252; }

.uploader { display: block; }
.uploader.hide { display: none; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>AI 语音真伪检测器</h1>
    <p>上传或录制音频，检测是否为 AI 生成语音</p>
  </div>

  <div class="mode-tabs">
    <div class="mode-tab active" id="tabUpload" onclick="switchMode('upload')">&#128196; 上传文件</div>
    <div class="mode-tab" id="tabRecord" onclick="switchMode('record')">&#127897; 录音检测</div>
  </div>

  <div class="uploader" id="uploader">
    <div class="upload-zone" id="dropZone">
      <div class="upload-icon">&#127925;</div>
      <h3>拖拽音频文件到此处</h3>
      <p>或点击选择文件 &middot; 支持 WAV / MP3 / FLAC / OGG</p>
      <input type="file" id="fileInput" accept="audio/*">
    </div>
    <div class="file-info" id="fileInfo">
      <span>&#127925;</span>
      <span class="name" id="fileName"></span>
      <span class="size" id="fileSize"></span>
    </div>
  </div>

  <div class="recorder" id="recorder">
    <div class="recorder-box" id="recorderBox">
      <div class="record-icon" id="recordBtn" onclick="toggleRecord()">
        <div class="dot"></div>
      </div>
      <div class="record-timer" id="recordTimer">00:00</div>
      <div class="record-hint" id="recordHint">点击开始录音</div>
      <div class="wave-viz" id="waveViz"></div>
    </div>
    <div class="file-info" id="recordFileInfo">
      <span>&#127897;</span>
      <span class="name" id="recordFileName"></span>
      <span class="size" id="recordFileSize"></span>
    </div>
  </div>

  <button class="btn btn-primary" id="analyzeBtn" disabled>开始分析</button>
  <div class="spinner" id="spinner"></div>

  <div class="result" id="result">
    <div class="result-card" id="resultCard">
      <div class="result-label" id="resultLabel"></div>
      <div style="color:#888;margin-bottom:10px;">置信度: <span id="resultConf" style="color:#fff;font-weight:600;"></span></div>
      <div class="confidence-bar">
        <div class="confidence-fill real-fill" id="realBar" style="width:50%">真实 50%</div>
      </div>
      <div class="prob-row"><span class="label">真实人声概率</span><span class="value" id="realProb">-</span></div>
      <div class="prob-row"><span class="label">AI 伪造概率</span><span class="value" id="fakeProb">-</span></div>
    </div>
    <div class="plot-container" id="plotContainer">
      <img id="plotImage" src="" alt="音频分析图">
    </div>
  </div>

  <div class="footer">
    AI Voice Detector &middot; Signal Processing + SVM
  </div>
</div>

<script>
let mode = 'upload';
let selectedFile = null;
let recordStart = 0;
let recordTimerInterval = null;
let audioContext = null;
let analyser = null;
let waveInterval = null;
let scriptProcessor = null;
let micStream = null;
let pcmBuffer = [];  // raw Float32 PCM samples

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const analyzeBtn = document.getElementById('analyzeBtn');
const spinner = document.getElementById('spinner');
const result = document.getElementById('result');
const resultCard = document.getElementById('resultCard');
const resultLabel = document.getElementById('resultLabel');
const resultConf = document.getElementById('resultConf');
const realBar = document.getElementById('realBar');
const realProb = document.getElementById('realProb');
const fakeProb = document.getElementById('fakeProb');
const plotContainer = document.getElementById('plotContainer');
const plotImage = document.getElementById('plotImage');
const recorderBox = document.getElementById('recorderBox');
const recordBtn = document.getElementById('recordBtn');
const recordTimer = document.getElementById('recordTimer');
const recordHint = document.getElementById('recordHint');
const recordFileInfo = document.getElementById('recordFileInfo');
const recordFileName = document.getElementById('recordFileName');
const recordFileSize = document.getElementById('recordFileSize');
const waveViz = document.getElementById('waveViz');

// Build wave visualization bars
for (let i = 0; i < 40; i++) {
  const bar = document.createElement('div');
  bar.className = 'wave-bar';
  bar.id = 'wb' + i;
  waveViz.appendChild(bar);
}

function switchMode(m) {
  mode = m;
  document.getElementById('tabUpload').classList.toggle('active', m === 'upload');
  document.getElementById('tabRecord').classList.toggle('active', m === 'record');
  document.getElementById('uploader').classList.toggle('hide', m !== 'upload');
  document.getElementById('recorder').classList.toggle('show', m === 'record');
  updateAnalyzeBtn();
}

function updateAnalyzeBtn() {
  analyzeBtn.disabled = !selectedFile;
}

// --- Upload logic ---
dropZone.addEventListener('click', () => { if (mode === 'upload') fileInput.click(); });
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => { if (e.target.files.length) selectFile(e.target.files[0]); });

function selectFile(file) {
  selectedFile = file;
  fileName.textContent = file.name;
  fileSize.textContent = formatSize(file.size);
  fileInfo.classList.add('show');
  updateAnalyzeBtn();
  result.classList.remove('show');
  plotContainer.classList.remove('show');
}

// --- Recording logic (raw PCM -> WAV) ---
async function toggleRecord() {
  if (audioContext && audioContext.state === 'running') {
    stopRecording();
    return;
  }
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    const source = audioContext.createMediaStreamSource(micStream);

    // Analyser for waveform visualization
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);

    // ScriptProcessor to capture raw PCM at 16kHz
    scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
    source.connect(scriptProcessor);
    scriptProcessor.connect(audioContext.destination);

    pcmBuffer = [];
    scriptProcessor.onaudioprocess = function(e) {
      const input = e.inputBuffer.getChannelData(0);
      pcmBuffer.push(new Float32Array(input));
    };

    recordStart = Date.now();
    recordTimerInterval = setInterval(updateTimer, 100);
    updateTimer();

    recorderBox.classList.add('recording');
    recordBtn.classList.add('recording');
    recordHint.textContent = '正在录音... 点击停止';
    recordHint.classList.add('recording');
    recordFileInfo.classList.remove('show');
    result.classList.remove('show');
    analyzeBtn.disabled = true;

    // Waveform visualization
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    waveInterval = setInterval(() => {
      analyser.getByteFrequencyData(dataArray);
      updateWaveBars(dataArray);
    }, 80);
  } catch (e) {
    alert('无法访问麦克风: ' + e.message);
  }
}

function stopRecording() {
  // Disconnect processing nodes
  if (scriptProcessor) {
    scriptProcessor.disconnect();
    scriptProcessor = null;
  }
  if (micStream) {
    micStream.getTracks().forEach(t => t.stop());
    micStream = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  clearInterval(recordTimerInterval);
  clearInterval(waveInterval);
  updateWaveBars(new Uint8Array(analyser ? analyser.frequencyBinCount : 128).fill(0));

  recorderBox.classList.remove('recording');
  recordBtn.classList.remove('recording');
  recordHint.textContent = '录音完成，点击可重新录制';
  recordHint.classList.remove('recording');
  recordTimer.textContent = '00:00';

  if (pcmBuffer.length === 0) return;

  // Concatenate all PCM chunks
  const totalLen = pcmBuffer.reduce((sum, a) => sum + a.length, 0);
  const pcm = new Float32Array(totalLen);
  let offset = 0;
  for (const chunk of pcmBuffer) {
    pcm.set(chunk, offset);
    offset += chunk.length;
  }

  // Encode as 16-bit PCM WAV
  const wavBlob = encodeWav(pcm, 16000);
  selectedFile = new File([wavBlob],
    'recording_' + new Date().toISOString().replace(/[:.]/g,'-') + '.wav',
    { type: 'audio/wav' });
  recordFileName.textContent = selectedFile.name;
  recordFileSize.textContent = formatSize(selectedFile.size);
  recordFileInfo.classList.add('show');
  updateAnalyzeBtn();
}

function encodeWav(samples, sampleRate) {
  // Convert Float32 [-1,1] to Int16
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  function writeStr(offset, str) {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  }

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);          // chunk size
  view.setUint16(20, 1, true);           // PCM
  view.setUint16(22, 1, true);           // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);  // byte rate
  view.setUint16(32, 2, true);           // block align
  view.setUint16(34, 16, true);          // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, numSamples * 2, true);

  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

function updateTimer() {
  const elapsed = Math.floor((Date.now() - recordStart) / 1000);
  const m = String(Math.floor(elapsed / 60)).padStart(2, '0');
  const s = String(elapsed % 60).padStart(2, '0');
  recordTimer.textContent = m + ':' + s;
}

function updateWaveBars(dataArray) {
  const step = Math.floor(dataArray.length / 40);
  for (let i = 0; i < 40; i++) {
    const val = dataArray[i * step] / 255;
    const bar = document.getElementById('wb' + i);
    bar.style.height = Math.max(2, val * 44) + 'px';
    bar.classList.toggle('active', val > 0.15);
  }
}

// --- Analyze ---
analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  spinner.classList.add('show');
  result.classList.remove('show');
  plotContainer.classList.remove('show');

  const formData = new FormData();
  formData.append('audio', selectedFile);

  try {
    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json();

    if (data.error) {
      alert('分析失败: ' + data.error);
      return;
    }

    resultLabel.textContent = data.label === 'Real' ? '真实人声' : 'AI 伪造语音';
    resultCard.className = 'result-card ' + (data.label === 'Real' ? 'real' : 'fake');
    resultConf.textContent = (data.confidence * 100).toFixed(1) + '%';

    const rp = data.real_probability;
    const fp = data.fake_probability;
    realBar.style.width = (rp * 100) + '%';
    realBar.textContent = '真实 ' + (rp * 100).toFixed(1) + '%';
    realBar.style.background = rp > 0.5
      ? 'linear-gradient(90deg, #00c853, #00e676)'
      : 'rgba(255,255,255,0.15)';

    realProb.textContent = (rp * 100).toFixed(2) + '%';
    fakeProb.textContent = (fp * 100).toFixed(2) + '%';

    if (data.plot) {
      plotImage.src = 'data:image/png;base64,' + data.plot;
      plotContainer.classList.add('show');
    }

    result.classList.add('show');
  } catch (e) {
    alert('请求失败: ' + e.message);
  } finally {
    spinner.classList.remove('show');
    analyzeBtn.disabled = false;
  }
});

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024*1024) return (bytes/1024).toFixed(1) + ' KB';
  return (bytes/(1024*1024)).toFixed(1) + ' MB';
}
</script>
</body>
</html>"""


@app.route('/')
def index():
    return HTML


@app.route('/predict', methods=['POST'])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error': '未上传文件'}), 400

    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400

    # Save temp file
    ext = os.path.splitext(file.filename)[1] or '.wav'
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        result = detector.predict(tmp_path)

        # Generate spectrogram/waveform plot as base64
        plot_b64 = _generate_plot(tmp_path, result)

        result['plot'] = plot_b64
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.unlink(tmp_path)


def _generate_plot(audio_path, result):
    """Generate a spectrogram + waveform analysis plot, return base64 PNG."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import librosa
        import librosa.display

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        y, _ = librosa.effects.trim(y, top_db=20)

        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        fig.suptitle(
            f'Prediction: {result["label"]} (confidence: {result["confidence"]:.2%})',
            fontsize=13, fontweight='bold',
            color='#00e676' if result['label'] == 'Real' else '#ff5252'
        )
        fig.patch.set_facecolor('#1a1a2e')

        for ax in axes.flat:
            ax.set_facecolor('#16213e')
            ax.tick_params(colors='#aaa', labelsize=8)
            for spine in ax.spines.values():
                spine.set_color('#333')

        # Waveform
        ax = axes[0, 0]
        times = np.arange(len(y)) / sr
        ax.plot(times, y, color='#6c5ce7', linewidth=0.5)
        ax.set_title('Waveform', color='#ccc', fontsize=10)
        ax.set_xlabel('Time (s)', color='#888')
        ax.set_ylabel('Amplitude', color='#888')

        # Mel spectrogram
        ax = axes[0, 1]
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=256)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        librosa.display.specshow(mel_db, sr=sr, x_axis='time', y_axis='mel',
                                  ax=ax, hop_length=256, cmap='magma')
        ax.set_title('Mel Spectrogram', color='#ccc', fontsize=10)

        # F0 contour
        ax = axes[1, 0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            f0, voiced, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr)
        f0_times = librosa.times_like(f0, sr=sr)
        ax.plot(f0_times, f0, color='#a855f7', linewidth=0.8)
        ax.set_title('F0 (Pitch)', color='#ccc', fontsize=10)
        ax.set_xlabel('Time (s)', color='#888')
        ax.set_ylabel('Hz', color='#888')

        # Spectral centroid + flatness
        ax = axes[1, 1]
        cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=2048, hop_length=256)[0]
        cent_times = librosa.times_like(cent, sr=sr, hop_length=256)
        ax.plot(cent_times, cent / 1000, color='#00e676', linewidth=0.8, label='Centroid (kHz)')
        flat = librosa.feature.spectral_flatness(y=y, n_fft=2048, hop_length=256)[0]
        flat_times = librosa.times_like(flat, sr=sr, hop_length=256)
        ax2 = ax.twinx()
        ax2.plot(flat_times, flat, color='#ff5252', linewidth=0.6, alpha=0.7, label='Flatness')
        ax.set_title('Spectral Centroid & Flatness', color='#ccc', fontsize=10)
        ax.set_xlabel('Time (s)', color='#888')
        ax.set_ylabel('kHz', color='#00e676')
        ax2.set_ylabel('Flatness', color='#ff5252')
        ax2.tick_params(colors='#ff5252', labelsize=7)
        ax.tick_params(colors='#00e676', labelsize=7)

        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                     facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception:
        return None


def main():
    global detector

    parser = argparse.ArgumentParser(description='AI Fake Voice Detector Web Demo')
    parser.add_argument('--model', required=True, help='Path to trained model (.pkl)')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    parser.add_argument('--host', default='127.0.0.1', help='Server host')
    args = parser.parse_args()

    print(f'Loading model from {args.model}...')
    detector = AIVoiceDetector()
    detector.load(args.model)
    print(f'Model loaded. Classifier: {type(detector.clf).__name__}')

    print(f'\n  AI Fake Voice Detector Web Demo')
    print(f'  Open http://{args.host}:{args.port} in your browser')
    print(f'  Press Ctrl+C to stop\n')

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
