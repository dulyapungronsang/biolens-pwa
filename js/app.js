/**
 * BioLens Main Application Controller
 * Manages iPad camera lifecycle, Photo Upload analysis, real-time detection loop,
 * telemetry panel updates, Face DB enrollment/CRUD, and snapshot composition.
 */

import { VisionEngine } from './vision.js';
import { analyzeFace, analyzePose, analyzeHand } from './geometry.js';
import {
  FaceRegistryDB,
  extractGeometricDescriptor,
  extractAppearanceDescriptor,
  captureFaceThumbnail
} from './face-db.js';
import { renderOverlay } from './renderer.js';

const vision = new VisionEngine();
const faceDB = new FaceRegistryDB();

// Application state
const appState = {
  sourceType: 'none', // 'camera' | 'photo' | 'none'
  facingMode: 'user',
  mirrored: true,
  frozen: false,
  stream: null,
  rafId: null,
  lastVideoTime: -1,
  lastUiUpdate: 0,
  fpsFrames: 0,
  fpsTime: performance.now(),
  fps: 0,
  layers: {
    face: true,
    pose: true,
    hands: true,
    measures: true,
    mesh: false
  },
  latest: {
    faces: [],
    recognitions: [],
    descriptors: [],
    pose: null,
    hands: []
  },
  snapshots: [],
  activeSnapIndex: 0,
  pendingEnroll: null,
  enrollMode: 'new'
};

// DOM References
const $ = (id) => document.getElementById(id);
const els = {
  video: $('cameraVideo'),
  photoPreview: $('photoPreview'),
  canvas: $('overlayCanvas'),
  viewfinder: $('viewfinder'),
  startOverlay: $('startOverlay'),
  startError: $('startError'),
  modelProgress: $('modelProgress'),
  progressFill: $('progressFill'),
  progressLabel: $('progressLabel'),
  statusDot: $('statusDot'),
  statusText: $('statusText'),
  fpsReadout: $('fpsReadout'),

  btnStartCamera: $('btnStartCamera'),
  btnStartPhoto: $('btnStartPhoto'),
  btnStartDemo: $('btnStartDemo'),
  btnFlipCamera: $('btnFlipCamera'),
  btnMirror: $('btnMirror'),
  btnUploadPhoto: $('btnUploadPhoto'),
  photoFileInput: $('photoFileInput'),
  btnFreeze: $('btnFreeze'),
  btnTogglePanel: $('btnTogglePanel'),
  btnShutter: $('btnShutter'),
  btnSaveFaceQuick: $('btnSaveFaceQuick'),
  btnSaveFaceFromDb: $('btnSaveFaceFromDb'),
  btnOpenSnapshots: $('btnOpenSnapshots'),
  latestSnapImg: $('latestSnapImg'),
  snapCountBadge: $('snapCountBadge'),

  telemetryPanel: $('telemetryPanel'),
  tabFaceSub: $('tabFaceSub'),
  tabPoseSub: $('tabPoseSub'),
  tabHandsSub: $('tabHandsSub'),
  tabDbSub: $('tabDbSub'),

  // Face telemetry fields
  recogName: $('recogName'),
  recogMeta: $('recogMeta'),
  recogScore: $('recogScore'),
  faceShapeBadge: $('faceShapeBadge'),
  mFaceLength: $('mFaceLength'),
  mCheekWidth: $('mCheekWidth'),
  mForeheadWidth: $('mForeheadWidth'),
  mJawWidth: $('mJawWidth'),
  mFaceRatio: $('mFaceRatio'),
  mGoldenScore: $('mGoldenScore'),
  mFaceSymmetry: $('mFaceSymmetry'),
  mThirdsText: $('mThirdsText'),
  thirdUpper: $('thirdUpper'),
  thirdMid: $('thirdMid'),
  thirdLower: $('thirdLower'),
  headPoseBadge: $('headPoseBadge'),
  mIPD: $('mIPD'),
  mEyeWidths: $('mEyeWidths'),
  mEyeOpen: $('mEyeOpen'),
  mBrowGap: $('mBrowGap'),
  mNoseDim: $('mNoseDim'),
  mMouthDim: $('mMouthDim'),
  mHeadAngles: $('mHeadAngles'),

  // Pose telemetry fields
  postureBadge: $('postureBadge'),
  mShoulderWidth: $('mShoulderWidth'),
  mShoulderTilt: $('mShoulderTilt'),
  mHipWidth: $('mHipWidth'),
  mHipTilt: $('mHipTilt'),
  mShoulderHipRatio: $('mShoulderHipRatio'),
  mSpineTilt: $('mSpineTilt'),
  mElbowAngles: $('mElbowAngles'),
  mShoulderAngles: $('mShoulderAngles'),
  mHipAngles: $('mHipAngles'),
  mKneeAngles: $('mKneeAngles'),

  // Hands & Face DB
  handsContainer: $('handsContainer'),
  savedFacesList: $('savedFacesList'),
  thresholdSlider: $('thresholdSlider'),
  thresholdVal: $('thresholdVal'),
  btnExportFaces: $('btnExportFaces'),
  btnImportFaces: $('btnImportFaces'),
  importJsonInput: $('importJsonInput'),

  // Save Face Modal
  saveFaceModal: $('saveFaceModal'),
  btnCloseSaveModal: $('btnCloseSaveModal'),
  btnCancelSaveFace: $('btnCancelSaveFace'),
  btnConfirmSaveFace: $('btnConfirmSaveFace'),
  enrollThumb: $('enrollThumb'),
  enrollShapeSummary: $('enrollShapeSummary'),
  enrollModeSwitch: $('enrollModeSwitch'),
  enrollNewFields: $('enrollNewFields'),
  enrollExistingFields: $('enrollExistingFields'),
  faceNameInput: $('faceNameInput'),
  faceNoteInput: $('faceNoteInput'),
  existingFaceSelect: $('existingFaceSelect'),

  // Snapshot Modal
  snapshotModal: $('snapshotModal'),
  btnCloseSnapModal: $('btnCloseSnapModal'),
  activeSnapImg: $('activeSnapImg'),
  snapMetaLine: $('snapMetaLine'),
  snapshotStrip: $('snapshotStrip'),
  btnDownloadSnap: $('btnDownloadSnap'),
  btnShareSnap: $('btnShareSnap'),
  btnDownloadReport: $('btnDownloadReport'),

  toast: $('toast')
};

const ctx = els.canvas.getContext('2d');
let toastTimer = null;

function showToast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 2600);
}

function setStatus(state, text) {
  els.statusDot.className = `status-dot ${state}`;
  els.statusText.textContent = text;
}

function showStartError(msg) {
  els.startError.textContent = msg;
  els.startError.classList.add('visible');
}

function clearStartError() {
  els.startError.classList.remove('visible');
  els.startError.textContent = '';
}

function updateCanvasSize() {
  const rect = els.viewfinder.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (els.canvas.width !== w || els.canvas.height !== h) {
    els.canvas.width = w;
    els.canvas.height = h;
  }
  return { cssW: rect.width, cssH: rect.height, dpr };
}

function getActiveSource() {
  if (appState.sourceType === 'camera' && els.video.videoWidth > 0) {
    return {
      el: els.video,
      w: els.video.videoWidth,
      h: els.video.videoHeight,
      fit: 'cover',
      mirrored: appState.mirrored
    };
  }
  if (appState.sourceType === 'photo' && els.photoPreview.naturalWidth > 0) {
    return {
      el: els.photoPreview,
      w: els.photoPreview.naturalWidth,
      h: els.photoPreview.naturalHeight,
      fit: 'contain',
      mirrored: false
    };
  }
  return null;
}

/* ==========================================================================
   Vision Initialization & Camera Control
   ========================================================================== */

async function ensureVisionReady() {
  if (vision.ready) return true;
  els.modelProgress.classList.add('visible');
  setStatus('loading', 'กำลังโหลดโมเดล AI...');
  try {
    await vision.init((pct, label) => {
      els.progressFill.style.width = `${pct}%`;
      els.progressLabel.textContent = label;
    });
    els.modelProgress.classList.remove('visible');
    return true;
  } catch (err) {
    console.error('[App] Vision init error:', err);
    setStatus('error', 'โหลดโมเดลไม่สำเร็จ');
    showStartError('ไม่สามารถโหลดโมเดล AI ได้ กรุณาตรวจสอบการเชื่อมต่ออินเทอร์เน็ตแล้วลองใหม่');
    return false;
  }
}

function stopCameraStream() {
  if (appState.rafId) {
    cancelAnimationFrame(appState.rafId);
    appState.rafId = null;
  }
  if (appState.stream) {
    appState.stream.getTracks().forEach((t) => t.stop());
    appState.stream = null;
  }
  els.video.srcObject = null;
}

async function startCamera(facingMode = appState.facingMode) {
  clearStartError();
  els.btnStartCamera.disabled = true;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    els.btnStartCamera.disabled = false;
    setStatus('error', 'ไม่รองรับกล้อง');
    showStartError(
      'เบราว์เซอร์ไม่อนุญาตให้เข้าถึงกล้อง (Safari บน iPad จำเป็นต้องเปิดผ่าน HTTPS) คุณสามารถทดสอบด้วยปุ่ม "เลือกรูปภาพจากเครื่อง" แทนได้ทันที'
    );
    return;
  }

  const ok = await ensureVisionReady();
  if (!ok) {
    els.btnStartCamera.disabled = false;
    return;
  }

  stopCameraStream();
  setStatus('loading', 'กำลังเปิดกล้อง...');

  try {
    await vision.setRunningMode('VIDEO');
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 1280 },
        height: { ideal: 720 }
      }
    });

    appState.stream = stream;
    appState.facingMode = facingMode;
    appState.mirrored = facingMode === 'user';
    appState.sourceType = 'camera';
    appState.frozen = false;

    els.video.srcObject = stream;
    els.video.classList.toggle('mirrored', appState.mirrored);
    els.video.style.display = 'block';
    els.photoPreview.style.display = 'none';
    els.btnMirror.classList.toggle('active', appState.mirrored);

    await els.video.play();

    els.startOverlay.classList.add('hidden');
    els.btnFlipCamera.disabled = false;
    els.btnFreeze.disabled = false;
    els.btnShutter.disabled = false;
    els.btnStartCamera.disabled = false;

    setStatus('live', facingMode === 'user' ? 'กล้องหน้า • กำลังตรวจจับ' : 'กล้องหลัง • กำลังตรวจจับ');
    startDetectionLoop();
  } catch (err) {
    console.error('[App] Camera error:', err);
    els.btnStartCamera.disabled = false;
    setStatus('error', 'เปิดกล้องไม่สำเร็จ');
    const msg =
      err.name === 'NotAllowedError'
        ? 'ยังไม่ได้รับอนุญาตให้ใช้กล้อง กรุณาอนุญาตสิทธิ์กล้องในการตั้งค่า Safari หรือทดสอบด้วยรูปภาพแทน'
        : `ไม่สามารถเปิดกล้องได้ (${err.message || err.name}) — คุณสามารถใช้โหมดอัปโหลดรูปภาพเพื่อทดสอบได้`;
    showStartError(msg);
  }
}

async function analyzePhotoUrl(url, revokeAfterLoad = false) {
  if (!url) return;
  clearStartError();
  const ok = await ensureVisionReady();
  if (!ok) return;

  stopCameraStream();
  await vision.setRunningMode('IMAGE');

  els.photoPreview.onload = () => {
    if (revokeAfterLoad) URL.revokeObjectURL(url);
    appState.sourceType = 'photo';
    appState.frozen = false;
    els.video.style.display = 'none';
    els.photoPreview.style.display = 'block';
    els.startOverlay.classList.add('hidden');
    els.btnFlipCamera.disabled = false;
    els.btnFreeze.disabled = true;
    els.btnShutter.disabled = false;
    setStatus('live', 'โหมดวิเคราะห์รูปภาพ');
    els.fpsReadout.textContent = 'STATIC';
    runPhotoDetection();
  };
  els.photoPreview.src = url;
}

async function analyzeUploadedPhoto(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  await analyzePhotoUrl(url, true);
}

function runPhotoDetection() {
  const src = getActiveSource();
  if (!src || appState.sourceType !== 'photo') return;

  const raw = vision.detectImage(src.el, appState.layers);
  processDetectionResults(raw, src);
  drawCurrentOverlay(src);
  updateTelemetryUI();
}

/* ==========================================================================
   Real-Time Detection Loop
   ========================================================================== */

function processDetectionResults(raw, src) {
  const faces = [];
  const recognitions = [];
  const descriptors = [];

  if (raw.face?.faceLandmarks?.length) {
    for (let i = 0; i < raw.face.faceLandmarks.length; i++) {
      const lm = raw.face.faceLandmarks[i];
      const matrix = raw.face.facialTransformationMatrixes?.[i]?.data || null;
      const analysis = analyzeFace(lm, src.w, src.h, matrix);
      const geom = extractGeometricDescriptor(lm);
      const app = extractAppearanceDescriptor(src.el, lm, src.w, src.h);
      const descriptor = { geom, app };
      const recog = faceDB.recognize(descriptor);

      faces.push(analysis);
      descriptors.push(descriptor);
      recognitions.push(recog);
    }
  }

  let pose = null;
  if (raw.pose?.landmarks?.length) {
    pose = analyzePose(raw.pose.landmarks[0], src.w, src.h);
  }

  const hands = [];
  if (raw.hands?.landmarks?.length) {
    for (let i = 0; i < raw.hands.landmarks.length; i++) {
      const lm = raw.hands.landmarks[i];
      const rawLabel = raw.hands.handedness?.[i]?.[0]?.categoryName || '';
      // MediaPipe reports handedness assuming unmirrored selfie view; flip label if mirrored so Left/Right match viewer
      const adjusted =
        src.mirrored && rawLabel
          ? rawLabel === 'Left'
            ? 'Right'
            : 'Left'
          : rawLabel;
      hands.push(analyzeHand(lm, adjusted, src.w, src.h));
    }
  }

  appState.latest = { faces, recognitions, descriptors, pose, hands };

  const hasFace = faces.length > 0;
  els.btnSaveFaceQuick.disabled = !hasFace;
  els.btnSaveFaceQuick.classList.toggle('highlight', hasFace);
  els.btnSaveFaceFromDb.disabled = !hasFace;
}

function drawCurrentOverlay(src) {
  const { cssW, cssH, dpr } = updateCanvasSize();
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  if (src) {
    renderOverlay(ctx, cssW, cssH, src.w, src.h, appState.latest, {
      fit: src.fit,
      mirrored: src.mirrored,
      layers: appState.layers
    });
  }
  ctx.restore();
}

function startDetectionLoop() {
  const step = (now) => {
    appState.rafId = requestAnimationFrame(step);
    if (appState.sourceType !== 'camera' || appState.frozen) return;

    const src = getActiveSource();
    if (!src) return;

    if (els.video.currentTime !== appState.lastVideoTime) {
      appState.lastVideoTime = els.video.currentTime;
      const raw = vision.detectVideoFrame(els.video, now, appState.layers);
      processDetectionResults(raw, src);
      drawCurrentOverlay(src);

      // FPS calculation
      appState.fpsFrames++;
      if (now - appState.fpsTime >= 650) {
        appState.fps = Math.round((appState.fpsFrames * 1000) / (now - appState.fpsTime));
        appState.fpsFrames = 0;
        appState.fpsTime = now;
        els.fpsReadout.textContent = `${appState.fps} FPS`;
      }

      // Throttle DOM table updates to ~10Hz for silky smooth iPad rendering
      if (now - appState.lastUiUpdate >= 100) {
        appState.lastUiUpdate = now;
        updateTelemetryUI();
      }
    }
  };
  appState.rafId = requestAnimationFrame(step);
}

/* ==========================================================================
   Telemetry Panel Rendering
   ========================================================================== */

const fmtPx = (v) => (v != null ? `${Math.round(v)} px` : '—');
const fmtDeg = (v) => (v != null ? `${v >= 0 ? '+' : ''}${v.toFixed(1)}°` : '—');
const fmtAngle = (v) => (v != null ? `${Math.round(v)}°` : '—');

function updateTelemetryUI() {
  const { faces, recognitions, pose, hands } = appState.latest;

  // --- FACE TAB ---
  if (faces.length > 0) {
    const f = faces[0];
    const r = recognitions[0];
    els.tabFaceSub.textContent = faces.length > 1 ? `${faces.length} คน` : f.faceShape.label.split(' ')[0];

    if (r?.matched) {
      els.recogName.textContent = r.face.name;
      els.recogMeta.textContent = r.face.note || `บันทึกไว้ ${r.face.samples.length} ตัวอย่าง`;
      els.recogScore.textContent = `${r.score}%`;
      els.recogScore.classList.add('matched');
    } else {
      els.recogName.textContent = 'ยังไม่รู้จักใบหน้านี้';
      els.recogMeta.textContent =
        faceDB.faces.length > 0
          ? `ใกล้เคียงสุด ${r?.score || 0}% — กด "บันทึกชื่อใบหน้า" เพื่อเพิ่มลงระบบ`
          : 'กด "บันทึกชื่อใบหน้า" เพื่อบันทึกชื่อไว้ในเครื่อง';
      els.recogScore.textContent = r?.score ? `${r.score}%` : 'NEW';
      els.recogScore.classList.remove('matched');
    }

    els.faceShapeBadge.textContent = f.faceShape.label;
    els.mFaceLength.textContent = fmtPx(f.faceLength);
    els.mCheekWidth.textContent = fmtPx(f.cheekWidth);
    els.mForeheadWidth.textContent = fmtPx(f.foreheadWidth);
    els.mJawWidth.textContent = fmtPx(f.jawWidth);
    els.mFaceRatio.textContent = `${f.lengthWidthRatio.toFixed(2)} : 1`;
    els.mGoldenScore.textContent = `${Math.round(f.goldenScore)}%`;
    els.mFaceSymmetry.textContent = `${Math.round(f.symmetryPct)}%`;

    const u = Math.round(f.thirds.upperPct);
    const m = Math.round(f.thirds.midPct);
    const l = Math.max(0, 100 - u - m);
    els.mThirdsText.textContent = `${u}% / ${m}% / ${l}%`;
    els.thirdUpper.style.width = `${u}%`;
    els.thirdMid.style.width = `${m}%`;
    els.thirdLower.style.width = `${l}%`;

    const hp = f.headPose;
    const poseDir =
      Math.abs(hp.yaw) > 15 ? (hp.yaw > 0 ? 'หันขวา' : 'หันซ้าย') : Math.abs(hp.roll) > 8 ? 'เอียงศีรษะ' : 'หน้าตรง';
    els.headPoseBadge.textContent = poseDir;
    els.mIPD.textContent = fmtPx(f.ipd);
    els.mEyeWidths.textContent = `${Math.round(f.lEyeW)} / ${Math.round(f.rEyeW)} px`;
    els.mEyeOpen.textContent = `${f.lEAR.toFixed(2)} / ${f.rEAR.toFixed(2)}`;
    els.mBrowGap.textContent = `${Math.round(f.lBrowGap)} / ${Math.round(f.rBrowGap)} px`;
    els.mNoseDim.textContent = `${Math.round(f.noseLength)} × ${Math.round(f.noseWidth)} px`;
    els.mMouthDim.textContent = `${Math.round(f.mouthWidth)} / ${Math.round(f.mouthOpen)} px`;
    els.mHeadAngles.textContent = `${Math.round(hp.roll)}° / ${Math.round(hp.yaw)}° / ${Math.round(hp.pitch)}°`;

    highlightMatchedFaceCard(r?.matched ? r.face.id : null);
  } else {
    els.tabFaceSub.textContent = '—';
    els.recogName.textContent = 'รอตรวจจับใบหน้า...';
    els.recogMeta.textContent = 'หันหน้าเข้ากล้องเพื่อระบุตัวตนหรือบันทึกชื่อ';
    els.recogScore.textContent = '—';
    els.recogScore.classList.remove('matched');
    els.faceShapeBadge.textContent = '—';
    els.headPoseBadge.textContent = '—';
    highlightMatchedFaceCard(null);
  }

  // --- POSE TAB ---
  if (pose) {
    els.tabPoseSub.textContent = pose.postureLabel;
    els.postureBadge.textContent = pose.postureLabel;
    els.mShoulderWidth.textContent = fmtPx(pose.shoulderWidth);
    els.mShoulderTilt.textContent = fmtDeg(pose.shoulderTilt);
    els.mHipWidth.textContent = fmtPx(pose.hipWidth);
    els.mHipTilt.textContent = fmtDeg(pose.hipTilt);
    els.mShoulderHipRatio.textContent = pose.shoulderHipRatio ? `${pose.shoulderHipRatio.toFixed(2)} : 1` : '—';
    els.mSpineTilt.textContent = fmtDeg(pose.spineTilt);
    els.mElbowAngles.textContent = `${fmtAngle(pose.angles.leftElbow)} / ${fmtAngle(pose.angles.rightElbow)}`;
    els.mShoulderAngles.textContent = `${fmtAngle(pose.angles.leftShoulder)} / ${fmtAngle(pose.angles.rightShoulder)}`;
    els.mHipAngles.textContent = `${fmtAngle(pose.angles.leftHip)} / ${fmtAngle(pose.angles.rightHip)}`;
    els.mKneeAngles.textContent = `${fmtAngle(pose.angles.leftKnee)} / ${fmtAngle(pose.angles.rightKnee)}`;
  } else {
    els.tabPoseSub.textContent = '—';
    els.postureBadge.textContent = 'ไม่พบลำตัว';
  }

  // --- HANDS TAB ---
  els.tabHandsSub.textContent = `${hands.length} ข้าง`;
  if (hands.length > 0) {
    els.handsContainer.innerHTML = hands
      .map(
        (h) => `
        <div class="metric-section">
          <div class="section-header">
            <span>${h.labelTh} (21 จุด)</span>
            <span class="section-badge hand">${h.gesture}</span>
          </div>
          <table class="metric-table">
            <tbody>
              <tr><td>ความกว้างฝ่ามือ / ความยาวมือ</td><td>${Math.round(h.palmWidth)} / ${Math.round(h.handLength)} px</td></tr>
              <tr><td>ระยะจีบนิ้ว (โป้ง–ชี้)</td><td>${Math.round(h.pinchDist)} px (${h.pinchRatio.toFixed(2)}x)</td></tr>
              <tr><td>ระยะกางสุด (โป้ง–ก้อย)</td><td>${Math.round(h.thumbPinkySpan)} px</td></tr>
              <tr><td>มุมนิ้ว โป้ง / ชี้ / กลาง</td><td>${Math.round(h.fingers[0].angle)}° / ${Math.round(h.fingers[1].angle)}° / ${Math.round(h.fingers[2].angle)}°</td></tr>
              <tr><td>มุมนิ้ว นาง / ก้อย</td><td>${Math.round(h.fingers[3].angle)}° / ${Math.round(h.fingers[4].angle)}°</td></tr>
            </tbody>
          </table>
        </div>`
      )
      .join('');
  } else {
    els.handsContainer.innerHTML = `
      <div class="empty-state">
        ยกมือขึ้นหน้ากล้องเพื่อวัดโครงกระดูก 21 จุด ระยะห่างนิ้ว และมุมงอนิ้ว
      </div>`;
  }
}

/* ==========================================================================
   Saved Faces Registry UI & Enrollment Modal
   ========================================================================== */

function highlightMatchedFaceCard(matchedId) {
  const cards = els.savedFacesList.querySelectorAll('.face-card');
  cards.forEach((card) => {
    card.classList.toggle('active-match', matchedId && card.dataset.faceId === matchedId);
  });
}

function renderSavedFacesList() {
  const list = faceDB.faces;
  els.tabDbSub.textContent = `${list.length} คน`;

  if (list.length === 0) {
    els.savedFacesList.innerHTML = `
      <div class="empty-state">
        ยังไม่มีใบหน้าที่บันทึกไว้ในเครื่องนี้<br />
        หันหน้าเข้ากล้องแล้วกด <strong>บันทึกชื่อใบหน้า</strong>
      </div>`;
    return;
  }

  els.savedFacesList.innerHTML = list
    .map((f) => {
      const safeName = escapeHtml(f.name);
      const safeSub = escapeHtml(
        [f.faceShape ? f.faceShape.split(' ')[0] : null, `${f.samples?.length || 1} ตัวอย่าง`, f.note || null]
          .filter(Boolean)
          .join(' • ')
      );
      return `
        <div class="face-card" data-face-id="${f.id}">
          <img class="face-avatar" src="${f.thumbnail || './icons/icon-192.png'}" alt="${safeName}" />
          <div class="face-card-meta">
            <div class="face-card-name">${safeName}</div>
            <div class="face-card-sub">${safeSub}</div>
          </div>
          <div class="face-card-actions">
            <button class="mini-btn" data-action="rename" data-id="${f.id}" title="แก้ไขชื่อ">✎</button>
            <button class="mini-btn danger" data-action="delete" data-id="${f.id}" title="ลบรายชื่อ">✕</button>
          </div>
        </div>`;
    })
    .join('');
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function openSaveFaceModal() {
  const src = getActiveSource();
  if (!src || appState.latest.faces.length === 0) {
    showToast('ยังตรวจไม่พบใบหน้าในกรอบกล้อง');
    return;
  }

  const face = appState.latest.faces[0];
  const descriptor = appState.latest.descriptors[0];
  const thumbnail = captureFaceThumbnail(src.el, face.bbox, src.w, src.h, src.mirrored);

  appState.pendingEnroll = {
    descriptor,
    thumbnail,
    faceShape: face.faceShape.label
  };

  els.enrollThumb.src = thumbnail;
  els.enrollShapeSummary.textContent = `ทรงหน้า: ${face.faceShape.label}`;
  els.faceNameInput.value = '';
  els.faceNoteInput.value = '';

  // Populate existing faces dropdown
  const hasExisting = faceDB.faces.length > 0;
  els.existingFaceSelect.innerHTML = faceDB.faces
    .map((f) => `<option value="${f.id}">${escapeHtml(f.name)} (${f.samples.length} ตัวอย่าง)</option>`)
    .join('');

  const existingTabBtn = els.enrollModeSwitch.querySelector('[data-mode="existing"]');
  existingTabBtn.disabled = !hasExisting;
  setEnrollMode('new');

  els.saveFaceModal.classList.add('open');
  setTimeout(() => els.faceNameInput.focus(), 100);
}

function setEnrollMode(mode) {
  appState.enrollMode = mode;
  els.enrollModeSwitch.querySelectorAll('button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  els.enrollNewFields.style.display = mode === 'new' ? 'flex' : 'none';
  els.enrollExistingFields.style.display = mode === 'existing' ? 'flex' : 'none';
}

async function confirmSaveFace() {
  if (!appState.pendingEnroll) return;
  const { descriptor, thumbnail, faceShape } = appState.pendingEnroll;

  try {
    if (appState.enrollMode === 'new') {
      const name = els.faceNameInput.value.trim();
      if (!name) {
        showToast('กรุณากรอกชื่อใบหน้าก่อนบันทึก');
        els.faceNameInput.focus();
        return;
      }
      await faceDB.addNewFace({
        name,
        note: els.faceNoteInput.value,
        thumbnail,
        faceShape,
        descriptor
      });
      showToast(`บันทึกชื่อ "${name}" ลงในเครื่องแล้ว`);
    } else {
      const id = els.existingFaceSelect.value;
      const updated = await faceDB.addSampleToFace(id, descriptor, thumbnail);
      showToast(`เพิ่มตัวอย่างใบหน้าให้ "${updated.name}" แล้ว (${updated.samples.length} ตัวอย่าง)`);
    }

    renderSavedFacesList();
    els.saveFaceModal.classList.remove('open');
    appState.pendingEnroll = null;

    if (appState.sourceType === 'photo') {
      runPhotoDetection();
    }
  } catch (err) {
    console.error('[App] Save face failed:', err);
    showToast('บันทึกใบหน้าไม่สำเร็จ');
  }
}

/* ==========================================================================
   Snapshot Composition (Video + Measurement Overlay + Metrics Footer)
   ========================================================================== */

function captureSnapshot() {
  const src = getActiveSource();
  if (!src) return;

  const outW = src.w;
  const outH = src.h;
  const hudH = Math.max(54, Math.round(outH * 0.085));
  const snapCanvas = document.createElement('canvas');
  snapCanvas.width = outW;
  snapCanvas.height = outH + hudH;
  const sCtx = snapCanvas.getContext('2d');

  // 1. Draw camera/photo frame
  sCtx.save();
  if (src.mirrored) {
    sCtx.translate(outW, 0);
    sCtx.scale(-1, 1);
  }
  sCtx.drawImage(src.el, 0, 0, outW, outH);
  sCtx.restore();

  // 2. Render exact measurement lines directly onto the photo space
  renderOverlay(sCtx, outW, outH, outW, outH, appState.latest, {
    fit: 'contain',
    mirrored: src.mirrored,
    layers: appState.layers
  });

  // 3. Precision Telemetry Footer Bar
  sCtx.fillStyle = '#0c0f14';
  sCtx.fillRect(0, outH, outW, hudH);
  sCtx.strokeStyle = 'rgba(255,255,255,0.12)';
  sCtx.lineWidth = 1;
  sCtx.beginPath();
  sCtx.moveTo(0, outH);
  sCtx.lineTo(outW, outH);
  sCtx.stroke();

  const f = appState.latest.faces[0];
  const r = appState.latest.recognitions[0];
  const p = appState.latest.pose;
  const handsCount = appState.latest.hands.length;

  const parts = ['BioLens'];
  if (f) {
    const who = r?.matched ? `${r.face.name} (${r.score}%)` : 'ไม่ระบุชื่อ';
    parts.push(`ใบหน้า: ${who}`);
    parts.push(`ทรง: ${f.faceShape.label.split(' ')[0]}`);
    parts.push(`L/W: ${f.lengthWidthRatio.toFixed(2)}`);
    parts.push(`สมมาตร: ${Math.round(f.symmetryPct)}%`);
  }
  if (p) {
    parts.push(`ท่าทาง: ${p.postureLabel}`);
  }
  if (handsCount > 0) {
    parts.push(`มือ: ${handsCount} ข้าง`);
  }

  const fontSize = Math.max(13, Math.round(hudH * 0.34));
  sCtx.fillStyle = '#f3f5f8';
  sCtx.font = `600 ${fontSize}px "IBM Plex Sans Thai", "JetBrains Mono", sans-serif`;
  sCtx.textBaseline = 'middle';
  sCtx.fillText(parts.join('  |  '), 18, outH + hudH * 0.5);

  const timeLabel = new Date().toLocaleTimeString('th-TH', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  sCtx.textAlign = 'right';
  sCtx.fillStyle = '#9aa5b5';
  sCtx.fillText(timeLabel, outW - 18, outH + hudH * 0.5);

  const dataUrl = snapCanvas.toDataURL('image/png');
  const report = {
    capturedAt: new Date().toISOString(),
    recognizedName: r?.matched ? r.face.name : null,
    recognitionScore: r?.score || 0,
    face: f
      ? {
          shape: f.faceShape.label,
          faceLengthPx: Math.round(f.faceLength),
          cheekWidthPx: Math.round(f.cheekWidth),
          foreheadWidthPx: Math.round(f.foreheadWidth),
          jawWidthPx: Math.round(f.jawWidth),
          lengthWidthRatio: Number(f.lengthWidthRatio.toFixed(3)),
          goldenScorePct: Math.round(f.goldenScore),
          symmetryPct: Math.round(f.symmetryPct),
          ipdPx: Math.round(f.ipd),
          headPoseDeg: {
            roll: Number(f.headPose.roll.toFixed(1)),
            yaw: Number(f.headPose.yaw.toFixed(1)),
            pitch: Number(f.headPose.pitch.toFixed(1))
          }
        }
      : null,
    pose: p
      ? {
          posture: p.postureLabel,
          shoulderTiltDeg: p.shoulderTilt !== null ? Number(p.shoulderTilt.toFixed(1)) : null,
          hipTiltDeg: p.hipTilt !== null ? Number(p.hipTilt.toFixed(1)) : null,
          spineTiltDeg: p.spineTilt !== null ? Number(p.spineTilt.toFixed(1)) : null,
          jointAnglesDeg: p.angles
        }
      : null,
    hands: appState.latest.hands.map((h) => ({
      side: h.labelTh,
      gesture: h.gesture,
      palmWidthPx: Math.round(h.palmWidth),
      pinchDistPx: Math.round(h.pinchDist),
      thumbPinkySpanPx: Math.round(h.thumbPinkySpan)
    }))
  };

  appState.snapshots.unshift({ dataUrl, report, label: parts.slice(1).join(' • ') || 'ภาพถ่าย BioLens' });
  if (appState.snapshots.length > 15) appState.snapshots.pop();

  els.latestSnapImg.src = dataUrl;
  els.snapCountBadge.textContent = String(appState.snapshots.length);
  els.btnOpenSnapshots.classList.add('has-snap');
  els.btnOpenSnapshots.disabled = false;

  // Brief shutter flash feedback
  els.viewfinder.style.opacity = '0.55';
  setTimeout(() => {
    els.viewfinder.style.opacity = '1';
  }, 90);
  showToast('ถ่ายภาพพร้อมเส้นวัดแล้ว');
}

function openSnapshotModal(index = 0) {
  if (appState.snapshots.length === 0) return;
  appState.activeSnapIndex = Math.max(0, Math.min(index, appState.snapshots.length - 1));
  renderSnapshotModal();
  els.snapshotModal.classList.add('open');
}

function renderSnapshotModal() {
  const snap = appState.snapshots[appState.activeSnapIndex];
  if (!snap) return;
  els.activeSnapImg.src = snap.dataUrl;
  els.snapMetaLine.textContent = `${new Date(snap.report.capturedAt).toLocaleString('th-TH')} — ${snap.label}`;
  els.snapshotStrip.innerHTML = appState.snapshots
    .map(
      (s, i) => `
      <div class="snapshot-strip-item ${i === appState.activeSnapIndex ? 'active' : ''}" data-idx="${i}">
        <img src="${s.dataUrl}" alt="ภาพที่ ${i + 1}" />
      </div>`
    )
    .join('');
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ==========================================================================
   Event Wiring & Initialization
   ========================================================================== */

function bindEvents() {
  els.btnStartCamera.addEventListener('click', () => startCamera(appState.facingMode));
  els.btnStartPhoto.addEventListener('click', () => els.photoFileInput.click());
  els.btnStartDemo?.addEventListener('click', () => analyzePhotoUrl('./assets/demo-sample.jpg', false));
  els.btnUploadPhoto.addEventListener('click', () => els.photoFileInput.click());

  els.photoFileInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) analyzeUploadedPhoto(file);
    e.target.value = '';
  });

  els.btnFlipCamera.addEventListener('click', () => {
    const next = appState.facingMode === 'user' ? 'environment' : 'user';
    startCamera(next);
  });

  els.btnMirror.addEventListener('click', () => {
    appState.mirrored = !appState.mirrored;
    els.video.classList.toggle('mirrored', appState.mirrored);
    els.btnMirror.classList.toggle('active', appState.mirrored);
    if (appState.sourceType === 'photo') drawCurrentOverlay(getActiveSource());
  });

  els.btnFreeze.addEventListener('click', () => {
    if (appState.sourceType !== 'camera') return;
    appState.frozen = !appState.frozen;
    els.btnFreeze.classList.toggle('active', appState.frozen);
    if (appState.frozen) {
      els.video.pause();
      setStatus('loading', 'หยุดภาพชั่วคราว');
    } else {
      els.video.play();
      setStatus('live', appState.facingMode === 'user' ? 'กล้องหน้า • กำลังตรวจจับ' : 'กล้องหลัง • กำลังตรวจจับ');
    }
  });

  els.btnTogglePanel.addEventListener('click', () => {
    const collapsed = els.telemetryPanel.classList.toggle('collapsed');
    els.btnTogglePanel.classList.toggle('active', !collapsed);
    setTimeout(() => drawCurrentOverlay(getActiveSource()), 240);
  });

  // Layer toggles
  document.querySelectorAll('.layer-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      const layer = btn.dataset.layer;
      appState.layers[layer] = !appState.layers[layer];
      btn.classList.toggle('active', appState.layers[layer]);
      if (appState.sourceType === 'photo') runPhotoDetection();
    });
  });

  // Telemetry Tabs
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('active', p.id === `pane-${tab}`));
    });
  });

  // Shutter & Snapshots
  els.btnShutter.addEventListener('click', captureSnapshot);
  els.btnOpenSnapshots.addEventListener('click', () => openSnapshotModal(0));
  els.btnCloseSnapModal.addEventListener('click', () => els.snapshotModal.classList.remove('open'));
  els.snapshotStrip.addEventListener('click', (e) => {
    const item = e.target.closest('.snapshot-strip-item');
    if (item) {
      appState.activeSnapIndex = Number(item.dataset.idx);
      renderSnapshotModal();
    }
  });

  els.btnDownloadSnap.addEventListener('click', async () => {
    const snap = appState.snapshots[appState.activeSnapIndex];
    if (!snap) return;
    const res = await fetch(snap.dataUrl);
    const blob = await res.blob();
    downloadBlob(blob, `biolens-scan-${Date.now()}.png`);
    showToast('ดาวน์โหลดภาพ PNG แล้ว');
  });

  els.btnShareSnap.addEventListener('click', async () => {
    const snap = appState.snapshots[appState.activeSnapIndex];
    if (!snap) return;
    try {
      const res = await fetch(snap.dataUrl);
      const blob = await res.blob();
      const file = new File([blob], `biolens-scan-${Date.now()}.png`, { type: 'image/png' });
      if (navigator.canShare && navigator.canShare({ files: [file] })) {
        await navigator.share({ files: [file], title: 'BioLens Measurement Scan' });
      } else {
        downloadBlob(blob, file.name);
        showToast('บันทึกภาพ PNG ลงเครื่องแล้ว');
      }
    } catch (err) {
      if (err.name !== 'AbortError') showToast('ไม่สามารถแชร์ภาพได้');
    }
  });

  els.btnDownloadReport.addEventListener('click', () => {
    const snap = appState.snapshots[appState.activeSnapIndex];
    if (!snap) return;
    const blob = new Blob([JSON.stringify(snap.report, null, 2)], { type: 'application/json' });
    downloadBlob(blob, `biolens-report-${Date.now()}.json`);
    showToast('ส่งออกรายงานค่าคำนวณ JSON แล้ว');
  });

  // Save Face Modal
  els.btnSaveFaceQuick.addEventListener('click', openSaveFaceModal);
  els.btnSaveFaceFromDb.addEventListener('click', openSaveFaceModal);
  els.btnCloseSaveModal.addEventListener('click', () => els.saveFaceModal.classList.remove('open'));
  els.btnCancelSaveFace.addEventListener('click', () => els.saveFaceModal.classList.remove('open'));
  els.btnConfirmSaveFace.addEventListener('click', confirmSaveFace);
  els.faceNameInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') confirmSaveFace();
  });

  els.enrollModeSwitch.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (btn && !btn.disabled) setEnrollMode(btn.dataset.mode);
  });

  // Saved Faces List Actions (Rename / Delete)
  els.savedFacesList.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;
    const { action, id } = btn.dataset;
    const target = faceDB.faces.find((f) => f.id === id);
    if (!target) return;

    if (action === 'rename') {
      const nextName = window.prompt('แก้ไขชื่อใบหน้า:', target.name);
      if (nextName && nextName.trim()) {
        await faceDB.renameFace(id, nextName);
        renderSavedFacesList();
        showToast(`เปลี่ยนชื่อเป็น "${nextName.trim()}" แล้ว`);
      }
    } else if (action === 'delete') {
      if (window.confirm(`ลบรายชื่อ "${target.name}" ออกจากเครื่องใช่หรือไม่?`)) {
        await faceDB.deleteFace(id);
        renderSavedFacesList();
        showToast(`ลบ "${target.name}" แล้ว`);
        if (appState.sourceType === 'photo') runPhotoDetection();
      }
    }
  });

  // Recognition Threshold Slider
  els.thresholdSlider.value = String(faceDB.threshold);
  els.thresholdVal.textContent = `${faceDB.threshold}%`;
  els.thresholdSlider.addEventListener('input', (e) => {
    const val = Number(e.target.value);
    faceDB.setThreshold(val);
    els.thresholdVal.textContent = `${val}%`;
    if (appState.sourceType === 'photo') runPhotoDetection();
  });

  // Export / Import Face DB JSON
  els.btnExportFaces.addEventListener('click', () => {
    if (faceDB.faces.length === 0) {
      showToast('ยังไม่มีรายชื่อให้ส่งออก');
      return;
    }
    const blob = new Blob([faceDB.exportJson()], { type: 'application/json' });
    downloadBlob(blob, `biolens-faces-backup-${Date.now()}.json`);
    showToast(`ส่งออกรายชื่อ ${faceDB.faces.length} คนแล้ว`);
  });

  els.btnImportFaces.addEventListener('click', () => els.importJsonInput.click());
  els.importJsonInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const count = await faceDB.importJson(text);
      renderSavedFacesList();
      showToast(`นำเข้ารายชื่อสำเร็จ ${count} คน`);
    } catch (err) {
      showToast(`นำเข้าไม่สำเร็จ: ${err.message}`);
    }
    e.target.value = '';
  });

  // Close modals on backdrop click
  [els.saveFaceModal, els.snapshotModal].forEach((modal) => {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) modal.classList.remove('open');
    });
  });

  window.addEventListener('resize', () => {
    if (appState.sourceType !== 'none') drawCurrentOverlay(getActiveSource());
  });
}

async function bootstrap() {
  await faceDB.init();
  bindEvents();
  renderSavedFacesList();

  // Register PWA Service Worker
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').catch((err) => {
      console.warn('[PWA] SW registration skipped:', err);
    });
  }
}

bootstrap();
