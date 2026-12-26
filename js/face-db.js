/**
 * BioLens On-Device Face Recognition & Local IndexedDB Storage
 * Zero-cloud architecture: stores named face profiles, thumbnails, and
 * multi-sample hybrid descriptors (3D anthropometric + aligned appearance)
 * persistently in the device's IndexedDB.
 */

import { dist3D, midpoint } from './geometry.js';

const DB_NAME = 'BiometricVisionFaceDB';
const DB_VERSION = 1;
const STORE_NAME = 'faces';
const MAX_SAMPLES_PER_FACE = 8;

// 52 high-discrimination anthropometric landmark pairs across eyes, brows, nose, mouth, jaw, cheeks, ears
const GEOM_PAIRS = [
  [33, 133], [362, 263], [133, 362], [33, 263],
  [159, 145], [386, 374], [33, 70], [133, 107],
  [362, 336], [263, 300], [105, 159], [334, 386],
  [70, 107], [336, 300], [107, 336], [105, 334],
  [168, 1], [168, 2], [1, 2], [129, 358],
  [1, 129], [1, 358], [6, 129], [6, 358],
  [61, 291], [0, 17], [13, 14], [2, 0],
  [17, 152], [1, 61], [1, 291], [2, 61],
  [2, 291], [33, 61], [263, 291], [133, 61],
  [362, 291], [234, 454], [172, 397], [54, 284],
  [10, 152], [10, 168], [168, 152], [234, 152],
  [454, 152], [172, 152], [397, 152], [234, 172],
  [454, 397], [234, 1], [454, 1], [136, 365]
];

// Reusable offscreen canvas for eye-aligned appearance descriptors & thumbnails
const patchCanvas = document.createElement('canvas');
patchCanvas.width = 16;
patchCanvas.height = 16;
const patchCtx = patchCanvas.getContext('2d', { willReadFrequently: true });

const thumbCanvas = document.createElement('canvas');
thumbCanvas.width = 160;
thumbCanvas.height = 160;
const thumbCtx = thumbCanvas.getContext('2d');

function normalizeVector(arr) {
  let sumSq = 0;
  for (let i = 0; i < arr.length; i++) sumSq += arr[i] * arr[i];
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-8) return arr.map(() => 0);
  return arr.map((v) => v / norm);
}

function cosineSim(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

/**
 * Extract 3D pose-invariant anthropometric descriptor from 478 MediaPipe landmarks
 */
export function extractGeometricDescriptor(lm) {
  const lEye = lm[468] || midpoint(lm[33], lm[133]);
  const rEye = lm[473] || midpoint(lm[362], lm[263]);
  const scaleEye = Math.max(dist3D(lEye, rEye), 1e-4);
  const scaleHeight = Math.max(dist3D(lm[10], lm[152]), 1e-4);
  const scale = (scaleEye + scaleHeight * 0.42) * 0.5;

  const raw = [];
  for (const [a, b] of GEOM_PAIRS) {
    raw.push(dist3D(lm[a], lm[b]) / scale);
  }

  // Add key relative depth ratios (nose protrusion, brow ridge, cheekbone depth)
  const eyeMid = midpoint(lEye, rEye);
  raw.push(((eyeMid.z || 0) - (lm[1].z || 0)) / scale);
  raw.push(((eyeMid.z || 0) - (lm[152].z || 0)) / scale);
  raw.push(((lm[234].z || 0) + (lm[454].z || 0)) * 0.5 / scale - (lm[1].z || 0) / scale);
  raw.push(((lm[0].z || 0) - (lm[17].z || 0)) / scale);

  // Subtract mean across ratios to emphasize individual proportion deltas
  const mean = raw.reduce((s, v) => s + v, 0) / raw.length;
  const centered = raw.map((v) => v - mean);
  return normalizeVector(centered);
}

/**
 * Extract illumination-normalized, eye-aligned 16x16 grayscale face patch descriptor
 */
export function extractAppearanceDescriptor(sourceEl, lm, srcW, srcH) {
  if (!sourceEl || !srcW || !srcH) return null;

  const lEye = lm[468] || midpoint(lm[33], lm[133]);
  const rEye = lm[473] || midpoint(lm[362], lm[263]);
  const nose = lm[1];
  const dx = (rEye.x - lEye.x) * srcW;
  const dy = (rEye.y - lEye.y) * srcH;
  const eyeDist = Math.hypot(dx, dy);
  if (eyeDist < 12) return null;

  const angle = Math.atan2(dy, dx);
  const cx = ((lEye.x + rEye.x) * 0.35 + nose.x * 0.3) * srcW;
  const cy = ((lEye.y + rEye.y) * 0.35 + nose.y * 0.3) * srcH;
  const cropSpan = eyeDist * 2.15;

  patchCtx.save();
  patchCtx.clearRect(0, 0, 16, 16);
  patchCtx.translate(8, 8);
  patchCtx.rotate(-angle);
  const scale = 16 / cropSpan;
  patchCtx.scale(scale, scale);
  patchCtx.drawImage(sourceEl, -cx, -cy, srcW, srcH);
  patchCtx.restore();

  const imgData = patchCtx.getImageData(0, 0, 16, 16).data;
  const gray = new Array(256);
  let sum = 0;
  for (let i = 0; i < 256; i++) {
    const p = i * 4;
    const lum = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
    gray[i] = lum;
    sum += lum;
  }
  const mean = sum / 256;
  const centered = gray.map((v) => v - mean);
  return normalizeVector(centered);
}

/**
 * Create a clean cropped thumbnail data URL for the saved face card
 */
export function captureFaceThumbnail(sourceEl, bbox, srcW, srcH, mirrored = false) {
  const padX = bbox.width * 0.28;
  const padY = bbox.height * 0.32;
  const sx = Math.max(0, (bbox.minX - padX) * srcW);
  const sy = Math.max(0, (bbox.minY - padY) * srcH);
  const sw = Math.min(srcW - sx, (bbox.width + padX * 2) * srcW);
  const sh = Math.min(srcH - sy, (bbox.height + padY * 2) * srcH);

  // Make square crop centered on face
  const side = Math.max(sw, sh, 20);
  const cx = sx + sw * 0.5;
  const cy = sy + sh * 0.5;
  const sqX = Math.max(0, Math.min(srcW - side, cx - side * 0.5));
  const sqY = Math.max(0, Math.min(srcH - side, cy - side * 0.5));
  const sqSide = Math.min(side, srcW - sqX, srcH - sqY);

  thumbCtx.save();
  thumbCtx.clearRect(0, 0, 160, 160);
  if (mirrored) {
    thumbCtx.translate(160, 0);
    thumbCtx.scale(-1, 1);
  }
  thumbCtx.drawImage(sourceEl, sqX, sqY, sqSide, sqSide, 0, 0, 160, 160);
  thumbCtx.restore();

  return thumbCanvas.toDataURL('image/jpeg', 0.84);
}

/**
 * Compute hybrid similarity score (0..100) between a live face and a stored sample
 */
export function compareHybrid(liveDesc, sample) {
  const gSim = cosineSim(liveDesc.geom, sample.geom);
  // Map geometric cosine [0.80..0.995] smoothly onto [0..1] for finer human discrimination
  const gCalib = Math.max(0, Math.min(1, (gSim - 0.72) / 0.275));

  if (liveDesc.app && sample.app) {
    const aSim = cosineSim(liveDesc.app, sample.app);
    // Appearance cosine [0.20..0.92] -> [0..1]
    const aCalib = Math.max(0, Math.min(1, (aSim - 0.15) / 0.77));
    return (gCalib * 0.62 + aCalib * 0.38) * 100;
  }
  return gCalib * 100;
}

export class FaceRegistryDB {
  constructor() {
    this.db = null;
    this.faces = [];
    this.threshold = 74;
  }

  async init() {
    const savedThreshold = localStorage.getItem('biolens_recog_threshold');
    if (savedThreshold) {
      const parsed = Number(savedThreshold);
      if (parsed >= 55 && parsed <= 92) this.threshold = parsed;
    }

    try {
      this.db = await new Promise((resolve, reject) => {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_NAME)) {
            db.createObjectStore(STORE_NAME, { keyPath: 'id' });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      await this.reload();
    } catch (err) {
      console.warn('[FaceRegistryDB] IndexedDB unavailable, using localStorage fallback:', err);
      const raw = localStorage.getItem('biolens_faces_fallback');
      this.faces = raw ? JSON.parse(raw) : [];
    }
    return this.faces;
  }

  setThreshold(val) {
    this.threshold = Math.max(55, Math.min(92, Number(val)));
    localStorage.setItem('biolens_recog_threshold', String(this.threshold));
  }

  async reload() {
    if (!this.db) return this.faces;
    this.faces = await new Promise((resolve, reject) => {
      const tx = this.db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
    this.faces.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    return this.faces;
  }

  async _putRecord(record) {
    if (this.db) {
      await new Promise((resolve, reject) => {
        const tx = this.db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).put(record);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      await this.reload();
    } else {
      const idx = this.faces.findIndex((f) => f.id === record.id);
      if (idx >= 0) this.faces[idx] = record;
      else this.faces.unshift(record);
      localStorage.setItem('biolens_faces_fallback', JSON.stringify(this.faces));
    }
    return record;
  }

  async addNewFace({ name, note = '', thumbnail, faceShape = '', descriptor }) {
    const now = Date.now();
    const record = {
      id: `face_${now}_${Math.random().toString(36).slice(2, 7)}`,
      name: name.trim(),
      note: note.trim(),
      thumbnail,
      faceShape,
      samples: [descriptor],
      createdAt: now,
      updatedAt: now
    };
    return this._putRecord(record);
  }

  async addSampleToFace(id, descriptor, newThumbnail = null) {
    const existing = this.faces.find((f) => f.id === id);
    if (!existing) throw new Error('ไม่พบรายชื่อนี้');
    const samples = [...(existing.samples || []), descriptor];
    if (samples.length > MAX_SAMPLES_PER_FACE) {
      samples.shift();
    }
    const updated = {
      ...existing,
      samples,
      thumbnail: newThumbnail || existing.thumbnail,
      updatedAt: Date.now()
    };
    return this._putRecord(updated);
  }

  async renameFace(id, newName, newNote) {
    const existing = this.faces.find((f) => f.id === id);
    if (!existing) return null;
    const updated = {
      ...existing,
      name: newName.trim() || existing.name,
      note: newNote !== undefined ? newNote.trim() : existing.note,
      updatedAt: Date.now()
    };
    return this._putRecord(updated);
  }

  async deleteFace(id) {
    if (this.db) {
      await new Promise((resolve, reject) => {
        const tx = this.db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).delete(id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      await this.reload();
    } else {
      this.faces = this.faces.filter((f) => f.id !== id);
      localStorage.setItem('biolens_faces_fallback', JSON.stringify(this.faces));
    }
  }

  /**
   * Match a live face descriptor against all locally stored profiles
   */
  recognize(liveDescriptor) {
    if (!liveDescriptor || this.faces.length === 0) {
      return { matched: false, face: null, score: 0 };
    }

    let bestFace = null;
    let bestScore = 0;

    for (const face of this.faces) {
      const samples = face.samples || [];
      if (samples.length === 0) continue;

      // Score against best matching sample + average of top-2 samples for angle robustness
      const scores = samples.map((s) => compareHybrid(liveDescriptor, s)).sort((a, b) => b - a);
      const combined = scores.length > 1 ? scores[0] * 0.72 + scores[1] * 0.28 : scores[0];
      if (combined > bestScore) {
        bestScore = combined;
        bestFace = face;
      }
    }

    const matched = bestFace !== null && bestScore >= this.threshold;
    return {
      matched,
      face: matched ? bestFace : null,
      bestCandidate: bestFace,
      score: Math.round(bestScore)
    };
  }

  exportJson() {
    return JSON.stringify(
      {
        app: 'BioLens',
        version: 1,
        exportedAt: new Date().toISOString(),
        faces: this.faces
      },
      null,
      2
    );
  }

  async importJson(jsonText) {
    const parsed = JSON.parse(jsonText);
    const list = Array.isArray(parsed) ? parsed : parsed.faces;
    if (!Array.isArray(list)) throw new Error('ไฟล์ JSON ไม่ถูกต้อง');

    let importedCount = 0;
    for (const item of list) {
      if (!item || !item.name || !Array.isArray(item.samples) || item.samples.length === 0) continue;
      const record = {
        id: item.id || `face_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        name: String(item.name).slice(0, 60),
        note: String(item.note || '').slice(0, 100),
        thumbnail: item.thumbnail || '',
        faceShape: item.faceShape || '',
        samples: item.samples.slice(-MAX_SAMPLES_PER_FACE),
        createdAt: item.createdAt || Date.now(),
        updatedAt: Date.now()
      };
      await this._putRecord(record);
      importedCount++;
    }
    return importedCount;
  }
}
