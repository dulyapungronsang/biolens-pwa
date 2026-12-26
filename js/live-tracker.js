/**
 * BioLens Continuous Live Face Tracker, New-Face Alert Engine & Audio Chime
 * Tracks multiple faces stably across live video frames, deduplicates repeated
 * alerts for the same visitor, logs sightings, and triggers subtle audio chimes.
 */

import { compareHybrid, captureFaceThumbnail } from './face-db.js';

export class SoundAlert {
  constructor() {
    this.ctx = null;
    const saved = localStorage.getItem('biolens_sound_enabled');
    this.enabled = saved === null ? true : saved === 'true';
  }

  unlock() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!this.ctx) {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  setEnabled(val) {
    this.enabled = Boolean(val);
    localStorage.setItem('biolens_sound_enabled', String(this.enabled));
    if (this.enabled) this.unlock();
  }

  _playTone(freq, startOffset, duration, gainPeak = 0.08, type = 'sine') {
    if (!this.enabled) return;
    this.unlock();
    if (!this.ctx || this.ctx.state !== 'running') return;

    const now = this.ctx.currentTime + startOffset;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(gainPeak, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start(now);
    osc.stop(now + duration + 0.02);
  }

  playNewFaceChime() {
    // Crisp two-tone ascending chime (F5 -> A5)
    this._playTone(698.46, 0, 0.16, 0.09, 'triangle');
    this._playTone(880.0, 0.12, 0.24, 0.09, 'sine');
  }

  playKnownFaceChime() {
    // Subtle single confirmation ping (C6)
    this._playTone(1046.5, 0, 0.16, 0.05, 'sine');
  }
}

export class LiveFaceTracker {
  constructor({
    unknownHoldMs = 950,
    unknownCooldownMs = 30000,
    knownCooldownMs = 20000,
    onNewFaceAlert = () => {},
    onKnownFaceSeen = () => {}
  } = {}) {
    this.unknownHoldMs = unknownHoldMs;
    this.unknownCooldownMs = unknownCooldownMs;
    this.knownCooldownMs = knownCooldownMs;
    this.onNewFaceAlert = onNewFaceAlert;
    this.onKnownFaceSeen = onKnownFaceSeen;

    this.nextTrackId = 1;
    this.tracks = [];
    this.recentUnknownAlerts = []; // { descriptor, alertedAt, trackId }
    this.recentKnownLog = new Map(); // faceId -> lastLoggedAt
    this.sightings = []; // live activity timeline (max 25)
  }

  resetTracks() {
    this.tracks = [];
  }

  clearHistory() {
    this.recentUnknownAlerts = [];
    this.recentKnownLog.clear();
    this.sightings = [];
  }

  /**
   * Called after user saves a new face so existing tracks & recent alerts immediately update
   */
  markDescriptorAsSaved(descriptor, savedFace) {
    this.recentUnknownAlerts = this.recentUnknownAlerts.filter(
      (item) => compareHybrid(descriptor, item.descriptor) < 68
    );
    // Update matching unknown sightings in the timeline so they reflect the newly saved name
    for (const s of this.sightings) {
      if (s.type === 'unknown' && s.descriptor && compareHybrid(descriptor, s.descriptor) >= 68) {
        s.savedAsName = savedFace.name;
        s.savedFaceId = savedFace.id;
      }
    }
    this.recentKnownLog.set(savedFace.id, Date.now());
  }

  /**
   * Process all faces detected in the current frame.
   * Returns stabilized recognition results aligned 1:1 with `faces`.
   */
  update(faces, descriptors, rawRecognitions, src, options = {}) {
    const now = Date.now();
    const isStatic = Boolean(options.isStatic);

    // Prune stale tracks (> 1.4s unseen) & expired cooldowns
    this.tracks = this.tracks.filter((t) => now - t.lastSeenAt < 1400);
    this.recentUnknownAlerts = this.recentUnknownAlerts.filter(
      (a) => now - a.alertedAt < this.unknownCooldownMs
    );

    const usedTracks = new Set();
    const stabilized = [];

    for (let i = 0; i < faces.length; i++) {
      const face = faces[i];
      const desc = descriptors[i];
      const rawRec = rawRecognitions[i];
      const cx = (face.bbox.minX + face.bbox.maxX) * 0.5;
      const cy = (face.bbox.minY + face.bbox.maxY) * 0.5;

      // Match to closest active track
      let track = null;
      let bestDist = 0.19;
      for (const t of this.tracks) {
        if (usedTracks.has(t.id)) continue;
        const d = Math.hypot(t.cx - cx, t.cy - cy);
        if (d < bestDist) {
          bestDist = d;
          track = t;
        }
      }

      if (!track) {
        track = {
          id: this.nextTrackId++,
          cx,
          cy,
          firstSeenAt: now,
          lastSeenAt: now,
          unknownSince: rawRec.matched ? null : now,
          alertedUnknown: false,
          history: []
        };
        this.tracks.push(track);
      } else {
        track.cx = cx;
        track.cy = cy;
        track.lastSeenAt = now;
      }
      usedTracks.add(track.id);

      // Push into short temporal smoothing window (last 6 frames)
      track.history.push({
        matched: rawRec.matched,
        faceId: rawRec.face?.id || null,
        face: rawRec.face || null,
        score: rawRec.score || 0
      });
      if (track.history.length > 6) track.history.shift();

      // Temporal voting to prevent single-frame flicker
      const smoothRec = this._stabilizeRecognition(track.history, rawRec);
      const entry = {
        ...smoothRec,
        trackId: track.id,
        isNewAlerting: !smoothRec.matched && track.alertedUnknown
      };
      stabilized.push(entry);

      if (smoothRec.matched && smoothRec.face) {
        track.unknownSince = null;
        track.alertedUnknown = false;

        const lastLogged = this.recentKnownLog.get(smoothRec.face.id) || 0;
        if (now - lastLogged >= this.knownCooldownMs) {
          this.recentKnownLog.set(smoothRec.face.id, now);
          const thumb =
            smoothRec.face.thumbnail ||
            captureFaceThumbnail(src.el, face.bbox, src.w, src.h, src.mirrored);
          const event = {
            id: `evt_${now}_${track.id}`,
            type: 'known',
            timestamp: now,
            faceId: smoothRec.face.id,
            name: smoothRec.face.name,
            score: smoothRec.score,
            faceShape: face.faceShape.label,
            thumbnail: thumb
          };
          this._pushSighting(event);
          this.onKnownFaceSeen(event);
        }
      } else {
        // Track unrecognized face stability before alerting
        if (track.unknownSince === null) {
          track.unknownSince = now;
        }
        const heldLongEnough = isStatic || now - track.unknownSince >= this.unknownHoldMs;
        if (heldLongEnough && !track.alertedUnknown) {
          const alreadyRecentlyAlerted = this.recentUnknownAlerts.some(
            (a) => compareHybrid(desc, a.descriptor) >= 70
          );
          if (!alreadyRecentlyAlerted) {
            track.alertedUnknown = true;
            entry.isNewAlerting = true;
            this.recentUnknownAlerts.push({ descriptor: desc, alertedAt: now, trackId: track.id });

            const thumbnail = captureFaceThumbnail(src.el, face.bbox, src.w, src.h, src.mirrored);
            const alertEvent = {
              id: `alert_${now}_${track.id}`,
              type: 'unknown',
              trackId: track.id,
              timestamp: now,
              thumbnail,
              descriptor: desc,
              faceShape: face.faceShape.label,
              bestScore: smoothRec.score || 0
            };
            this._pushSighting(alertEvent);
            this.onNewFaceAlert(alertEvent);
          } else {
            track.alertedUnknown = true;
            entry.isNewAlerting = true;
          }
        }
      }
    }

    return stabilized;
  }

  _stabilizeRecognition(history, fallback) {
    if (history.length <= 1) return fallback;
    const votes = new Map();
    let unknownCount = 0;

    for (const h of history) {
      if (h.matched && h.faceId) {
        const entry = votes.get(h.faceId) || { count: 0, scoreSum: 0, face: h.face };
        entry.count++;
        entry.scoreSum += h.score;
        votes.set(h.faceId, entry);
      } else {
        unknownCount++;
      }
    }

    let best = null;
    for (const entry of votes.values()) {
      if (!best || entry.count > best.count) best = entry;
    }

    if (best && best.count >= Math.ceil(history.length * 0.5)) {
      return {
        matched: true,
        face: best.face,
        score: Math.round(best.scoreSum / best.count)
      };
    }

    return {
      matched: false,
      face: null,
      score: fallback.score || 0
    };
  }

  _pushSighting(evt) {
    this.sightings.unshift(evt);
    if (this.sightings.length > 25) this.sightings.pop();
  }
}
