/**
 * BioLens Human Action & Gesture Recognition Engine
 * Fuses Pose (33 pts), Dual Hands (2x21 pts), Face (478 pts), and
 * short-term motion kinematics to classify rich human actions in real time:
 *  - พนมมือ / ไหว้ (ระดับอก / คาง-จมูก / หน้าผาก)
 *  - โบกมือทักทาย, ปรบมือ, ยกมือขวา/ซ้าย/สองข้าง, กอดอก, เท้าสะเอว, กางแขน
 *  - ทำหัวใจเหนือศีรษะ, มินิฮาร์ท, โค้งคำนับ, ย่อตัว/สควอท, นั่ง, ยืนตรง
 *  - แตะศีรษะ/จับแก้ม/ปิดปาก, และสัญลักษณ์มือ (โอเค, ชู 2 นิ้ว, กดไลก์, ไอเลิฟยู ฯลฯ)
 */

import { dist2D, midpoint } from './geometry.js';

export class ActionRecognizer {
  constructor() {
    this.motionBuffer = []; // { t, lWrX, lWrY, rWrX, rWrY, wristGap }
    this.voteBuffer = [];   // last 5 frame action codes for smooth transitions
    this.history = [];      // recent logged actions [{ id, code, label, category, confidence, timestamp }]
    this.lastLoggedCode = null;
    this.lastLoggedAt = 0;
  }

  reset() {
    this.motionBuffer = [];
    this.voteBuffer = [];
  }

  clearHistory() {
    this.history = [];
    this.lastLoggedCode = null;
    this.lastLoggedAt = 0;
  }

  /**
   * Analyze fused face + pose + hands for the current frame
   */
  update({ face, pose, hands, imgW, imgH, isStatic = false }) {
    const now = Date.now();
    const candidates = [];

    const pLm = pose?.landmarks || null;
    const pVis = (i) => Boolean(pLm && (pLm[i]?.visibility ?? 1) > 0.42);
    const shWidth = pose?.shoulderWidth || (face ? face.cheekWidth * 2.15 : imgW * 0.25);

    // Record wrist kinematics for dynamic actions (Waving, Clapping)
    if (!isStatic && pLm) {
      const hasL = pVis(15);
      const hasR = pVis(16);
      const wristGap = hasL && hasR ? dist2D(pLm[15], pLm[16], imgW, imgH) / Math.max(shWidth, 1) : null;
      this.motionBuffer.push({
        t: now,
        lWrX: hasL ? pLm[15].x : null,
        lWrY: hasL ? pLm[15].y : null,
        rWrX: hasR ? pLm[16].x : null,
        rWrY: hasR ? pLm[16].y : null,
        wristGap
      });
      this.motionBuffer = this.motionBuffer.filter((m) => now - m.t <= 950);
    }

    // -----------------------------------------------------------------------
    // 1. WAI / PRAYER HANDS (พนมมือ / ไหว้) — highest cultural priority!
    // -----------------------------------------------------------------------
    const waiResult = this._detectWai(face, pose, hands, imgW, imgH, shWidth, pVis);
    if (waiResult) candidates.push(waiResult);

    // -----------------------------------------------------------------------
    // 2. DYNAMIC MOTION ACTIONS (ปรบมือ / โบกมือทักทาย)
    // -----------------------------------------------------------------------
    if (!isStatic && this.motionBuffer.length >= 6) {
      const clap = this._detectClapping();
      if (clap) candidates.push(clap);

      const wave = this._detectWaving(pose, hands, pVis);
      if (wave) candidates.push(wave);
    }

    // -----------------------------------------------------------------------
    // 3. UPPER-BODY & DUAL-HAND INTERACTION ACTIONS
    // -----------------------------------------------------------------------
    if (pLm) {
      const shMid = pose.shMid || (pVis(11) && pVis(12) ? midpoint(pLm[11], pLm[12]) : null);
      const hpMid = pose.hpMid || (pVis(23) && pVis(24) ? midpoint(pLm[23], pLm[24]) : null);
      const nose = pVis(0) ? pLm[0] : face?.anchors?.noseTip || null;

      const hasLW = pVis(15), hasRW = pVis(16);
      const hasLE = pVis(13), hasRE = pVis(14);
      const lEl = pose.angles?.leftElbow;
      const rEl = pose.angles?.rightElbow;

      // Big Heart Over Head (ทำรูปหัวใจเหนือศีรษะ)
      if (hasLW && hasRW && nose && shMid) {
        const bothAboveHead = pLm[15].y < nose.y - 0.04 && pLm[16].y < nose.y - 0.04;
        const wristDistNorm = dist2D(pLm[15], pLm[16], imgW, imgH) / Math.max(shWidth, 1);
        const elbowsBent = (lEl !== null && lEl < 125) && (rEl !== null && rEl < 125);
        if (bothAboveHead && wristDistNorm < 0.72 && elbowsBent) {
          candidates.push({
            code: 'big_heart',
            label: 'ทำรูปหัวใจเหนือศีรษะ',
            icon: '🫶',
            category: 'ท่าทางสื่อสาร',
            confidence: 92,
            priority: 92
          });
        } else if (bothAboveHead && wristDistNorm >= 0.65) {
          // Both Hands Up (ชูมือสองข้าง)
          candidates.push({
            code: 'hands_up',
            label: 'ชูมือสองข้าง',
            icon: '🙌',
            category: 'ท่าทางแขน',
            confidence: 91,
            priority: 86
          });
        }
      }

      // Single Hand Raised High (ยกมือขวา / ยกมือซ้าย)
      if (nose && shMid) {
        const lHigh = hasLW && pLm[15].y < nose.y - 0.03;
        const rHigh = hasRW && pLm[16].y < nose.y - 0.03;
        if (lHigh && !rHigh) {
          candidates.push({
            code: 'raise_left',
            label: 'ยกมือซ้าย',
            icon: '🙋',
            category: 'ท่าทางแขน',
            confidence: 88,
            priority: 76
          });
        } else if (rHigh && !lHigh) {
          candidates.push({
            code: 'raise_right',
            label: 'ยกมือขวา',
            icon: '🙋',
            category: 'ท่าทางแขน',
            confidence: 88,
            priority: 76
          });
        }
      }

      // Arms Crossed (กอดอก)
      if (hasLW && hasRW && hasLE && hasRE && shMid && !waiResult) {
        const shL = pLm[11], shR = pLm[12];
        const lCrossed = Math.abs(pLm[15].x - pLm[14].x) < Math.abs(shL.x - shR.x) * 0.52;
        const rCrossed = Math.abs(pLm[16].x - pLm[13].x) < Math.abs(shL.x - shR.x) * 0.52;
        const chestBand =
          pLm[15].y > shMid.y + 0.02 && pLm[16].y > shMid.y + 0.02 &&
          (!hpMid || (pLm[15].y < hpMid.y && pLm[16].y < hpMid.y));
        const elbowsFolded = (lEl !== null && lEl < 105) && (rEl !== null && rEl < 105);
        const handsApart = dist2D(pLm[15], pLm[16], imgW, imgH) / Math.max(shWidth, 1) > 0.32;
        if (lCrossed && rCrossed && chestBand && elbowsFolded && handsApart) {
          candidates.push({
            code: 'arms_crossed',
            label: 'กอดอก',
            icon: '🙅',
            category: 'ท่าทางลำตัว',
            confidence: 89,
            priority: 85
          });
        }
      }

      // Hands on Hips / Akimbo (เท้าสะเอว)
      if (hasLW && hasRW && hasLE && hasRE && pVis(23) && pVis(24)) {
        const lNearHip = dist2D(pLm[15], pLm[23], imgW, imgH) / Math.max(shWidth, 1) < 0.45;
        const rNearHip = dist2D(pLm[16], pLm[24], imgW, imgH) / Math.max(shWidth, 1) < 0.45;
        const elbowsOut = (lEl !== null && lEl > 65 && lEl < 140) && (rEl !== null && rEl > 65 && rEl < 140);
        const elbowSpan = dist2D(pLm[13], pLm[14], imgW, imgH) / Math.max(shWidth, 1);
        if (lNearHip && rNearHip && elbowsOut && elbowSpan > 1.38) {
          candidates.push({
            code: 'hands_on_hips',
            label: 'เท้าสะเอว',
            icon: '🕺',
            category: 'ท่าทางลำตัว',
            confidence: 87,
            priority: 82
          });
        }
      }

      // Arms Outstretched / T-Pose (กางแขน)
      if (hasLW && hasRW && pVis(11) && pVis(12)) {
        const straightArms = (lEl !== null && lEl > 148) && (rEl !== null && rEl > 148);
        const levelL = Math.abs(pLm[15].y - pLm[11].y) * imgH < shWidth * 0.35;
        const levelR = Math.abs(pLm[16].y - pLm[12].y) * imgH < shWidth * 0.35;
        const wideSpan = dist2D(pLm[15], pLm[16], imgW, imgH) / Math.max(shWidth, 1) > 2.4;
        if (straightArms && levelL && levelR && wideSpan) {
          candidates.push({
            code: 't_pose',
            label: 'กางแขนออกทั้งสองข้าง',
            icon: '🤸',
            category: 'ท่าทางแขน',
            confidence: 92,
            priority: 84
          });
        }
      }

      // Lower-body Posture: Squat / Sitting / Standing (ย่อตัว / นั่ง / ยืนตรง)
      const lKnee = pose.angles?.leftKnee;
      const rKnee = pose.angles?.rightKnee;
      const lHip = pose.angles?.leftHip;
      const rHip = pose.angles?.rightHip;
      if (lKnee !== null && rKnee !== null) {
        const avgKnee = (lKnee + rKnee) * 0.5;
        const avgHip = lHip !== null && rHip !== null ? (lHip + rHip) * 0.5 : 170;
        if (avgKnee < 118 && avgHip < 125) {
          candidates.push({
            code: 'squat_or_sit',
            label: avgKnee < 98 ? 'นั่ง / ย่อตัวลึก' : 'ย่อตัว / สควอท',
            icon: avgKnee < 98 ? '🧘' : '🏋️',
            category: 'ท่าทางขาและลำตัว',
            confidence: 88,
            priority: 72
          });
        } else if (avgKnee > 158 && avgHip > 155) {
          candidates.push({
            code: 'standing',
            label: 'ยืนตรง',
            icon: '🧍',
            category: 'ท่าทางร่างกาย',
            confidence: 85,
            priority: 30
          });
        }
      }

      // Bowing / Leaning Forward (โค้งคำนับ / ก้มศีรษะ)
      if (face && face.headPose.pitch > 24) {
        candidates.push({
          code: 'bowing',
          label: 'ก้มศีรษะ / โค้งคำนับ',
          icon: '🙇',
          category: 'ท่าทางศีรษะ',
          confidence: 84,
          priority: 65
        });
      } else if (pose.spineTilt !== null && Math.abs(pose.spineTilt) > 14) {
        candidates.push({
          code: 'leaning',
          label: pose.spineTilt > 0 ? 'เอียงตัวด้านซ้าย' : 'เอียงตัวด้านขวา',
          icon: '↗️',
          category: 'ท่าทางลำตัว',
          confidence: 82,
          priority: 55
        });
      }
    }

    // -----------------------------------------------------------------------
    // 4. HAND-TO-FACE INTERACTIONS & EXPRESSIVE HAND GESTURES
    // -----------------------------------------------------------------------
    if (face && hands?.length) {
      const fMouth = midpoint(face.anchors.mouthL, face.anchors.mouthR);
      const fChin = face.anchors.chin;
      const fTop = face.anchors.topForehead;
      const faceScale = Math.max(face.cheekWidth, 1);

      for (const h of hands) {
        const tipIndex = h.landmarks[8];
        const tipMid = h.landmarks[12];
        const dMouth = dist2D(tipIndex, fMouth, imgW, imgH) / faceScale;
        const dChin = dist2D(tipMid, fChin, imgW, imgH) / faceScale;
        const dForehead = dist2D(tipMid, fTop, imgW, imgH) / faceScale;

        if (dMouth < 0.34 && h.fingers[1].extended && !h.fingers[2].extended && !h.fingers[3].extended) {
          candidates.push({
            code: 'shush',
            label: 'ทำท่าจุ๊ๆ (นิ้วแตะปาก)',
            icon: '🤫',
            category: 'ท่าทางมือและใบหน้า',
            confidence: 90,
            priority: 88
          });
        } else if (dMouth < 0.36 && h.extendedCount >= 3) {
          candidates.push({
            code: 'cover_mouth',
            label: 'เอามือปิดปาก',
            icon: '🤭',
            category: 'ท่าทางมือและใบหน้า',
            confidence: 86,
            priority: 83
          });
        } else if (dChin < 0.38) {
          candidates.push({
            code: 'hand_on_chin',
            label: 'เท้าคาง / ครุ่นคิด',
            icon: '🤔',
            category: 'ท่าทางมือและใบหน้า',
            confidence: 83,
            priority: 74
          });
        } else if (dForehead < 0.45) {
          candidates.push({
            code: 'hand_on_head',
            label: 'แตะศีรษะ / กุมขมับ',
            icon: '🤦',
            category: 'ท่าทางมือและใบหน้า',
            confidence: 84,
            priority: 74
          });
        }
      }
    }

    // Single / Dual Hand Symbolic Gestures (if no higher-priority full-body action)
    if (hands?.length) {
      for (const h of hands) {
        const ext = h.fingers.map((f) => f.extended);
        // I Love You (🤟): Thumb + Index + Pinky extended
        if (ext[0] && ext[1] && !ext[2] && !ext[3] && ext[4]) {
          candidates.push({
            code: 'ily',
            label: 'ทำมือไอเลิฟยู (I Love You)',
            icon: '🤟',
            category: 'ภาษามือ',
            confidence: 93,
            priority: 78
          });
        } else if (h.pinchRatio < 0.28 && !ext[2] && !ext[3] && !ext[4]) {
          // Mini-heart (🫰): Thumb and index tips touching, other 3 curled
          candidates.push({
            code: 'mini_heart',
            label: 'ทำมินิฮาร์ท',
            icon: '🫰',
            category: 'ภาษามือ',
            confidence: 86,
            priority: 77
          });
        } else if (h.gesture === 'โอเค / จีบนิ้ว') {
          candidates.push({
            code: 'ok_sign',
            label: 'ทำมือโอเค (OK)',
            icon: '👌',
            category: 'ภาษามือ',
            confidence: 90,
            priority: 70
          });
        } else if (h.gesture === 'ชู 2 นิ้ว (Peace)') {
          candidates.push({
            code: 'peace',
            label: 'ชู 2 นิ้ว (Peace)',
            icon: '✌️',
            category: 'ภาษามือ',
            confidence: 92,
            priority: 70
          });
        } else if (h.gesture === 'กดไลก์ (Thumb)') {
          candidates.push({
            code: 'thumbs_up',
            label: 'ยกนิ้วโป้ง / เยี่ยม',
            icon: '👍',
            category: 'ภาษามือ',
            confidence: 90,
            priority: 70
          });
        } else if (h.gesture === 'นิ้วชี้ (Point)') {
          candidates.push({
            code: 'pointing',
            label: 'ชี้นิ้ว',
            icon: '☝️',
            category: 'ภาษามือ',
            confidence: 86,
            priority: 64
          });
        } else if (h.gesture === 'แบมือ (Open)') {
          candidates.push({
            code: 'open_palm',
            label: 'ยกมือแบ / หยุด',
            icon: '✋',
            category: 'ภาษามือ',
            confidence: 84,
            priority: 52
          });
        } else if (h.gesture === 'กำหมัด (Fist)') {
          candidates.push({
            code: 'fist',
            label: 'กำหมัด',
            icon: '✊',
            category: 'ภาษามือ',
            confidence: 85,
            priority: 52
          });
        }
      }
    }

    // Default calm posture if body/face visible with no active gesture
    if (candidates.length === 0 && (pose || face)) {
      candidates.push({
        code: 'idle',
        label: pose?.postureLabel === 'สมดุลดี' ? 'อยู่ในท่าปกติ (สมดุลดี)' : (pose?.postureLabel || 'ตรวจจับใบหน้าปกติ'),
        icon: '●',
        category: 'สถานะทั่วไป',
        confidence: 80,
        priority: 10
      });
    }

    candidates.sort((a, b) => b.priority - a.priority || b.confidence - a.confidence);
    const topRaw = candidates[0] || null;
    const secondary = candidates.find((c) => c.code !== topRaw?.code && c.priority >= 50) || null;

    if (!topRaw) {
      return { primary: null, secondary: null, all: [] };
    }

    // Smooth across last 5 live frames (immediate on static photos)
    let primary = topRaw;
    if (!isStatic) {
      this.voteBuffer.push(topRaw);
      if (this.voteBuffer.length > 5) this.voteBuffer.shift();

      const counts = new Map();
      for (const item of this.voteBuffer) {
        counts.set(item.code, (counts.get(item.code) || 0) + 1);
      }
      let winnerCode = topRaw.code;
      let maxVotes = 0;
      for (const [code, cnt] of counts.entries()) {
        if (cnt > maxVotes) {
          maxVotes = cnt;
          winnerCode = code;
        }
      }
      primary = [...this.voteBuffer].reverse().find((x) => x.code === winnerCode) || topRaw;
    }

    // Log meaningful actions (exclude generic idle) into recent timeline
    if (primary.code !== 'idle' && primary.code !== 'standing') {
      const sameRecent = primary.code === this.lastLoggedCode && now - this.lastLoggedAt < 5000;
      if (!sameRecent) {
        this.lastLoggedCode = primary.code;
        this.lastLoggedAt = now;
        this.history.unshift({
          id: `act_${now}_${primary.code}`,
          ...primary,
          timestamp: now
        });
        if (this.history.length > 15) this.history.pop();
      }
    }

    return { primary, secondary, all: candidates.slice(0, 3) };
  }

  /**
   * Dedicated Thai Wai / Prayer Hands (พนมมือ / ไหว้) detector
   * Works accurately with 2 hands (21-pt) OR pose fallback when palms overlap
   */
  _detectWai(face, pose, hands, imgW, imgH, shWidth, pVis) {
    const noseY = face?.anchors?.noseTip?.y ?? (pVis(0) ? pose.landmarks[0].y : null);
    const chinY = face?.anchors?.chin?.y ?? (noseY !== null ? noseY + 0.08 : null);
    const foreheadY = face?.anchors?.topForehead?.y ?? (noseY !== null ? noseY - 0.08 : null);
    const centerX = face?.anchors?.noseTip?.x ?? (pose?.shMid?.x ?? 0.5);

    const classifyWaiLevel = (tipY) => {
      if (foreheadY !== null && tipY <= foreheadY + 0.06) return 'ไหว้ระดับหน้าผาก (พนมมือสูง)';
      if (chinY !== null && tipY <= chinY + 0.05) return 'ไหว้ระดับคาง / จมูก';
      return 'พนมมือระดับอก (ไหว้)';
    };

    // Method A: Two detected 21-point hands pressed together pointing upward
    if (hands && hands.length >= 2) {
      const h1 = hands[0].landmarks;
      const h2 = hands[1].landmarks;
      const scale = Math.max((hands[0].palmWidth + hands[1].palmWidth) * 0.5, 20);

      const wristDist = dist2D(h1[0], h2[0], imgW, imgH) / scale;
      const palmDist = dist2D(h1[9], h2[9], imgW, imgH) / scale;
      const tipDist = dist2D(h1[12], h2[12], imgW, imgH) / scale;

      const h1Up = h1[12].y < h1[0].y - 0.03;
      const h2Up = h2[12].y < h2[0].y - 0.03;
      const palmsTogether = palmDist < 1.35 && tipDist < 1.35 && wristDist < 1.65;
      const fingersTogether = hands[0].extendedCount >= 3 && hands[1].extendedCount >= 3;

      if (h1Up && h2Up && palmsTogether && fingersTogether) {
        const avgTipY = (h1[12].y + h2[12].y) * 0.5;
        return {
          code: 'wai',
          label: classifyWaiLevel(avgTipY),
          icon: '🙏',
          category: 'การกระทำ / ไหว้',
          confidence: 96,
          priority: 98
        };
      }
    }

    // Method B: Pose + optional single overlapping hand fallback (crucial when one hand occludes the other in front-facing Wai!)
    if (pose?.landmarks && pVis(15) && pVis(16) && pVis(13) && pVis(14)) {
      const lm = pose.landmarks;
      const wristGap = dist2D(lm[15], lm[16], imgW, imgH) / Math.max(shWidth, 1);
      const indexGap =
        pVis(19) && pVis(20)
          ? dist2D(lm[19], lm[20], imgW, imgH) / Math.max(shWidth, 1)
          : wristGap;
      const elbowsBent =
        (pose.angles.leftElbow !== null && pose.angles.leftElbow < 118) &&
        (pose.angles.rightElbow !== null && pose.angles.rightElbow < 118);

      const handsMid = midpoint(lm[15], lm[16]);
      const nearCenter = Math.abs(handsMid.x - centerX) < 0.16;
      const handsAboveElbows = lm[15].y < lm[13].y && lm[16].y < lm[14].y;
      const fingerTipY = pVis(19) && pVis(20) ? (lm[19].y + lm[20].y) * 0.5 : handsMid.y - 0.06;

      if (wristGap < 0.36 && indexGap < 0.34 && elbowsBent && nearCenter && handsAboveElbows) {
        return {
          code: 'wai',
          label: classifyWaiLevel(fingerTipY),
          icon: '🙏',
          category: 'การกระทำ / ไหว้',
          confidence: 91,
          priority: 96
        };
      }
    }

    return null;
  }

  /**
   * Detect dynamic waving from horizontal wrist oscillation
   */
  _detectWaving(pose, hands, pVis) {
    if (!pose?.landmarks || !pose.shMid) return null;
    const lm = pose.landmarks;
    const checkSide = (keyX, keyY, wristIdx) => {
      if (!pVis(wristIdx)) return false;
      // Wrist should be raised near or above chest/shoulder
      if (lm[wristIdx].y > pose.shMid.y + 0.12) return false;
      const xs = this.motionBuffer.map((m) => m[keyX]).filter((v) => v !== null);
      if (xs.length < 6) return false;

      let reversals = 0;
      let prevDir = 0;
      let span = Math.max(...xs) - Math.min(...xs);
      for (let i = 1; i < xs.length; i++) {
        const dx = xs[i] - xs[i - 1];
        if (Math.abs(dx) < 0.008) continue;
        const dir = dx > 0 ? 1 : -1;
        if (prevDir !== 0 && dir !== prevDir) reversals++;
        prevDir = dir;
      }
      return reversals >= 2 && span > 0.045;
    };

    const hasOpenHand = !hands?.length || hands.some((h) => h.extendedCount >= 4);
    if (hasOpenHand && (checkSide('lWrX', 'lWrY', 15) || checkSide('rWrX', 'rWrY', 16))) {
      return {
        code: 'waving',
        label: 'โบกมือทักทาย',
        icon: '👋',
        category: 'การกระทำเคลื่อนไหว',
        confidence: 92,
        priority: 95
      };
    }
    return null;
  }

  /**
   * Detect dynamic clapping from repeated wrist gap narrowing & widening
   */
  _detectClapping() {
    const gaps = this.motionBuffer.map((m) => m.wristGap).filter((v) => v !== null);
    if (gaps.length < 6) return null;

    let closePeaks = 0;
    let wasClose = false;
    const minGap = Math.min(...gaps);
    const maxGap = Math.max(...gaps);

    for (const g of gaps) {
      if (g < 0.28 && !wasClose) {
        closePeaks++;
        wasClose = true;
      } else if (g > 0.42) {
        wasClose = false;
      }
    }

    if (closePeaks >= 2 && minGap < 0.26 && maxGap - minGap > 0.18) {
      return {
        code: 'clapping',
        label: 'ปรบมือ',
        icon: '👏',
        category: 'การกระทำเคลื่อนไหว',
        confidence: 90,
        priority: 94
      };
    }
    return null;
  }
}
