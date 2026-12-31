// Shared Photo-to-Photo Visual Matcher Engine for Riddhi Siddhi Electronic Apps
// Supports: Auto-Focus foreground detection, Touch/Mouse interactive Crop & 90° Rotate,
// MobileNet v2 AI embeddings (cached in IndexedDB), Lighting-invariant center-weighted
// structural/color signatures, and full 0° / 90° / 180° / 270° / Mirror orientation matching.
// Zero API keys required — runs 100% client-side in the browser.

(function (global) {
    'use strict';

    const VEC_DB_NAME = 'rk_visual_index_db';
    const VEC_STORE = 'vectors';
    const VEC_VERSION = 'mb2a05_v2';

    const productVisualCache = new Map(); // url -> { sig, emb, hashKey }
    const productMetaPending = new Map(); // url -> Promise<entry>
    let mobileNetModel = null;
    let mobileNetPromise = null;
    let mobileNetFailed = false;
    let prewarmPromise = null;
    let tesseractPromise = null;

    const STOP_WORDS = new Set([
        'the', 'and', 'for', 'with', 'from', 'new', 'best', 'pack', 'unit', 'pcs',
        'only', 'mrp', 'off', 'india', 'made', 'riddhi', 'siddhi', 'mobile', 'electronic',
        'product', 'item', 'fast', 'delivery', 'quality', 'guaranteed', 'fresh', 'box', 'original', 'store'
    ]);

    function escapeHtml(val) {
        return String(val == null ? '' : val)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function getProductPhotos(product) {
        if (!product || typeof product !== 'object') return [];
        const seen = new Set();
        const out = [];
        const push = (u) => {
            if (typeof u !== 'string') return;
            const clean = u.trim();
            if (!clean || seen.has(clean)) return;
            seen.add(clean);
            out.push(clean);
        };
        push(product.image);
        if (Array.isArray(product.images)) {
            for (const u of product.images) {
                push(u);
                if (out.length >= 3) break;
            }
        }
        return out.slice(0, 3);
    }

    function hashUrlKey(url) {
        const s = String(url || '');
        let h1 = 2166136261 >>> 0;
        let h2 = 0x811c9dc5 >>> 0;
        const step = s.length > 8000 ? Math.max(1, Math.floor(s.length / 4000)) : 1;
        for (let i = 0; i < s.length; i += step) {
            const c = s.charCodeAt(i);
            h1 ^= c;
            h1 = Math.imul(h1, 16777619) >>> 0;
            h2 ^= (c + (i & 255));
            h2 = Math.imul(h2, 16777619) >>> 0;
        }
        return `${VEC_VERSION}_${s.length}_${h1.toString(36)}_${h2.toString(36)}`;
    }

    function openVecDB() {
        return new Promise((resolve, reject) => {
            if (!global.indexedDB) return reject(new Error('No IDB'));
            const req = indexedDB.open(VEC_DB_NAME, 1);
            req.onupgradeneeded = (e) => {
                const db = e.target.result;
                if (!db.objectStoreNames.contains(VEC_STORE)) {
                    db.createObjectStore(VEC_STORE);
                }
            };
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => reject(req.error);
        });
    }

    function idbGetEmbedding(hashKey) {
        return openVecDB().then((db) => new Promise((resolve) => {
            try {
                const tx = db.transaction(VEC_STORE, 'readonly');
                const req = tx.objectStore(VEC_STORE).get(hashKey);
                req.onsuccess = () => {
                    const val = req.result;
                    db.close();
                    if (val && (val instanceof Float32Array || Array.isArray(val)) && val.length >= 256) {
                        resolve(val instanceof Float32Array ? val : new Float32Array(val));
                    } else {
                        resolve(null);
                    }
                };
                req.onerror = () => { db.close(); resolve(null); };
            } catch (e) {
                try { db.close(); } catch (ce) {}
                resolve(null);
            }
        })).catch(() => null);
    }

    function idbSaveEmbedding(hashKey, floatArr) {
        if (!floatArr || !hashKey) return;
        openVecDB().then((db) => {
            try {
                const tx = db.transaction(VEC_STORE, 'readwrite');
                tx.objectStore(VEC_STORE).put(floatArr, hashKey);
                tx.oncomplete = () => db.close();
            } catch (e) {
                try { db.close(); } catch (ce) {}
            }
        }).catch(() => {});
    }

    function loadExternalScriptOnce(id, src, timeoutMs = 12000) {
        return new Promise((resolve) => {
            const existing = document.getElementById(id);
            if (existing) {
                if (existing.getAttribute('data-loaded') === '1') return resolve(true);
                const timer = setTimeout(() => resolve(false), timeoutMs);
                existing.addEventListener('load', () => { clearTimeout(timer); resolve(true); }, { once: true });
                existing.addEventListener('error', () => { clearTimeout(timer); resolve(false); }, { once: true });
                return;
            }
            const script = document.createElement('script');
            script.id = id;
            script.src = src;
            script.async = true;
            script.crossOrigin = 'anonymous';
            const timer = setTimeout(() => resolve(false), timeoutMs);
            script.onload = () => {
                clearTimeout(timer);
                script.setAttribute('data-loaded', '1');
                resolve(true);
            };
            script.onerror = () => {
                clearTimeout(timer);
                resolve(false);
            };
            document.head.appendChild(script);
        });
    }

    function ensureMobileNetLoaded(onBadge) {
        if (mobileNetModel) {
            if (typeof onBadge === 'function') onBadge('AI READY', 'ready');
            return Promise.resolve(mobileNetModel);
        }
        if (mobileNetFailed) {
            if (typeof onBadge === 'function') onBadge('PHOTO MATCH', 'info');
            return Promise.resolve(null);
        }
        if (mobileNetPromise) return mobileNetPromise;

        if (typeof onBadge === 'function') onBadge('AI Loading...', 'loading');
        mobileNetPromise = (async () => {
            try {
                const tfOk = (global.tf && typeof global.tf.tensor === 'function')
                    ? true
                    : await loadExternalScriptOnce('rkTfjsCdn', 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.20.0/dist/tf.min.js', 12000);
                if (!tfOk || !global.tf) {
                    mobileNetFailed = true;
                    if (typeof onBadge === 'function') onBadge('PHOTO MATCH', 'info');
                    return null;
                }
                const mnOk = (global.mobilenet && typeof global.mobilenet.load === 'function')
                    ? true
                    : await loadExternalScriptOnce('rkMobilenetCdn', 'https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@2.1.1/dist/mobilenet.min.js', 12000);
                if (!mnOk || !global.mobilenet) {
                    mobileNetFailed = true;
                    if (typeof onBadge === 'function') onBadge('PHOTO MATCH', 'info');
                    return null;
                }
                const model = await Promise.race([
                    global.mobilenet.load({ version: 2, alpha: 0.5 }),
                    new Promise((_, rej) => setTimeout(() => rej(new Error('MobileNet timeout')), 18000))
                ]);
                mobileNetModel = model;
                if (typeof onBadge === 'function') onBadge('AI READY', 'ready');
                return model;
            } catch (e) {
                mobileNetFailed = true;
                if (typeof onBadge === 'function') onBadge('PHOTO MATCH', 'info');
                return null;
            } finally {
                if (!mobileNetModel) mobileNetPromise = null;
            }
        })();
        return mobileNetPromise;
    }

    function normalizeVec(raw) {
        const out = new Float32Array(raw.length);
        let sumSq = 0;
        for (let i = 0; i < raw.length; i++) {
            const v = Number(raw[i]) || 0;
            out[i] = v;
            sumSq += v * v;
        }
        const norm = Math.sqrt(sumSq);
        if (norm > 1e-8) {
            for (let i = 0; i < out.length; i++) out[i] /= norm;
        }
        return out;
    }

    function dotNormalized(a, b) {
        if (!a || !b || a.length !== b.length) return 0;
        let s = 0;
        for (let i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }

    async function extractEmbedding(canvasEl, model) {
        if (!model || !canvasEl) return null;
        let tensor = null;
        try {
            tensor = model.infer(canvasEl, true);
            const raw = await tensor.data();
            return normalizeVec(raw);
        } catch (e) {
            return null;
        } finally {
            if (tensor && typeof tensor.dispose === 'function') {
                try { tensor.dispose(); } catch (de) {}
            }
        }
    }

    function rgbToHsv(r, g, b) {
        const rn = r / 255, gn = g / 255, bn = b / 255;
        const max = Math.max(rn, gn, bn);
        const min = Math.min(rn, gn, bn);
        const d = max - min;
        let h = 0;
        if (d > 1e-6) {
            if (max === rn) h = ((gn - bn) / d) % 6;
            else if (max === gn) h = (bn - rn) / d + 2;
            else h = (rn - gn) / d + 4;
            h *= 60;
            if (h < 0) h += 360;
        }
        const s = max > 1e-6 ? d / max : 0;
        return [h, s, max];
    }

    function computeRegionStructuralSig(sourceEl, sx, sy, sw, sh) {
        // Horizontal dHash (9x8 -> 64 bits)
        const hc = document.createElement('canvas');
        hc.width = 9; hc.height = 8;
        const hctx = hc.getContext('2d', { willReadFrequently: true });
        hctx.fillStyle = '#ffffff';
        hctx.fillRect(0, 0, 9, 8);
        hctx.drawImage(sourceEl, sx, sy, sw, sh, 0, 0, 9, 8);
        const hData = hctx.getImageData(0, 0, 9, 8).data;
        const hLum = new Float32Array(72);
        for (let i = 0; i < 72; i++) {
            hLum[i] = 0.299 * hData[i * 4] + 0.587 * hData[i * 4 + 1] + 0.114 * hData[i * 4 + 2];
        }
        let dhash = '';
        for (let y = 0; y < 8; y++) {
            for (let x = 0; x < 8; x++) dhash += hLum[y * 9 + x] > hLum[y * 9 + x + 1] ? '1' : '0';
        }

        // Vertical vHash (8x9 -> 64 bits)
        const vc = document.createElement('canvas');
        vc.width = 8; vc.height = 9;
        const vctx = vc.getContext('2d', { willReadFrequently: true });
        vctx.fillStyle = '#ffffff';
        vctx.fillRect(0, 0, 8, 9);
        vctx.drawImage(sourceEl, sx, sy, sw, sh, 0, 0, 8, 9);
        const vData = vctx.getImageData(0, 0, 8, 9).data;
        const vLum = new Float32Array(72);
        for (let i = 0; i < 72; i++) {
            vLum[i] = 0.299 * vData[i * 4] + 0.587 * vData[i * 4 + 1] + 0.114 * vData[i * 4 + 2];
        }
        let vhash = '';
        for (let y = 0; y < 8; y++) {
            for (let x = 0; x < 8; x++) vhash += vLum[y * 8 + x] > vLum[(y + 1) * 8 + x] ? '1' : '0';
        }

        // 32x32 working canvas for zero-mean NCC, center-weighted HSV histogram & 4x4 Sobel edge layout
        const wc = document.createElement('canvas');
        wc.width = 32; wc.height = 32;
        const wctx = wc.getContext('2d', { willReadFrequently: true });
        wctx.fillStyle = '#ffffff';
        wctx.fillRect(0, 0, 32, 32);
        wctx.drawImage(sourceEl, sx, sy, sw, sh, 0, 0, 32, 32);
        const px = wctx.getImageData(0, 0, 32, 32).data;

        const gray = new Float32Array(1024);
        const hueHist = new Float32Array(24);
        const satHist = new Float32Array(6);
        const valHist = new Float32Array(6);
        let hueTotal = 0;

        for (let i = 0; i < 1024; i++) {
            const r = px[i * 4], g = px[i * 4 + 1], b = px[i * 4 + 2];
            gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
            const [h, s, v] = rgbToHsv(r, g, b);
            const py = ((i >> 5) - 15.5) / 15.5;
            const pxn = ((i & 31) - 15.5) / 15.5;
            const cw = 0.30 + 0.70 * Math.exp(-2.6 * (pxn * pxn + py * py));
            if (s > 0.18 && v > 0.12 && v < 0.96) {
                const hb = Math.min(23, Math.floor((h / 360) * 24));
                hueHist[hb] += s * cw;
                hueTotal += s * cw;
            }
            satHist[Math.min(5, Math.floor(s * 6))] += cw;
            valHist[Math.min(5, Math.floor(v * 6))] += cw;
        }
        if (hueTotal > 1e-6) {
            for (let i = 0; i < 24; i++) hueHist[i] /= hueTotal;
        }
        let satSum = 0, valSum = 0;
        for (let i = 0; i < 6; i++) { satSum += satHist[i]; valSum += valHist[i]; }
        for (let i = 0; i < 6; i++) {
            satHist[i] /= (satSum || 1);
            valHist[i] /= (valSum || 1);
        }

        // 12x12 zero-mean unit-variance patch for lighting-invariant NCC
        const nc = document.createElement('canvas');
        nc.width = 12; nc.height = 12;
        const nctx = nc.getContext('2d', { willReadFrequently: true });
        nctx.drawImage(wc, 0, 0, 12, 12);
        const nd = nctx.getImageData(0, 0, 12, 12).data;
        const ncc = new Float32Array(144);
        let mean = 0;
        for (let i = 0; i < 144; i++) {
            ncc[i] = 0.299 * nd[i * 4] + 0.587 * nd[i * 4 + 1] + 0.114 * nd[i * 4 + 2];
            mean += ncc[i];
        }
        mean /= 144;
        let varSum = 0;
        for (let i = 0; i < 144; i++) {
            ncc[i] -= mean;
            varSum += ncc[i] * ncc[i];
        }
        const std = Math.sqrt(varSum);
        if (std > 1e-6) {
            for (let i = 0; i < 144; i++) ncc[i] /= std;
        }

        // 4x4 Sobel edge energy grid
        const edgeGrid = new Float32Array(16);
        for (let y = 1; y < 31; y++) {
            const gyIdx = Math.floor(y / 8);
            for (let x = 1; x < 31; x++) {
                const gxIdx = Math.floor(x / 8);
                const gx = -gray[(y - 1) * 32 + (x - 1)] + gray[(y - 1) * 32 + (x + 1)]
                    - 2 * gray[y * 32 + (x - 1)] + 2 * gray[y * 32 + (x + 1)]
                    - gray[(y + 1) * 32 + (x - 1)] + gray[(y + 1) * 32 + (x + 1)];
                const gy = -gray[(y - 1) * 32 + (x - 1)] - 2 * gray[(y - 1) * 32 + x] - gray[(y - 1) * 32 + (x + 1)]
                    + gray[(y + 1) * 32 + (x - 1)] + 2 * gray[(y + 1) * 32 + x] + gray[(y + 1) * 32 + (x + 1)];
                edgeGrid[gyIdx * 4 + gxIdx] += Math.sqrt(gx * gx + gy * gy);
            }
        }
        let edgeNorm = 0;
        for (let i = 0; i < 16; i++) edgeNorm += edgeGrid[i] * edgeGrid[i];
        edgeNorm = Math.sqrt(edgeNorm);
        if (edgeNorm > 1e-6) {
            for (let i = 0; i < 16; i++) edgeGrid[i] /= edgeNorm;
        }

        return { dhash, vhash, ncc, hueHist, satHist, valHist, edgeGrid, hasColor: hueTotal > 2.2 };
    }

    function computeCanvasVisualSignature(sourceEl, isCatalog) {
        const w = sourceEl.naturalWidth || sourceEl.videoWidth || sourceEl.width || 64;
        const h = sourceEl.naturalHeight || sourceEl.videoHeight || sourceEl.height || 64;
        const full = computeRegionStructuralSig(sourceEl, 0, 0, w, h);

        if (isCatalog) {
            const side = Math.min(w, h);
            const c86 = Math.max(16, Math.round(side * 0.86));
            const cx = Math.max(0, Math.round((w - c86) / 2));
            const cy = Math.max(0, Math.round((h - c86) / 2));
            const center = computeRegionStructuralSig(sourceEl, cx, cy, c86, c86);
            return { full, center, tight: center };
        }

        const minSide = Math.min(w, h);
        const s74 = Math.max(24, Math.round(minSide * 0.74));
        const s54 = Math.max(24, Math.round(minSide * 0.54));
        const center = computeRegionStructuralSig(sourceEl, Math.round((w - s74) / 2), Math.round((h - s74) / 2), s74, s74);
        const tight = computeRegionStructuralSig(sourceEl, Math.round((w - s54) / 2), Math.round((h - s54) / 2), s54, s54);
        return { full, center, tight };
    }

    function compareSingleRegionSig(a, b) {
        if (!a || !b || !a.dhash || !b.dhash) return 0;
        let diffH = 0, diffV = 0;
        for (let i = 0; i < 64; i++) {
            if (a.dhash[i] !== b.dhash[i]) diffH++;
            if (a.vhash[i] !== b.vhash[i]) diffV++;
        }
        const hashSim = ((64 - diffH) + (64 - diffV)) / 128;

        let nccDot = 0;
        for (let i = 0; i < 144; i++) nccDot += a.ncc[i] * b.ncc[i];
        const nccSim = Math.max(0, Math.min(1, (nccDot + 1) * 0.5));

        let hueSim = 0;
        if (a.hasColor && b.hasColor) {
            for (let i = 0; i < 24; i++) {
                const prev = b.hueHist[(i + 23) % 24] * 0.35;
                const curr = b.hueHist[i];
                const next = b.hueHist[(i + 1) % 24] * 0.35;
                hueSim += Math.min(a.hueHist[i], Math.min(1, curr + prev + next));
            }
        } else if (!a.hasColor && !b.hasColor) {
            hueSim = 0.72;
        } else {
            hueSim = 0.32;
        }
        let satSim = 0, valSim = 0;
        for (let i = 0; i < 6; i++) {
            satSim += Math.min(a.satHist[i], b.satHist[i]);
            valSim += Math.min(a.valHist[i], b.valHist[i]);
        }
        const colorSim = hueSim * 0.62 + satSim * 0.22 + valSim * 0.16;

        let edgeDot = 0;
        for (let i = 0; i < 16; i++) edgeDot += a.edgeGrid[i] * b.edgeGrid[i];
        const edgeSim = Math.max(0, Math.min(1, edgeDot));

        return hashSim * 0.22 + nccSim * 0.28 + colorSim * 0.28 + edgeSim * 0.22;
    }

    function createTransformedSquareCanvas(sourceEl, angleDeg = 0, flipH = false, targetSize = 224) {
        const w = sourceEl.naturalWidth || sourceEl.videoWidth || sourceEl.width || 64;
        const h = sourceEl.naturalHeight || sourceEl.videoHeight || sourceEl.height || 64;
        const c = document.createElement('canvas');
        c.width = targetSize;
        c.height = targetSize;
        const ctx = c.getContext('2d', { willReadFrequently: true });
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, targetSize, targetSize);

        ctx.save();
        ctx.translate(targetSize / 2, targetSize / 2);
        if (flipH) ctx.scale(-1, 1);
        if (angleDeg) ctx.rotate((angleDeg * Math.PI) / 180);
        const side = Math.max(w, h);
        const dw = Math.max(1, Math.round((w / side) * targetSize));
        const dh = Math.max(1, Math.round((h / side) * targetSize));
        ctx.drawImage(sourceEl, 0, 0, w, h, -dw / 2, -dh / 2, dw, dh);
        ctx.restore();
        return c;
    }

    function createTransformedCanvas(sourceEl, angleDeg = 0, flipH = false, maxDim = 960) {
        const sw = sourceEl.naturalWidth || sourceEl.videoWidth || sourceEl.width || 64;
        const sh = sourceEl.naturalHeight || sourceEl.videoHeight || sourceEl.height || 64;
        const rot90 = ((angleDeg % 180) + 180) % 180 === 90;
        const rawW = rot90 ? sh : sw;
        const rawH = rot90 ? sw : sh;
        const scale = Math.min(1, maxDim / Math.max(rawW, rawH));
        const outW = Math.max(32, Math.round(rawW * scale));
        const outH = Math.max(32, Math.round(rawH * scale));
        const dw = Math.max(32, Math.round(sw * scale));
        const dh = Math.max(32, Math.round(sh * scale));

        const c = document.createElement('canvas');
        c.width = outW;
        c.height = outH;
        const ctx = c.getContext('2d', { willReadFrequently: true });
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, outW, outH);
        ctx.translate(outW / 2, outH / 2);
        if (flipH) ctx.scale(-1, 1);
        if (angleDeg) ctx.rotate((angleDeg * Math.PI) / 180);
        ctx.drawImage(sourceEl, 0, 0, sw, sh, -dw / 2, -dh / 2, dw, dh);
        return c;
    }

    function captureWysiwygVideoCanvas(videoEl, maxDim = 960) {
        const vw = videoEl.videoWidth;
        const vh = videoEl.videoHeight;
        const rect = videoEl.getBoundingClientRect();
        const targetRatio = (rect.width > 0 && rect.height > 0) ? (rect.width / rect.height) : (4 / 3);
        const videoRatio = vw / vh;
        let sx = 0, sy = 0, sw = vw, sh = vh;
        if (videoRatio > targetRatio) {
            sw = Math.round(vh * targetRatio);
            sx = Math.round((vw - sw) / 2);
        } else {
            sh = Math.round(vw / targetRatio);
            sy = Math.round((vh - sh) / 2);
        }
        const scale = Math.min(1, maxDim / Math.max(sw, sh));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(64, Math.round(sw * scale));
        canvas.height = Math.max(64, Math.round(sh * scale));
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
        return canvas;
    }

    function detectAutoFocusRect(sourceCanvas) {
        const fallback = { x: 0.12, y: 0.12, w: 0.76, h: 0.76, isTight: false };
        if (!sourceCanvas || sourceCanvas.width < 32 || sourceCanvas.height < 32) return fallback;
        try {
            const gw = 96;
            const gh = Math.max(48, Math.min(96, Math.round((sourceCanvas.height / sourceCanvas.width) * 96)));
            const wc = document.createElement('canvas');
            wc.width = gw; wc.height = gh;
            const ctx = wc.getContext('2d', { willReadFrequently: true });
            ctx.drawImage(sourceCanvas, 0, 0, gw, gh);
            const px = ctx.getImageData(0, 0, gw, gh).data;

            const gray = new Float32Array(gw * gh);
            let borderR = 0, borderG = 0, borderB = 0, borderCount = 0;
            for (let y = 0; y < gh; y++) {
                for (let x = 0; x < gw; x++) {
                    const i = y * gw + x;
                    const r = px[i * 4], g = px[i * 4 + 1], b = px[i * 4 + 2];
                    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
                    if (x < 6 || x >= gw - 6 || y < 6 || y >= gh - 6) {
                        borderR += r; borderG += g; borderB += b; borderCount++;
                    }
                }
            }
            const bgR = borderR / (borderCount || 1);
            const bgG = borderG / (borderCount || 1);
            const bgB = borderB / (borderCount || 1);

            const cells = 12;
            const cellScores = new Float32Array(cells * cells);
            const cellCounts = new Float32Array(cells * cells);
            for (let y = 1; y < gh - 1; y++) {
                const cy = Math.min(cells - 1, Math.floor((y / gh) * cells));
                const ny = (y - gh * 0.5) / (gh * 0.5);
                for (let x = 1; x < gw - 1; x++) {
                    const cx = Math.min(cells - 1, Math.floor((x / gw) * cells));
                    const nx = (x - gw * 0.5) / (gw * 0.5);
                    const i = y * gw + x;
                    const gx = -gray[i - gw - 1] + gray[i - gw + 1] - 2 * gray[i - 1] + 2 * gray[i + 1] - gray[i + gw - 1] + gray[i + gw + 1];
                    const gy = -gray[i - gw - 1] - 2 * gray[i - gw] - gray[i - gw + 1] + gray[i + gw - 1] + 2 * gray[i + gw] + gray[i + gw + 1];
                    const sharp = Math.min(255, Math.sqrt(gx * gx + gy * gy) * 0.35);
                    const dr = px[i * 4] - bgR, dg = px[i * 4 + 1] - bgG, db = px[i * 4 + 2] - bgB;
                    const bgDiff = Math.min(255, Math.sqrt(dr * dr + dg * dg + db * db) * 0.9);
                    const centerPrior = 0.25 + 0.75 * Math.exp(-2.1 * (nx * nx + ny * ny));
                    const s = (sharp * 0.62 + bgDiff * 0.38) * centerPrior;
                    const ci = cy * cells + cx;
                    cellScores[ci] += s;
                    cellCounts[ci] += 1;
                }
            }

            let maxCell = 0;
            for (let i = 0; i < cellScores.length; i++) {
                cellScores[i] /= (cellCounts[i] || 1);
                if (cellScores[i] > maxCell) maxCell = cellScores[i];
            }
            if (maxCell <= 1e-3) return fallback;

            const thresh = maxCell * 0.44;
            let minX = cells, maxX = -1, minY = cells, maxY = -1;
            for (let y = 0; y < cells; y++) {
                for (let x = 0; x < cells; x++) {
                    if (cellScores[y * cells + x] >= thresh) {
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                    }
                }
            }
            if (maxX < minX || maxY < minY) return fallback;

            let x = Math.max(0, minX / cells - 0.05);
            let y = Math.max(0, minY / cells - 0.05);
            let r = Math.min(1, (maxX + 1) / cells + 0.05);
            let b = Math.min(1, (maxY + 1) / cells + 0.05);
            let w = r - x;
            let h = b - y;
            if (w < 0.30) { const pad = (0.30 - w) / 2; x = Math.max(0, x - pad); w = Math.min(1 - x, 0.30); }
            if (h < 0.30) { const pad = (0.30 - h) / 2; y = Math.max(0, y - pad); h = Math.min(1 - y, 0.30); }
            return { x, y, w, h, isTight: (w * h) < 0.72 };
        } catch (e) {
            return fallback;
        }
    }

    function cropCanvasByNormRect(sourceCanvas, rect, maxDim = 720) {
        const sw = sourceCanvas.width || 64;
        const sh = sourceCanvas.height || 64;
        const sx = Math.max(0, Math.round(rect.x * sw));
        const sy = Math.max(0, Math.round(rect.y * sh));
        const cw = Math.max(24, Math.min(sw - sx, Math.round(rect.w * sw)));
        const ch = Math.max(24, Math.min(sh - sy, Math.round(rect.h * sh)));
        const scale = Math.min(1, maxDim / Math.max(cw, ch));
        const out = document.createElement('canvas');
        out.width = Math.max(32, Math.round(cw * scale));
        out.height = Math.max(32, Math.round(ch * scale));
        const ctx = out.getContext('2d', { willReadFrequently: true });
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, out.width, out.height);
        ctx.drawImage(sourceCanvas, sx, sy, cw, ch, 0, 0, out.width, out.height);
        return out;
    }

    function buildQuerySigVariants(canvasEl, autoFocusCanvas, isManualCrop) {
        const angles = [
            { angle: 0, flip: false, label: '' },
            { angle: 90, flip: false, label: '↻ 90°' },
            { angle: 180, flip: false, label: '↕ 180°' },
            { angle: 270, flip: false, label: '↺ 270°' },
            { angle: 0, flip: true, label: '⇄ Mirror' },
            { angle: 90, flip: true, label: '↻ 90° Mirror' },
            { angle: 180, flip: true, label: '↕ 180° Mirror' },
            { angle: 270, flip: true, label: '↺ 270° Mirror' }
        ];
        const variants = [];
        const primary = (!isManualCrop && autoFocusCanvas) ? autoFocusCanvas : canvasEl;
        for (const o of angles) {
            try {
                const tc = (o.angle === 0 && !o.flip)
                    ? primary
                    : createTransformedCanvas(primary, o.angle, o.flip, 192);
                variants.push({
                    label: o.label,
                    angle: o.angle,
                    flip: o.flip,
                    sig: computeCanvasVisualSignature(tc, false)
                });
            } catch (e) {}
        }
        if (!isManualCrop && autoFocusCanvas && autoFocusCanvas !== canvasEl) {
            for (const ang of [0, 90, 180, 270]) {
                try {
                    const tc = ang === 0 ? canvasEl : createTransformedCanvas(canvasEl, ang, false, 192);
                    variants.push({
                        label: ang === 0 ? '' : (ang === 180 ? '↕ 180°' : (ang === 90 ? '↻ 90°' : '↺ 270°')),
                        angle: ang,
                        flip: false,
                        sig: computeCanvasVisualSignature(tc, false)
                    });
                } catch (e) {}
            }
        }
        return variants;
    }

    function compareVisualSignatures(sigQuery, sigProd) {
        if (!sigQuery || !sigProd) return 0;
        return Math.max(
            compareSingleRegionSig(sigQuery.full, sigProd.full),
            compareSingleRegionSig(sigQuery.center, sigProd.full) * 0.99,
            compareSingleRegionSig(sigQuery.center, sigProd.center),
            compareSingleRegionSig(sigQuery.tight, sigProd.full) * 0.96,
            compareSingleRegionSig(sigQuery.tight, sigProd.center) * 0.97
        );
    }

    function compareAllSigVariantsToProduct(sigVariants, prodSig) {
        if (!prodSig || !Array.isArray(sigVariants) || sigVariants.length === 0) {
            return { score: 0, label: '', angle: 0 };
        }
        let best = 0, bestLabel = '', bestAngle = 0;
        for (const v of sigVariants) {
            const raw = compareVisualSignatures(v.sig, prodSig);
            const adj = v.label === '' ? raw : raw * 0.995;
            if (adj > best) {
                best = adj;
                bestLabel = v.label;
                bestAngle = v.angle;
            }
        }
        return { score: best, label: bestLabel, angle: bestAngle };
    }

    function compareAllEmbVariantsToProduct(embVariants, prodEmb) {
        if (!prodEmb || !Array.isArray(embVariants) || embVariants.length === 0) {
            return { score: 0, label: '', angle: 0 };
        }
        let best = 0, bestLabel = '', bestAngle = 0;
        for (const v of embVariants) {
            if (!v || !v.emb) continue;
            const raw = dotNormalized(v.emb, prodEmb);
            const boost = v.isFocus ? 1.015 : 1.0;
            const tieBreak = v.label === '' ? 1.0 : 0.995;
            const sc = Math.min(1, Math.max(0, raw * boost * tieBreak));
            if (sc > best) {
                best = sc;
                bestLabel = v.label;
                bestAngle = v.angle || 0;
            }
        }
        return { score: best, label: bestLabel, angle: bestAngle };
    }

    function loadImageElement(url) {
        return new Promise((resolve) => {
            const img = new Image();
            if (!url.startsWith('data:') && !url.startsWith('blob:') && !url.startsWith('images/') && !url.startsWith('./') && !url.startsWith('/')) {
                img.crossOrigin = 'anonymous';
            }
            const timer = setTimeout(() => resolve(null), 4000);
            img.onload = () => { clearTimeout(timer); resolve(img); };
            img.onerror = () => { clearTimeout(timer); resolve(null); };
            img.src = url;
        });
    }

    async function loadOrBuildProductEntry(url, model) {
        if (!url || typeof url !== 'string') return null;
        const existing = productVisualCache.get(url);
        if (existing && (existing.emb || !model)) return existing;
        if (productMetaPending.has(url)) {
            const pending = await productMetaPending.get(url);
            if (pending && (pending.emb || !model)) return pending;
        }

        const p = (async () => {
            const hashKey = hashUrlKey(url);
            let sig = existing ? existing.sig : null;
            let emb = existing ? existing.emb : null;

            if (!emb && model) {
                const cachedEmb = await idbGetEmbedding(hashKey);
                if (cachedEmb) emb = cachedEmb;
            }
            if (!sig || (!emb && model)) {
                const imgEl = await loadImageElement(url);
                if (imgEl) {
                    if (!sig) {
                        try { sig = computeCanvasVisualSignature(imgEl, true); } catch (e) { sig = null; }
                    }
                    if (!emb && model) {
                        try {
                            const sq = createTransformedSquareCanvas(imgEl, 0, false, 224);
                            emb = await extractEmbedding(sq, model);
                            if (emb) idbSaveEmbedding(hashKey, emb);
                        } catch (e) { emb = null; }
                    }
                }
            }

            const entry = { sig, emb, hashKey };
            if (sig || emb) productVisualCache.set(url, entry);
            return entry;
        })();

        productMetaPending.set(url, p);
        try {
            return await p;
        } finally {
            productMetaPending.delete(url);
        }
    }

    async function prewarmIndex(products, onProgress, onBadge) {
        if (prewarmPromise) return prewarmPromise;
        prewarmPromise = (async () => {
            const model = await ensureMobileNetLoaded(onBadge);
            const list = Array.isArray(products) ? products : [];
            const urls = [];
            const seen = new Set();
            for (const prod of list) {
                for (const u of getProductPhotos(prod)) {
                    if (!seen.has(u)) { seen.add(u); urls.push(u); }
                }
            }
            let done = 0;
            for (const url of urls) {
                await loadOrBuildProductEntry(url, model);
                done++;
                if (typeof onProgress === 'function' && (done % 4 === 0 || done === urls.length)) {
                    onProgress(done, urls.length, Boolean(model));
                }
            }
            if (model && typeof onBadge === 'function') onBadge('AI READY', 'ready');
            return { total: urls.length, hasAi: Boolean(model) };
        })().finally(() => {
            prewarmPromise = null;
        });
        return prewarmPromise;
    }

    async function computeQueryEmbVariants(canvas, focusCanvas, isManualCrop, isCancelled) {
        if (!mobileNetModel) return [];
        const specs = [
            { src: focusCanvas, angle: 0, flip: false, label: '', isFocus: true },
            { src: focusCanvas, angle: 90, flip: false, label: '↻ 90°', isFocus: true },
            { src: focusCanvas, angle: 180, flip: false, label: '↕ 180°', isFocus: true },
            { src: focusCanvas, angle: 270, flip: false, label: '↺ 270°', isFocus: true },
            { src: focusCanvas, angle: 0, flip: true, label: '⇄ Mirror', isFocus: true }
        ];
        if (!isManualCrop && focusCanvas !== canvas) {
            specs.push({ src: canvas, angle: 0, flip: false, label: '', isFocus: false });
            specs.push({ src: canvas, angle: 180, flip: false, label: '↕ 180°', isFocus: false });
        }
        const results = [];
        for (const s of specs) {
            if (typeof isCancelled === 'function' && isCancelled()) return results;
            const sq = createTransformedSquareCanvas(s.src, s.angle, s.flip, 224);
            const emb = await extractEmbedding(sq, mobileNetModel);
            if (emb) results.push({ label: s.label, angle: s.angle, flip: s.flip, emb, isFocus: s.isFocus });
        }
        return results;
    }

    function tokenize(str) {
        return String(str || '')
            .toLowerCase()
            .replace(/[^a-z0-9\u0900-\u097f]+/g, ' ')
            .split(/\s+/)
            .map((t) => t.trim())
            .filter((t) => t.length >= 2);
    }

    function levenshtein(a, b) {
        if (a === b) return 0;
        const m = a.length, n = b.length;
        if (!m) return n;
        if (!n) return m;
        const dp = Array.from({ length: n + 1 }, (_, i) => i);
        for (let i = 1; i <= m; i++) {
            let prev = dp[0];
            dp[0] = i;
            for (let j = 1; j <= n; j++) {
                const tmp = dp[j];
                dp[j] = a[i - 1] === b[j - 1] ? prev : 1 + Math.min(prev, dp[j], dp[j - 1]);
                prev = tmp;
            }
        }
        return dp[n];
    }

    function computeProductPhotoMatch(product, sigVariants, embVariants) {
        const urls = getProductPhotos(product);
        let bestEmb = 0, bestStruct = 0, bestCombined = 0;
        let matchedImageUrl = urls[0] || '';
        let matchedAngleLabel = '', matchedAngleDeg = 0;
        let usedAi = false;

        for (const url of urls) {
            const entry = productVisualCache.get(url);
            if (!entry) continue;
            const sRes = (sigVariants && sigVariants.length > 0 && entry.sig)
                ? compareAllSigVariantsToProduct(sigVariants, entry.sig)
                : { score: 0, label: '', angle: 0 };
            const eRes = (embVariants && embVariants.length > 0 && entry.emb)
                ? compareAllEmbVariantsToProduct(embVariants, entry.emb)
                : { score: 0, label: '', angle: 0 };
            const sSim = sRes.score, eSim = eRes.score;

            let comb = 0, thisAi = false, angleLabel = '', angleDeg = 0;
            if (eSim > 0 && sSim > 0) {
                if (sSim >= 0.84) {
                    comb = Math.max(eSim, sSim);
                    angleLabel = sSim >= eSim ? sRes.label : eRes.label;
                    angleDeg = sSim >= eSim ? sRes.angle : eRes.angle;
                } else {
                    comb = eSim * 0.74 + sSim * 0.26;
                    angleLabel = eRes.label || sRes.label;
                    angleDeg = eRes.angle || sRes.angle;
                }
                thisAi = true;
            } else if (eSim > 0) {
                comb = eSim; thisAi = true; angleLabel = eRes.label; angleDeg = eRes.angle;
            } else {
                comb = sSim; angleLabel = sRes.label; angleDeg = sRes.angle;
            }

            if (comb > bestCombined) {
                bestCombined = comb; bestEmb = eSim; bestStruct = sSim;
                matchedImageUrl = url; matchedAngleLabel = angleLabel; matchedAngleDeg = angleDeg;
                usedAi = thisAi;
            }
        }

        let photoMatchPct = 0, isPhotoMatch = false;
        if (usedAi) {
            if (bestStruct >= 0.84 || bestEmb >= 0.79) {
                photoMatchPct = Math.min(99, Math.round(90 + (Math.max(bestEmb, bestStruct) - 0.79) * 45));
                isPhotoMatch = true;
            } else if (bestCombined >= 0.55) {
                photoMatchPct = Math.min(89, Math.round(68 + ((bestCombined - 0.55) / 0.24) * 21));
                isPhotoMatch = true;
            } else if (bestCombined >= 0.45) {
                photoMatchPct = Math.round(50 + ((bestCombined - 0.45) / 0.10) * 17);
                isPhotoMatch = true;
            }
        } else {
            if (bestStruct >= 0.83) {
                photoMatchPct = Math.min(99, Math.round(88 + (bestStruct - 0.83) * 65));
                isPhotoMatch = true;
            } else if (bestStruct >= 0.67) {
                photoMatchPct = Math.min(87, Math.round(62 + ((bestStruct - 0.67) / 0.16) * 25));
                isPhotoMatch = true;
            } else if (bestStruct >= 0.60) {
                photoMatchPct = Math.round(48 + ((bestStruct - 0.60) / 0.07) * 13);
                isPhotoMatch = true;
            }
        }
        return { bestCombined, bestEmb, bestStruct, photoMatchPct, isPhotoMatch, matchedImageUrl, matchedAngleLabel, matchedAngleDeg, usedAi };
    }

    function scoreProducts({ products, sigVariants, embVariants, barcodes, ocrText, manualText }) {
        const list = Array.isArray(products) ? products : [];
        const manualTokens = tokenize(manualText || '').filter((t) => !STOP_WORDS.has(t));
        const ocrTokens = tokenize(ocrText || '').filter((t) => !STOP_WORDS.has(t));
        const codeList = Array.isArray(barcodes) ? barcodes : [];

        return list.map((product) => {
            const title = String(product.title || '').toLowerCase();
            const brand = String(product.brand || '').toLowerCase();
            const subtitle = String(product.subtitle || '').toLowerCase();
            const category = String(product.category || '').toLowerCase();
            const desc = String(product.description || '').toLowerCase();
            const idLower = String(product.id || '').toLowerCase();
            const skuLower = String(product.sku || product.barcode || '').toLowerCase();
            const haystack = `${title} ${brand} ${subtitle} ${category} ${desc} ${idLower} ${skuLower}`;
            const titleTokens = new Set(tokenize(`${title} ${brand} ${subtitle} ${category}`));

            const vis = ((sigVariants && sigVariants.length) || (embVariants && embVariants.length))
                ? computeProductPhotoMatch(product, sigVariants, embVariants)
                : { bestCombined: 0, photoMatchPct: 0, isPhotoMatch: false, matchedImageUrl: product.image || '', matchedAngleLabel: '', matchedAngleDeg: 0, usedAi: false };

            let score = 0;
            let textScore = 0;
            let barcodeMatched = false;
            const reasons = [];

            if (vis.isPhotoMatch) {
                score += vis.photoMatchPct;
                const angTxt = vis.matchedAngleLabel ? ` (${vis.matchedAngleLabel})` : '';
                reasons.push(vis.usedAi ? `🤖 AI Photo ${vis.photoMatchPct}%${angTxt}` : `📸 Photo ${vis.photoMatchPct}%${angTxt}`);
            }

            for (const code of codeList) {
                const c = String(code || '').trim().toLowerCase();
                if (c.length >= 3 && (idLower === c || skuLower === c || haystack.includes(c))) {
                    score += 130;
                    barcodeMatched = true;
                    reasons.unshift('📊 Barcode Match');
                    break;
                }
            }

            const evalTokens = (tokens, isManual) => {
                let hits = 0;
                for (const tok of tokens) {
                    if (title.includes(tok) || (brand && brand === tok)) {
                        textScore += isManual ? 40 : (tok.length >= 4 ? 18 : 10);
                        hits++;
                    } else if (subtitle.includes(tok) || category.includes(tok)) {
                        textScore += isManual ? 18 : 5;
                        hits++;
                    } else if (isManual && desc.includes(tok)) {
                        textScore += 10;
                        hits++;
                    } else if (tok.length >= 4) {
                        for (const pt of titleTokens) {
                            if (pt.length >= 4 && Math.abs(pt.length - tok.length) <= 1 && levenshtein(tok, pt) <= 1) {
                                textScore += isManual ? 20 : 8;
                                hits++;
                                break;
                            }
                        }
                    }
                }
                return hits;
            };

            const manualHits = manualTokens.length ? evalTokens(manualTokens, true) : 0;
            const ocrHits = ocrTokens.length ? evalTokens(ocrTokens, false) : 0;

            if (manualTokens.length > 0) {
                if (manualHits === 0) return null;
                score += textScore;
                reasons.push('🔍 Search Match');
            } else if (ocrHits > 0) {
                score += Math.min(34, textScore);
                if (textScore >= 16) reasons.push('🔤 Label Match');
            }

            const keep = barcodeMatched || (manualTokens.length > 0 && manualHits > 0) || vis.isPhotoMatch || (textScore >= 24);
            if (!keep || score <= 0) return null;

            return {
                product,
                score,
                photoMatchPct: vis.photoMatchPct,
                bestCombined: vis.bestCombined,
                matchedImageUrl: vis.matchedImageUrl || product.image || '',
                matchedAngleLabel: vis.matchedAngleLabel || '',
                matchedAngleDeg: vis.matchedAngleDeg || 0,
                isPhotoMatch: vis.isPhotoMatch,
                barcodeMatched,
                usedAi: vis.usedAi,
                reasons
            };
        }).filter(Boolean).sort((a, b) => (b.photoMatchPct - a.photoMatchPct) * 0.6 + (b.score - a.score));
    }

    async function detectBarcodes(canvas) {
        if (typeof global.BarcodeDetector !== 'function') return [];
        try {
            const detector = new global.BarcodeDetector({
                formats: ['ean_13', 'ean_8', 'upc_a', 'upc_e', 'code_128', 'code_39', 'qr_code']
            });
            const detected = await detector.detect(canvas);
            return (detected || []).map((d) => d.rawValue).filter(Boolean);
        } catch (e) {
            return [];
        }
    }

    function loadTesseract() {
        if (global.Tesseract && typeof global.Tesseract.recognize === 'function') {
            return Promise.resolve(global.Tesseract);
        }
        if (tesseractPromise) return tesseractPromise;
        tesseractPromise = new Promise((resolve) => {
            const script = document.createElement('script');
            script.src = 'https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js';
            script.async = true;
            const timer = setTimeout(() => resolve(null), 5000);
            script.onload = () => { clearTimeout(timer); resolve(global.Tesseract || null); };
            script.onerror = () => { clearTimeout(timer); resolve(null); };
            document.head.appendChild(script);
        });
        return tesseractPromise;
    }

    async function runOcr(canvas) {
        try {
            const tess = await loadTesseract();
            if (!tess || typeof tess.recognize !== 'function') return '';
            const timeout = new Promise((r) => setTimeout(() => r(''), 6000));
            const work = tess.recognize(canvas, 'eng').then((res) => (res && res.data && res.data.text) ? res.data.text : '').catch(() => '');
            return await Promise.race([work, timeout]);
        } catch (e) {
            return '';
        }
    }

    // Reusable interactive Touch/Mouse Crop Controller
    function createCropController(ids) {
        let active = false;
        let bound = false;
        let dragState = null;
        let hintTimer = null;
        let rect = { x: 0.1, y: 0.1, w: 0.8, h: 0.8 };

        function getGeom() {
            const img = document.getElementById(ids.previewId);
            const box = document.getElementById(ids.viewfinderId);
            if (!img || !box || !img.naturalWidth || !img.naturalHeight) return null;
            const bw = box.clientWidth || 1;
            const bh = box.clientHeight || 1;
            const ir = img.naturalWidth / img.naturalHeight;
            const br = bw / bh;
            let rw = bw, rh = bh, ox = 0, oy = 0;
            if (ir > br) { rh = bw / ir; oy = (bh - rh) / 2; }
            else { rw = bh * ir; ox = (bw - rw) / 2; }
            return { ox, oy, rw, rh, bw, bh };
        }

        function updateDom() {
            const g = getGeom();
            if (!g) return;
            const lx = g.ox + rect.x * g.rw;
            const ty = g.oy + rect.y * g.rh;
            const cw = Math.max(24, rect.w * g.rw);
            const ch = Math.max(24, rect.h * g.rh);
            const rx = lx + cw, by = ty + ch;

            const boxEl = document.getElementById(ids.boxId);
            if (boxEl) {
                boxEl.style.left = `${lx}px`;
                boxEl.style.top = `${ty}px`;
                boxEl.style.width = `${cw}px`;
                boxEl.style.height = `${ch}px`;
            }
            const mt = document.getElementById(ids.maskTopId);
            const mb = document.getElementById(ids.maskBottomId);
            const ml = document.getElementById(ids.maskLeftId);
            const mr = document.getElementById(ids.maskRightId);
            if (mt) { mt.style.left = '0px'; mt.style.top = '0px'; mt.style.width = `${g.bw}px`; mt.style.height = `${Math.max(0, ty)}px`; }
            if (mb) { mb.style.left = '0px'; mb.style.top = `${by}px`; mb.style.width = `${g.bw}px`; mb.style.height = `${Math.max(0, g.bh - by)}px`; }
            if (ml) { ml.style.left = '0px'; ml.style.top = `${ty}px`; ml.style.width = `${Math.max(0, lx)}px`; ml.style.height = `${ch}px`; }
            if (mr) { mr.style.left = `${rx}px`; mr.style.top = `${ty}px`; mr.style.width = `${Math.max(0, g.bw - rx)}px`; mr.style.height = `${ch}px`; }
        }

        function bindPointers() {
            if (bound) return;
            const overlay = document.getElementById(ids.overlayId);
            if (!overlay) return;
            bound = true;
            const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
            const MIN = 0.16;

            overlay.addEventListener('pointerdown', (e) => {
                if (!active) return;
                const g = getGeom();
                if (!g) return;
                e.preventDefault();
                const br = document.getElementById(ids.viewfinderId).getBoundingClientRect();
                const px = (e.clientX - br.left - g.ox) / g.rw;
                const py = (e.clientY - br.top - g.oy) / g.rh;
                const el = e.target.closest('[data-crop-action]');
                dragState = {
                    id: e.pointerId,
                    action: el ? el.getAttribute('data-crop-action') : 'draw',
                    sx: px, sy: py, orig: { ...rect }, g
                };
                try { overlay.setPointerCapture(e.pointerId); } catch (err) {}
            });

            overlay.addEventListener('pointermove', (e) => {
                if (!dragState || e.pointerId !== dragState.id) return;
                e.preventDefault();
                const { action, sx, sy, orig, g } = dragState;
                const br = document.getElementById(ids.viewfinderId).getBoundingClientRect();
                const nx = clamp((e.clientX - br.left - g.ox) / g.rw, 0, 1);
                const ny = clamp((e.clientY - br.top - g.oy) / g.rh, 0, 1);
                const dx = nx - sx, dy = ny - sy;
                let r = { ...orig };
                if (action === 'move') {
                    r.x = clamp(orig.x + dx, 0, 1 - orig.w);
                    r.y = clamp(orig.y + dy, 0, 1 - orig.h);
                } else if (action === 'nw') {
                    const right = orig.x + orig.w, bottom = orig.y + orig.h;
                    r.x = clamp(orig.x + dx, 0, right - MIN);
                    r.y = clamp(orig.y + dy, 0, bottom - MIN);
                    r.w = right - r.x; r.h = bottom - r.y;
                } else if (action === 'ne') {
                    const bottom = orig.y + orig.h;
                    r.y = clamp(orig.y + dy, 0, bottom - MIN);
                    r.w = clamp(orig.w + dx, MIN, 1 - orig.x); r.h = bottom - r.y;
                } else if (action === 'sw') {
                    const right = orig.x + orig.w;
                    r.x = clamp(orig.x + dx, 0, right - MIN);
                    r.w = right - r.x; r.h = clamp(orig.h + dy, MIN, 1 - orig.y);
                } else if (action === 'se') {
                    r.w = clamp(orig.w + dx, MIN, 1 - orig.x);
                    r.h = clamp(orig.h + dy, MIN, 1 - orig.y);
                } else {
                    const x0 = clamp(Math.min(sx, nx), 0, 1), y0 = clamp(Math.min(sy, ny), 0, 1);
                    const x1 = clamp(Math.max(sx, nx), 0, 1), y1 = clamp(Math.max(sy, ny), 0, 1);
                    if (x1 - x0 >= 0.08 && y1 - y0 >= 0.08) {
                        r = { x: x0, y: y0, w: Math.max(MIN, x1 - x0), h: Math.max(MIN, y1 - y0) };
                        if (r.x + r.w > 1) r.x = 1 - r.w;
                        if (r.y + r.h > 1) r.y = 1 - r.h;
                    }
                }
                rect = r;
                updateDom();
            });

            const done = (e) => { if (dragState && e.pointerId === dragState.id) dragState = null; };
            overlay.addEventListener('pointerup', done);
            overlay.addEventListener('pointercancel', done);
        }

        function showFocusHint(focusRect) {
            const hint = document.getElementById(ids.focusHintId);
            if (!hint || !focusRect || active) return;
            const g = getGeom();
            if (!g) return;
            hint.style.left = `${g.ox + focusRect.x * g.rw}px`;
            hint.style.top = `${g.oy + focusRect.y * g.rh}px`;
            hint.style.width = `${Math.max(24, focusRect.w * g.rw)}px`;
            hint.style.height = `${Math.max(24, focusRect.h * g.rh)}px`;
            hint.classList.remove('hidden');
            clearTimeout(hintTimer);
            hintTimer = setTimeout(() => {
                const el = document.getElementById(ids.focusHintId);
                if (el) el.classList.add('hidden');
            }, 2200);
        }

        return {
            isActive: () => active,
            getRect: () => ({ ...rect }),
            setRect: (r) => {
                if (r) rect = { x: r.x, y: r.y, w: r.w, h: r.h };
                if (active) updateDom();
            },
            open: (initialRect) => {
                bindPointers();
                active = true;
                if (initialRect) rect = { x: initialRect.x, y: initialRect.y, w: initialRect.w, h: initialRect.h };
                const hint = document.getElementById(ids.focusHintId);
                if (hint) hint.classList.add('hidden');
                const ov = document.getElementById(ids.overlayId);
                const tb = document.getElementById(ids.toolbarId);
                if (ov) ov.classList.remove('hidden');
                if (tb) tb.classList.remove('hidden');
                requestAnimationFrame(updateDom);
                setTimeout(updateDom, 80);
            },
            close: () => {
                active = false;
                dragState = null;
                const ov = document.getElementById(ids.overlayId);
                const tb = document.getElementById(ids.toolbarId);
                if (ov) ov.classList.add('hidden');
                if (tb) tb.classList.add('hidden');
            },
            refresh: updateDom,
            showFocusHint
        };
    }

    global.RKPhotoMatch = {
        STOP_WORDS,
        escapeHtml,
        getProductPhotos,
        ensureMobileNetLoaded,
        prewarmIndex,
        detectAutoFocusRect,
        cropCanvasByNormRect,
        createTransformedCanvas,
        createTransformedSquareCanvas,
        captureWysiwygVideoCanvas,
        buildQuerySigVariants,
        computeQueryEmbVariants,
        scoreProducts,
        detectBarcodes,
        runOcr,
        tokenize,
        createCropController,
        hasAiModel: () => Boolean(mobileNetModel)
    };
})(window);
