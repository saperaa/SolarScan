import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

export type WaferRenderMode = 'relief' | 'flat' | 'wireframe';

export interface Wafer3DProps {
  imageSrc: string;
  imageShape: [number, number];
  boxes: [number, number, number, number][];
  groundTruthBoxes?: [number, number, number, number][] | null;
  selectedBoxIndex?: number | null;
  mode?: WaferRenderMode;
  reliefDepth?: number;
  scanTrigger?: number;
  probeRowNorm?: number | null;
  reducedMotion?: boolean;
  heroLayout?: boolean;
  onScanUpdate?: (progress: number) => void;
  className?: string;
}

const WAFER_SIZE = 2.65;

const VERTEX_SHADER = /* glsl */ `
  uniform sampler2D uMap;
  uniform float uRelief;
  varying vec2 vUv;
  varying float vLuma;
  varying vec3 vWorldPos;

  void main() {
    vUv = uv;
    float luma = texture2D(uMap, uv).r;
    vLuma = luma;

    // Gentle edge bevel so the wafer reads as a machined silicon die
    vec2 edgeDist = min(uv, 1.0 - uv);
    float edgeMask = smoothstep(0.0, 0.025, min(edgeDist.x, edgeDist.y));

    vec3 displaced = position;
    displaced.z += (luma - 0.42) * uRelief * edgeMask;

    vec4 worldPosition = modelMatrix * vec4(displaced, 1.0);
    vWorldPos = worldPosition.xyz;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uMap;
  uniform float uRelief;
  uniform float uScanV;
  uniform float uScanning;
  uniform float uProbeV;
  uniform float uShowProbe;
  uniform float uWireBlend;
  varying vec2 vUv;
  varying float vLuma;
  varying vec3 vWorldPos;

  void main() {
    // Compute finite-difference surface normal from the real EL grayscale heightmap
    float eps = 1.0 / 384.0;
    float hL = texture2D(uMap, vUv - vec2(eps, 0.0)).r;
    float hR = texture2D(uMap, vUv + vec2(eps, 0.0)).r;
    float hD = texture2D(uMap, vUv - vec2(0.0, eps)).r;
    float hU = texture2D(uMap, vUv + vec2(0.0, eps)).r;

    float slopeScale = 0.8 + uRelief * 14.0;
    vec3 normal = normalize(vec3((hL - hR) * slopeScale, (hD - hU) * slopeScale, 1.0));

    // Studio key light + cool NIR rim light
    vec3 keyDir = normalize(vec3(-0.55, 0.65, 0.82));
    vec3 rimDir = normalize(vec3(0.7, -0.45, 0.55));
    vec3 viewDir = normalize(cameraPosition - vWorldPos);

    float diffKey = max(dot(normal, keyDir), 0.0);
    float diffRim = max(dot(normal, rimDir), 0.0);

    vec3 halfKey = normalize(keyDir + viewDir);
    float spec = pow(max(dot(normal, halfKey), 0.0), 42.0);
    float fresnel = pow(1.0 - max(dot(normal, viewDir), 0.0), 3.2);

    // Real crystalline near-infrared silicon palette (silver-slate plateaus + deep obsidian crack canyons)
    float enhanced = smoothstep(0.03, 0.94, vLuma);
    vec3 darkCrack = vec3(0.025, 0.035, 0.055);
    vec3 brightSilicon = vec3(0.84, 0.89, 0.95);
    vec3 baseCol = mix(darkCrack, brightSilicon, enhanced);

    // Subtle metallic shading along carved crack walls
    vec3 lit = baseCol * (0.58 + 0.52 * diffKey)
      + vec3(0.28, 0.52, 0.95) * diffRim * 0.14
      + vec3(0.85, 0.93, 1.0) * spec * (0.28 + uRelief * 0.7)
      + vec3(0.35, 0.62, 1.0) * fresnel * 0.28;

    // Carved crack valley tinting when in 3D relief mode
    float valley = smoothstep(0.32, 0.08, vLuma) * clamp(uRelief * 3.8, 0.0, 1.0);
    lit = mix(lit, vec3(0.015, 0.04, 0.09), valley * 0.55);

    // Subtle topographic contour lines in wireframe/terrain mode
    if (uWireBlend > 0.01) {
      float contours = abs(fract(vLuma * 14.0) - 0.5);
      float line = 1.0 - smoothstep(0.0, 0.06, contours);
      vec3 topoCol = mix(vec3(0.03, 0.06, 0.12), vec3(0.24, 0.68, 1.0), line * 0.85 + vLuma * 0.35);
      lit = mix(lit, topoCol, uWireBlend);
    }

    // Sweeping incandescent amber laser beam + phosphor afterglow trail
    // vUv.y = 1.0 is top of image, 0.0 is bottom; scan sweeps from top (1.0) down to 0.0
    float beamV = 1.0 - uScanV;
    if (uScanning > 0.5) {
      // Dim unscanned region slightly below beam
      if (vUv.y < beamV) {
        lit *= 0.62;
      }
      // Afterglow trail above beam
      float trailDist = vUv.y - beamV;
      if (trailDist > 0.0 && trailDist < 0.24) {
        float trail = pow(1.0 - trailDist / 0.24, 2.6);
        lit += vec3(1.0, 0.62, 0.08) * trail * 0.48;
      }
      // White-hot razor laser line
      float core = exp(-abs(vUv.y - beamV) * 190.0);
      lit += vec3(1.0, 0.9, 0.7) * core * 1.45;
    }

    // Interactive horizontal cyan row probe line
    if (uShowProbe > 0.5) {
      float probeY = 1.0 - uProbeV;
      float pCore = exp(-abs(vUv.y - probeY) * 260.0);
      lit += vec3(0.22, 0.74, 0.98) * pCore * 1.15;
    }

    // Soft outer die border frame
    vec2 border = min(vUv, 1.0 - vUv);
    float frameEdge = 1.0 - smoothstep(0.0, 0.004, min(border.x, border.y));
    lit = mix(lit, vec3(0.42, 0.52, 0.68), frameEdge * 0.55);

    gl_FragColor = vec4(lit, 1.0);
  }
`;

function buildBoxGeometry(
  boxes: [number, number, number, number][],
  imgW: number,
  imgH: number,
  zPlane: number,
  maxVisibleNormY: number,
  selectedBoxIndex: number | null,
): { normal: THREE.BufferGeometry; featured: THREE.BufferGeometry } {
  const normalPts: number[] = [];
  const featuredPts: number[] = [];

  const interiorRanked = boxes
    .map((box, index) => {
      const bw = box[2] - box[0] + 1;
      const bh = box[3] - box[1] + 1;
      const isFull = bw > imgW * 0.9 && bh > imgH * 0.9;
      return { index, area: bw * bh, isFull };
    })
    .filter((r) => !r.isFull)
    .sort((a, b) => b.area - a.area)
    .slice(0, 8);
  const featuredSet = new Set(interiorRanked.map((r) => r.index));

  const toWorldX = (px: number) => (px / Math.max(1, imgW - 1) - 0.5) * WAFER_SIZE;
  const toWorldY = (py: number) => (0.5 - py / Math.max(1, imgH - 1)) * WAFER_SIZE;

  const pushSeg = (arr: number[], x1: number, y1: number, z1: number, x2: number, y2: number, z2: number) => {
    arr.push(x1, y1, z1, x2, y2, z2);
  };

  boxes.forEach((box, idx) => {
    const [bx0, by0, bx1, by1] = box;
    const bw = bx1 - bx0 + 1;
    const bh = by1 - by0 + 1;
    if (bw > imgW * 0.9 && bh > imgH * 0.9 && selectedBoxIndex !== idx) return;

    const midNormY = (by0 + by1) / 2 / Math.max(1, imgH);
    if (midNormY > maxVisibleNormY) return;

    const x0 = toWorldX(bx0);
    const x1 = toWorldX(bx1);
    const y0 = toWorldY(by0);
    const y1 = toWorldY(by1);

    const isSelected = selectedBoxIndex === idx;
    const isFeatured = isSelected || featuredSet.has(idx);
    const target = isFeatured ? featuredPts : normalPts;
    const z = isSelected ? zPlane + 0.045 : isFeatured ? zPlane + 0.02 : zPlane;

    // Perimeter rectangle
    pushSeg(target, x0, y0, z, x1, y0, z);
    pushSeg(target, x1, y0, z, x1, y1, z);
    pushSeg(target, x1, y1, z, x0, y1, z);
    pushSeg(target, x0, y1, z, x0, y0, z);

    // Subtle vertical drop pins down to wafer plane for featured defects
    if (isFeatured) {
      const zBase = zPlane - 0.055;
      pushSeg(featuredPts, x0, y0, z, x0, y0, zBase);
      pushSeg(featuredPts, x1, y0, z, x1, y0, zBase);
      pushSeg(featuredPts, x0, y1, z, x0, y1, zBase);
      pushSeg(featuredPts, x1, y1, z, x1, y1, zBase);
    }
  });

  const normalGeo = new THREE.BufferGeometry();
  normalGeo.setAttribute('position', new THREE.Float32BufferAttribute(normalPts, 3));

  const featuredGeo = new THREE.BufferGeometry();
  featuredGeo.setAttribute('position', new THREE.Float32BufferAttribute(featuredPts, 3));

  return { normal: normalGeo, featured: featuredGeo };
}

export function Wafer3D({
  imageSrc,
  imageShape,
  boxes,
  groundTruthBoxes = null,
  selectedBoxIndex = null,
  mode = 'relief',
  reliefDepth = 0.24,
  scanTrigger = 0,
  probeRowNorm = null,
  reducedMotion = false,
  heroLayout = false,
  onScanUpdate,
  className = '',
}: Wafer3DProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [webglReady, setWebglReady] = useState(false);
  const [webglFailed, setWebglFailed] = useState(false);

  // Store latest mutable props in refs so the 60 FPS animation loop never tears down WebGL
  const stateRef = useRef({
    mode,
    reliefDepth,
    boxes,
    groundTruthBoxes,
    selectedBoxIndex,
    imageShape,
    probeRowNorm,
    reducedMotion,
    heroLayout,
    onScanUpdate,
  });
  stateRef.current = {
    mode,
    reliefDepth,
    boxes,
    groundTruthBoxes,
    selectedBoxIndex,
    imageShape,
    probeRowNorm,
    reducedMotion,
    heroLayout,
    onScanUpdate,
  };

  const scanClockRef = useRef<{ start: number; active: boolean; progress: number }>({
    start: performance.now(),
    active: !reducedMotion,
    progress: reducedMotion ? 1 : 0,
  });

  const rebuildBoxesFnRef = useRef<((progress: number) => void) | null>(null);
  const loadTextureFnRef = useRef<((src: string) => void) | null>(null);

  // Trigger scan sweep when scanTrigger increments
  useEffect(() => {
    if (reducedMotion) {
      scanClockRef.current = { start: performance.now(), active: false, progress: 1 };
      rebuildBoxesFnRef.current?.(1);
      onScanUpdate?.(1);
      return;
    }
    scanClockRef.current = { start: performance.now(), active: true, progress: 0 };
  }, [scanTrigger, reducedMotion, onScanUpdate]);

  // Swap texture smoothly when imageSrc changes
  useEffect(() => {
    loadTextureFnRef.current?.(imageSrc);
  }, [imageSrc]);

  // Rebuild 3D bounding boxes whenever boxes / selection / mode changes
  useEffect(() => {
    rebuildBoxesFnRef.current?.(scanClockRef.current.progress);
  }, [boxes, groundTruthBoxes, selectedBoxIndex, mode, reliefDepth, imageShape]);

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglFailed(true);
      return;
    }

    THREE.ColorManagement.enabled = true;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);

    const w0 = container.clientWidth || 800;
    const h0 = container.clientHeight || 600;
    renderer.setSize(w0, h0, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, w0 / Math.max(1, h0), 0.1, 40);

    const waferGroup = new THREE.Group();
    waferGroup.rotation.set(-0.36, 0.24, 0.02);
    scene.add(waferGroup);

    const applyResponsiveFraming = (w: number, h: number) => {
      camera.aspect = w / Math.max(1, h);
      if (stateRef.current.heroLayout) {
        if (w < 768) {
          camera.position.set(0, 0.05, 6.85);
          waferGroup.position.set(0, 0.72, 0);
        } else if (w < 1120) {
          camera.position.set(0, 0.1, 5.75);
          waferGroup.position.set(0.32, 0.3, 0);
        } else {
          camera.position.set(0, 0.12, 5.45);
          waferGroup.position.set(0.66, 0.24, 0);
        }
      } else {
        camera.position.set(0, 0.1, w < 640 ? 6.1 : 4.85);
        waferGroup.position.set(0, 0.04, 0);
      }
      camera.updateProjectionMatrix();
    };
    applyResponsiveFraming(w0, h0);

    // Placeholder 1x1 dark texture until real EL image resolves
    const fallbackTex = new THREE.DataTexture(new Uint8Array([24, 28, 36, 255]), 1, 1);
    fallbackTex.needsUpdate = true;

    const uniforms = {
      uMap: { value: fallbackTex as THREE.Texture },
      uRelief: { value: stateRef.current.mode === 'flat' ? 0.0 : stateRef.current.reliefDepth },
      uScanV: { value: stateRef.current.reducedMotion ? 1.0 : 0.0 },
      uScanning: { value: stateRef.current.reducedMotion ? 0.0 : 1.0 },
      uProbeV: { value: 0.5 },
      uShowProbe: { value: 0.0 },
      uWireBlend: { value: stateRef.current.mode === 'wireframe' ? 1.0 : 0.0 },
    };

    const waferGeo = new THREE.PlaneGeometry(WAFER_SIZE, WAFER_SIZE, 144, 144);
    const waferMat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      wireframe: false,
    });
    const waferMesh = new THREE.Mesh(waferGeo, waferMat);
    waferGroup.add(waferMesh);

    // Physical anodized silicon backing slab for real 3D edge thickness
    const slabGeo = new THREE.BoxGeometry(WAFER_SIZE + 0.05, WAFER_SIZE + 0.05, 0.075);
    const slabMat = new THREE.MeshBasicMaterial({ color: 0x0b0f16 });
    const slabMesh = new THREE.Mesh(slabGeo, slabMat);
    slabMesh.position.z = -0.055;
    waferGroup.add(slabMesh);

    const rimGeo = new THREE.EdgesGeometry(slabGeo);
    const rimMat = new THREE.LineBasicMaterial({
      color: 0x5c7394,
      transparent: true,
      opacity: 0.45,
    });
    const rimLines = new THREE.LineSegments(rimGeo, rimMat);
    rimLines.position.z = -0.055;
    waferGroup.add(rimLines);

    // Subtle calibration floor grid beneath wafer
    const gridHelper = new THREE.GridHelper(6.5, 26, 0x1b283a, 0x0e1520);
    gridHelper.position.set(0, -1.72, -0.4);
    gridHelper.rotation.x = 0.04;
    scene.add(gridHelper);

    // 3D floating bounding-box wire overlays (normal + featured + optional GT)
    const normalBoxMat = new THREE.LineBasicMaterial({
      color: 0xf5a623,
      transparent: true,
      opacity: 0.55,
    });
    const featuredBoxMat = new THREE.LineBasicMaterial({
      color: 0xffd480,
      transparent: true,
      opacity: 0.96,
    });
    const gtBoxMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.9,
    });

    let normalLines = new THREE.LineSegments(new THREE.BufferGeometry(), normalBoxMat);
    let featuredLines = new THREE.LineSegments(new THREE.BufferGeometry(), featuredBoxMat);
    let gtLines = new THREE.LineSegments(new THREE.BufferGeometry(), gtBoxMat);
    waferGroup.add(normalLines, featuredLines, gtLines);

    // Subtle 3D photon dust field using single BufferGeometry + Points
    const PARTICLE_COUNT = 220;
    const pPositions = new Float32Array(PARTICLE_COUNT * 3);
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      pPositions[i * 3] = (Math.random() - 0.5) * 7.5;
      pPositions[i * 3 + 1] = (Math.random() - 0.5) * 5.0;
      pPositions[i * 3 + 2] = (Math.random() - 0.5) * 3.8 - 0.8;
    }
    const particleGeo = new THREE.BufferGeometry();
    particleGeo.setAttribute('position', new THREE.BufferAttribute(pPositions, 3));
    const particleMat = new THREE.PointsMaterial({
      color: 0x8eb8f0,
      size: 0.022,
      transparent: true,
      opacity: 0.45,
      sizeAttenuation: true,
    });
    const particles = new THREE.Points(particleGeo, particleMat);
    scene.add(particles);

    const rebuildBoxes = (progress: number) => {
      const st = stateRef.current;
      const [imgH, imgW] = st.imageShape;
      const effRelief = st.mode === 'flat' ? 0.0 : st.reliefDepth;
      const zPlane = 0.045 + effRelief * 0.48;

      const built = buildBoxGeometry(
        st.boxes,
        imgW,
        imgH,
        zPlane,
        progress >= 0.98 ? 1.05 : progress,
        st.selectedBoxIndex ?? null,
      );
      normalLines.geometry.dispose();
      normalLines.geometry = built.normal;
      featuredLines.geometry.dispose();
      featuredLines.geometry = built.featured;

      if (st.groundTruthBoxes && st.groundTruthBoxes.length > 0) {
        const gtBuilt = buildBoxGeometry(
          st.groundTruthBoxes,
          imgW,
          imgH,
          zPlane + 0.03,
          1.05,
          null,
        );
        gtLines.geometry.dispose();
        gtLines.geometry = gtBuilt.featured;
        gtBuilt.normal.dispose();
      } else {
        gtLines.geometry.dispose();
        gtLines.geometry = new THREE.BufferGeometry();
      }
    };
    rebuildBoxesFnRef.current = rebuildBoxes;

    // Load texture with full disposal of prior texture
    let activeTexture: THREE.Texture | null = null;
    const texLoader = new THREE.TextureLoader();
    texLoader.setCrossOrigin('anonymous');

    const loadTexture = (src: string) => {
      texLoader.load(
        src,
        (tex) => {
          tex.minFilter = THREE.LinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.generateMipmaps = false;
          tex.colorSpace = THREE.NoColorSpace;
          tex.needsUpdate = true;
          if (activeTexture) activeTexture.dispose();
          activeTexture = tex;
          uniforms.uMap.value = tex;
          setWebglReady(true);
        },
        undefined,
        () => {
          setWebglFailed(true);
        },
      );
    };
    loadTextureFnRef.current = loadTexture;
    loadTexture(imageSrc);
    rebuildBoxes(scanClockRef.current.progress);

    // Smooth pointer orbit + drag interaction (works for mouse and touch)
    let isDragging = false;
    let lastX = 0;
    let lastY = 0;
    let targetRotX = -0.34;
    let targetRotY = 0.24;
    let hoverX = 0;
    let hoverY = 0;

    const onPointerDown = (e: PointerEvent) => {
      isDragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      renderer.domElement.setPointerCapture(e.pointerId);
    };
    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      hoverX = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2;
      hoverY = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2;
      if (!isDragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      targetRotY = Math.max(-1.15, Math.min(1.15, targetRotY + dx * 0.007));
      targetRotX = Math.max(-1.05, Math.min(0.65, targetRotX + dy * 0.007));
    };
    const onPointerUp = (e: PointerEvent) => {
      isDragging = false;
      try {
        renderer.domElement.releasePointerCapture(e.pointerId);
      } catch {
        // ignore if not captured
      }
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointercancel', onPointerUp);

    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.max(1, Math.round(entry.contentRect.width));
      const h = Math.max(1, Math.round(entry.contentRect.height));
      applyResponsiveFraming(w, h);
      renderer.setSize(w, h, false);
    });
    ro.observe(container);

    let rafId = 0;
    let lastBoxProgress = -1;
    const SCAN_MS = 1850;
    const t0 = performance.now();

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      const st = stateRef.current;

      // Smoothly interpolate relief depth and wireframe blend
      const desiredRelief = st.mode === 'flat' ? 0.0 : st.reliefDepth;
      const desiredWire = st.mode === 'wireframe' ? 1.0 : 0.0;
      uniforms.uRelief.value += (desiredRelief - uniforms.uRelief.value) * 0.1;
      uniforms.uWireBlend.value += (desiredWire - uniforms.uWireBlend.value) * 0.12;
      waferMat.wireframe = st.mode === 'wireframe';

      // Probe line uniform
      if (st.probeRowNorm != null) {
        uniforms.uShowProbe.value = 1.0;
        uniforms.uProbeV.value = st.probeRowNorm;
      } else {
        uniforms.uShowProbe.value = 0.0;
      }

      // Laser scan sweep
      if (scanClockRef.current.active && !st.reducedMotion) {
        const linear = Math.min(1, (now - scanClockRef.current.start) / SCAN_MS);
        const eased = 1 - Math.pow(1 - linear, 2.2);
        scanClockRef.current.progress = eased;
        uniforms.uScanV.value = eased;
        uniforms.uScanning.value = linear < 1 ? 1.0 : 0.0;
        if (Math.abs(eased - lastBoxProgress) > 0.025 || linear >= 1) {
          lastBoxProgress = eased;
          rebuildBoxes(eased);
          st.onScanUpdate?.(eased);
        }
        if (linear >= 1) {
          scanClockRef.current.active = false;
        }
      } else {
        uniforms.uScanning.value = 0.0;
        uniforms.uScanV.value = 1.0;
      }

      // Smooth damped camera/wafer attitude
      const elapsed = (now - t0) * 0.001;
      const flatLock = st.mode === 'flat' && !isDragging;
      const goalX = flatLock
        ? 0
        : targetRotX + (st.reducedMotion ? 0 : Math.sin(elapsed * 0.55) * 0.035) + hoverY * 0.06;
      const goalY = flatLock
        ? 0
        : targetRotY + (st.reducedMotion ? 0 : Math.cos(elapsed * 0.42) * 0.055) + hoverX * 0.09;

      waferGroup.rotation.x += (goalX - waferGroup.rotation.x) * 0.08;
      waferGroup.rotation.y += (goalY - waferGroup.rotation.y) * 0.08;

      if (!st.reducedMotion) {
        particles.rotation.y = elapsed * 0.025;
      }

      renderer.render(scene, camera);
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointercancel', onPointerUp);

      rebuildBoxesFnRef.current = null;
      loadTextureFnRef.current = null;

      // Explicit GPU disposal per Three.js best practices
      scene.remove(waferGroup, particles, gridHelper);
      waferGeo.dispose();
      waferMat.dispose();
      slabGeo.dispose();
      slabMat.dispose();
      rimGeo.dispose();
      rimMat.dispose();
      normalLines.geometry.dispose();
      featuredLines.geometry.dispose();
      gtLines.geometry.dispose();
      normalBoxMat.dispose();
      featuredBoxMat.dispose();
      gtBoxMat.dispose();
      particleGeo.dispose();
      particleMat.dispose();
      gridHelper.geometry.dispose();
      if (Array.isArray(gridHelper.material)) {
        gridHelper.material.forEach((m) => m.dispose());
      } else {
        gridHelper.material.dispose();
      }
      fallbackTex.dispose();
      if (activeTexture) activeTexture.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div
      ref={hostRef}
      className={`wafer3d-host ${className}`}
      role="img"
      aria-label="Interactive 3D height-mapped electroluminescence solar silicon wafer with detected defect boxes. Drag to rotate."
    >
      {/* Instant zero-CLS poster image underneath while WebGL boots (or if WebGL unavailable) */}
      {(!webglReady || webglFailed) && (
        <div className="wafer3d-fallback">
          <img
            src={imageSrc}
            alt="Electroluminescence solar cell specimen"
            width={776}
            height={775}
            fetchPriority="high"
            className="wafer3d-fallback-img"
          />
        </div>
      )}
    </div>
  );
}
