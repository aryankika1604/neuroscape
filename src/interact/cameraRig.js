// Camera control: orbit (OrbitControls), free flight (hand-written), animated travel
// between concepts, and a follow mode used when riding a fusion path.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { easeInOut } from '../core/state.js';

const HOME = { position: new THREE.Vector3(0, 45, 270), target: new THREE.Vector3(0, 0, 0) };
const BASE_FOV = 55;

const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), v3 = new THREE.Vector3();
const m = new THREE.Matrix4(), UP = new THREE.Vector3(0, 1, 0);

export class CameraRig {
  constructor(camera, canvas, onFovChange = () => {}) {
    this.camera = camera;
    this.canvas = canvas;
    this.onFovChange = onFovChange;

    this.controls = new OrbitControls(camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.6;
    this.controls.zoomSpeed = 0.9;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 1400;
    this.controls.target.copy(HOME.target);

    this.baseFov = BASE_FOV;      // field of view at rest; a view may ask for a longer lens (see lab/towerView.js)
    this.mode = 'orbit';          // orbit | fly
    this.travel = null;
    this.follow = null;           // { position: Vector3, lookAt: Vector3 } set every frame by the fusion ride
    this.autoRotate = false;
    this.onModeChange = () => {};

    // ---- fly state
    this.keys = new Set();
    this.velocity = new THREE.Vector3();
    this.euler = new THREE.Euler(0, 0, 0, 'YXZ');
    this.looking = false;

    window.addEventListener('keydown', (e) => {
      if (e.target.matches?.('input, textarea')) return;
      this.keys.add(e.code);
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.code));
    window.addEventListener('blur', () => this.keys.clear());
    canvas.addEventListener('pointerdown', (e) => { if (this.mode === 'fly' && e.button === 0) { this.looking = true; canvas.setPointerCapture(e.pointerId); } });
    canvas.addEventListener('pointerup', () => { this.looking = false; });
    canvas.addEventListener('pointermove', (e) => {
      if (this.mode !== 'fly' || !this.looking || this.travel) return;
      this.euler.setFromQuaternion(this.camera.quaternion);
      this.euler.y -= e.movementX * 0.0028;
      this.euler.x = THREE.MathUtils.clamp(this.euler.x - e.movementY * 0.0028, -1.5, 1.5);
      this.camera.quaternion.setFromEuler(this.euler);
    });
    canvas.addEventListener('wheel', (e) => {
      if (this.mode !== 'fly') return;
      e.preventDefault();
      this.camera.getWorldDirection(v1);
      this.velocity.addScaledVector(v1, -e.deltaY * 0.25);
    }, { passive: false });
  }

  get busy() { return this.travel !== null || this.follow !== null; }

  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    if (mode === 'fly') {
      this.controls.enabled = false;
      this.velocity.set(0, 0, 0);
    } else {
      // hand control back to OrbitControls, pivoting around a point in front of the camera
      this.camera.getWorldDirection(v1);
      this.controls.target.copy(this.camera.position).addScaledVector(v1, 60);
      this.controls.enabled = true;
    }
    this.onModeChange(mode);
  }

  /**
   * Fly the camera so that `target` is centred at `distance`.
   * Position follows a gently curved path; orientation is a quaternion slerp from the
   * current view to the final look-at; the field of view widens mid-flight for a
   * sense of speed.
   */
  travelTo(target, distance = 26, duration = 2.2) {
    const cam = this.camera;
    const from = cam.position.clone();
    // approach along the current viewing direction so the scene does not spin around
    const back = v1.copy(from).sub(target);
    if (back.lengthSq() < 1e-6) back.set(0, 0, 1);
    back.normalize();
    const to = target.clone().addScaledVector(back, distance).add(v2.set(0, distance * 0.18, 0));

    const mid = from.clone().add(to).multiplyScalar(0.5);
    const side = v3.crossVectors(back, UP).normalize();
    mid.addScaledVector(side, from.distanceTo(to) * 0.12).add(v2.set(0, from.distanceTo(to) * 0.06, 0));

    const q0 = cam.quaternion.clone();
    const q1 = new THREE.Quaternion().setFromRotationMatrix(m.lookAt(to, target, UP));
    const len = from.distanceTo(to);
    const dur = THREE.MathUtils.clamp(duration * (0.6 + len / 500), 0.9, 3.4);

    return new Promise((resolve) => {
      this.travel?.resolve();
      this.controls.enabled = false;
      this.travel = { from, mid, to, q0, q1, target: target.clone(), t: 0, dur, resolve, kick: Math.min(22, len * 0.08), fov0: cam.fov };
    });
  }

  reset() {
    this.setMode('orbit');
    return this.travelToPose(HOME.position, HOME.target);
  }

  /** Travel to an explicit camera position looking at `target`. `kick` is the mid-flight widening of the field of view, in degrees. */
  travelToPose(position, target, duration = 2.0, kick = 8) {
    const cam = this.camera;
    const from = cam.position.clone();
    const to = position.clone();
    const mid = from.clone().add(to).multiplyScalar(0.5);
    const q0 = cam.quaternion.clone();
    const q1 = new THREE.Quaternion().setFromRotationMatrix(m.lookAt(to, target, UP));
    return new Promise((resolve) => {
      this.travel?.resolve();
      this.controls.enabled = false;
      this.travel = { from, mid, to, q0, q1, target: target.clone(), t: 0, dur: duration, resolve, kick, fov0: cam.fov };
    });
  }

  /** Smoothly chase a moving pose (the object is read every frame, so the caller can mutate it). */
  setFollow(pose) {
    this.cancelTravel();
    this.follow = pose;
    this.controls.enabled = false;
  }

  clearFollow() {
    if (!this.follow) return;
    this.follow = null;
    this.controls.enabled = this.mode === 'orbit';
  }

  cancelTravel() {
    if (!this.travel) return;
    const tr = this.travel;
    this.travel = null;
    this._setFov(this.baseFov);
    this.controls.target.copy(tr.target);
    this.controls.enabled = this.mode === 'orbit';
    tr.resolve();
  }

  _setFov(fov) {
    if (Math.abs(this.camera.fov - fov) < 1e-3) return;
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
    this.onFovChange();
  }

  update(dt) {
    const cam = this.camera;

    if (this.travel) {
      const tr = this.travel;
      tr.t = Math.min(1, tr.t + dt / tr.dur);
      const e = easeInOut(tr.t), k = 1 - e;
      // quadratic Bezier for position
      cam.position.set(
        k * k * tr.from.x + 2 * k * e * tr.mid.x + e * e * tr.to.x,
        k * k * tr.from.y + 2 * k * e * tr.mid.y + e * e * tr.to.y,
        k * k * tr.from.z + 2 * k * e * tr.mid.z + e * e * tr.to.z,
      );
      cam.quaternion.slerpQuaternions(tr.q0, tr.q1, easeInOut(Math.min(1, tr.t * 1.25)));
      this._setFov(tr.fov0 + (this.baseFov - tr.fov0) * e + tr.kick * Math.sin(Math.PI * tr.t));
      if (tr.t >= 1) this.cancelTravel();
      return;
    }

    if (this.follow) {
      const s = 1 - Math.exp(-dt * 3.5);
      cam.position.lerp(this.follow.position, s);
      m.lookAt(cam.position, this.follow.lookAt, UP);
      cam.quaternion.slerp(v_q.setFromRotationMatrix(m), s);
      this.controls.target.copy(this.follow.lookAt);
      return;
    }

    if (this.mode === 'fly') {
      const k = this.keys;
      const boost = k.has('ShiftLeft') || k.has('ShiftRight') ? 3.2 : 1;
      const accel = 190 * boost;
      v1.set(0, 0, 0);
      if (k.has('KeyW') || k.has('ArrowUp')) v1.z -= 1;
      if (k.has('KeyS') || k.has('ArrowDown')) v1.z += 1;
      if (k.has('KeyA') || k.has('ArrowLeft')) v1.x -= 1;
      if (k.has('KeyD') || k.has('ArrowRight')) v1.x += 1;
      if (k.has('KeyE') || k.has('Space')) v1.y += 1;
      if (k.has('KeyQ')) v1.y -= 1;
      if (v1.lengthSq() > 0) {
        v1.normalize().applyQuaternion(cam.quaternion);       // camera space -> world space
        this.velocity.addScaledVector(v1, accel * dt);
      }
      this.velocity.multiplyScalar(Math.exp(-dt * 2.6));        // drag
      cam.position.addScaledVector(this.velocity, dt);
      return;
    }

    this.controls.autoRotate = this.autoRotate;
    this.controls.autoRotateSpeed = 0.35;
    this.controls.update();
  }
}

const v_q = new THREE.Quaternion();
