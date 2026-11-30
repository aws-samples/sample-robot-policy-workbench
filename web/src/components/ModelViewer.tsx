// 3D preview of a package's USD stage: the GLB the publish step derives from it (contracts/.../usd_preview.py).
// Flat colours, no textures: the GLB has positions + indices only, so materials shade flat. Loaded lazily (three.js
// is large), and only when a detail page asks for it.
import { Component, Suspense, useMemo, type CSSProperties, type ReactNode } from "react";
import { Canvas } from "@react-three/fiber";
import { Bounds, Html, OrbitControls, useGLTF } from "@react-three/drei";
import * as THREE from "three";

function Model({ url }: { url: string }) {
  const { scene } = useGLTF(url);
  const object = useMemo(() => {
    const root = scene.clone(true);
    root.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        const std = m as THREE.MeshStandardMaterial;
        std.flatShading = true;          // no normals in the GLB: shade per face
        std.side = THREE.DoubleSide;     // USD meshes are often single-sided or flipped
        std.needsUpdate = true;
      }
    });
    return root;
  }, [scene]);
  return <primitive object={object} />;
}

const msg: CSSProperties = { color: "#414d5c", fontSize: 14, padding: 16 };

class LoadError extends Component<{ children: ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(e: unknown) {
    return { error: e instanceof Error ? e.message : String(e) };
  }
  render() {
    if (this.state.error) return <div style={msg} role="alert">Could not load the 3D preview: {this.state.error}</div>;
    return this.props.children;
  }
}

export default function ModelViewer({ url, label, height = 460 }: { url: string; label: string; height?: number }) {
  return (
    <div style={{ height, position: "relative", border: "1px solid #d1d5db", borderRadius: 8, overflow: "hidden" }}
      role="img" aria-label={label}>
      <LoadError>
        <Canvas camera={{ position: [3, 2.5, 3], fov: 40, near: 0.01, far: 500 }} dpr={[1, 2]}>
          <color attach="background" args={["#f2f3f3"]} />
          <hemisphereLight args={["#ffffff", "#8a8f99", 1.1]} />
          <directionalLight position={[5, 10, 6]} intensity={1.6} />
          <directionalLight position={[-6, 4, -5]} intensity={0.5} />
          <Suspense fallback={<Html center><span style={{ ...msg, whiteSpace: "nowrap" }}>Loading 3D preview…</span></Html>}>
            <Bounds fit clip observe margin={1.15}>
              <Model url={url} />
            </Bounds>
          </Suspense>
          <OrbitControls makeDefault enableDamping />
        </Canvas>
      </LoadError>
      <div aria-hidden="true" style={{ position: "absolute", bottom: 8, left: 12, fontSize: 12, color: "#5f6b7a" }}>Drag to rotate · right-drag to pan · scroll to zoom</div>
    </div>
  );
}
