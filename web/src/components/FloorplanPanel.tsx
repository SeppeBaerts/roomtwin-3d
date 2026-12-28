import { useEffect, useRef, useState, type MouseEvent } from 'react';
import type { RoomMeasurements, UnitSystem, Vec2 } from '../types/contracts';
import {
  computeFloorplanLabelLayout,
  getFloorplanFurnitureLabel,
  getFloorplanVerticalWallOffsetM,
  isPointInPolygonXZ,
  polygonBoundsXZ,
} from '../utils/geometry';
import { formatArea, formatLength } from '../utils/units';
import { MinusIcon, PlusIcon, ResetIcon } from './Icons';

interface FloorplanPanelProps {
  measurements: RoomMeasurements;
  svgUrl?: string | null;
  unitSystem: UnitSystem;
  cameraXZ: Vec2;
  selectedEntity: string | null;
  onSelectEntity: (nodeName: string) => void;
  onTeleportXZ: (x: number, z: number) => void;
}

export function FloorplanPanel({
  measurements,
  svgUrl,
  unitSystem,
  cameraXZ,
  selectedEntity,
  onSelectEntity,
  onTeleportXZ,
}: FloorplanPanelProps) {
  const [viewKind, setViewKind] = useState<'interactive' | 'artifact'>('interactive');
  const [zoom, setZoom] = useState(1);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [wrapSize, setWrapSize] = useState({ width: 340, height: 320 });

  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const update = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      if (w > 0 && h > 0) {
        setWrapSize({ width: w, height: h });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const bounds = polygonBoundsXZ(measurements.floor_polygon_xz);
  const padding = 1.16;
  const viewW = bounds.width + padding * 2;
  const viewH = bounds.depth + padding * 2;
  const minX = bounds.minX - padding;
  const minZ = bounds.minZ - padding;
  const scaleW = viewW / zoom;
  const scaleH = viewH / zoom;
  const vbX = bounds.centerX - scaleW * 0.5;
  const vbZ = bounds.centerZ - scaleH * 0.5;
  const pxPerMeter = Math.min(wrapSize.width / scaleW, wrapSize.height / scaleH);

  const polygonPointsStr = measurements.floor_polygon_xz.map(([x, z]) => `${x},${z}`).join(' ');

  const handleSvgClick = (e: MouseEvent<SVGSVGElement>) => {
    const svg = e.currentTarget;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const scale = Math.min(rect.width / scaleW, rect.height / scaleH);
    const renderedW = scaleW * scale;
    const renderedH = scaleH * scale;
    const offsetX = (rect.width - renderedW) * 0.5;
    const offsetY = (rect.height - renderedH) * 0.5;

    const worldX = vbX + (e.clientX - rect.left - offsetX) / scale;
    const worldZ = vbZ + (e.clientY - rect.top - offsetY) / scale;

    if (isPointInPolygonXZ(worldX, worldZ, measurements.floor_polygon_xz)) {
      onTeleportXZ(worldX, worldZ);
    }
  };

  return (
    <div className="floorplan-overlay" role="region" aria-label="2D Metric Floorplan">
      <div className="floorplan-toolbar">
        <div className="floorplan-title-group">
          <span className="section-label">2D Metric Blueprint</span>
          <span className="floorplan-subtitle mono-muted">
            {formatArea(measurements.summary.floor_area_m2, unitSystem)} {'\u00b7'} Tap room to move
          </span>
        </div>

        <div className="floorplan-actions">
          {svgUrl ? (
            <div className="calm-pill-group floorplan-source-group" role="group" aria-label="Floorplan source">
              <button
                type="button"
                aria-pressed={viewKind === 'interactive'}
                className={`calm-pill-btn calm-pill-sm floorplan-source-btn ${viewKind === 'interactive' ? 'is-active' : ''}`}
                onClick={() => setViewKind('interactive')}
              >
                Interactive
              </button>
              <button
                type="button"
                aria-pressed={viewKind === 'artifact'}
                className={`calm-pill-btn calm-pill-sm floorplan-source-btn ${viewKind === 'artifact' ? 'is-active' : ''}`}
                onClick={() => setViewKind('artifact')}
              >
                Server SVG
              </button>
            </div>
          ) : null}

          {viewKind === 'interactive' ? (
            <div className="zoom-controls">
              <button
                type="button"
                className="icon-btn icon-btn-sm floorplan-zoom-btn"
                aria-label="Zoom out floorplan"
                onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.2).toFixed(2))))}
              >
                <MinusIcon width={13} height={13} />
              </button>
              <span className="zoom-readout mono-muted">{Math.round(zoom * 100)}%</span>
              <button
                type="button"
                className="icon-btn icon-btn-sm floorplan-zoom-btn"
                aria-label="Zoom in floorplan"
                onClick={() => setZoom((z) => Math.min(2.6, Number((z + 0.2).toFixed(2))))}
              >
                <PlusIcon width={13} height={13} />
              </button>
              <button
                type="button"
                className="icon-btn icon-btn-sm floorplan-zoom-btn"
                aria-label="Reset floorplan zoom"
                onClick={() => setZoom(1)}
              >
                <ResetIcon width={13} height={13} />
              </button>
            </div>
          ) : null}
        </div>
      </div>

      <div className="floorplan-canvas-wrap" ref={wrapRef}>
        {viewKind === 'artifact' && svgUrl ? (
          <img
            src={svgUrl}
            alt="Reconstructed architectural metric floorplan"
            className="floorplan-artifact-img"
          />
        ) : (
          <svg
            className="floorplan-svg"
            viewBox={`${vbX} ${vbZ} ${scaleW} ${scaleH}`}
            preserveAspectRatio="xMidYMid meet"
            onClick={handleSvgClick}
            role="img"
            aria-label="Interactive metric room floorplan"
          >
            <defs>
              <pattern
                id="metric-grid"
                width="1"
                height="1"
                patternUnits="userSpaceOnUse"
              >
                <path
                  d="M 1 0 L 0 0 0 1"
                  fill="none"
                  stroke="#e5e1d8"
                  strokeWidth="0.02"
                />
              </pattern>
            </defs>
            <rect
              x={minX - 4}
              y={minZ - 4}
              width={viewW + 8}
              height={viewH + 8}
              fill="url(#metric-grid)"
            />

            <polygon
              points={polygonPointsStr}
              fill="#f1eee7"
              stroke="none"
              style={{ cursor: 'pointer' }}
            />

            {measurements.furniture.map((item) => {
              const [cx, , cz] = item.center_xyz;
              const [wx, , wz] = item.dimensions_xyz;
              const deg = (item.yaw_rad * 180) / Math.PI;
              const isSelected = selectedEntity === item.mesh_node_name;
              const shortLabel = getFloorplanFurnitureLabel(item);
              const labelLayout = computeFloorplanLabelLayout(wx, wz, shortLabel, pxPerMeter);
              const safePxPerM = Number.isFinite(pxPerMeter) && pxPerMeter > 0 ? pxPerMeter : 1;
              const camDistPx = Math.hypot(cx - cameraXZ[0], cz - cameraXZ[1]) * safePxPerM;
              let labelShiftX = 0;
              let labelShiftZ = 0;
              if (labelLayout.show && camDistPx < 14) {
                const nudgeM = 10 / safePxPerM;
                const cosY = Math.cos(item.yaw_rad);
                const sinY = Math.sin(item.yaw_rad);
                const dx = cameraXZ[0] - cx;
                const dz = cameraXZ[1] - cz;
                const localCamX = dx * cosY - dz * sinY;
                const localCamZ = dx * sinY + dz * cosY;
                if (wx >= wz) {
                  labelShiftX = localCamX <= 0 ? nudgeM : -nudgeM;
                } else {
                  labelShiftZ = localCamZ <= 0 ? nudgeM : -nudgeM;
                }
              }
              const labelTransform = labelLayout.rotated
                ? labelShiftX !== 0 || labelShiftZ !== 0
                  ? `translate(${labelShiftX} ${labelShiftZ}) rotate(-90)`
                  : 'rotate(-90)'
                : labelShiftX !== 0 || labelShiftZ !== 0
                  ? `translate(${labelShiftX} ${labelShiftZ})`
                  : undefined;
              return (
                <g
                  key={item.object_id}
                  transform={`translate(${cx} ${cz}) rotate(${-deg})`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectEntity(item.mesh_node_name);
                  }}
                  style={{ cursor: 'pointer' }}
                >
                  <title>{item.label}</title>
                  <rect
                    x={-wx * 0.5}
                    y={-wz * 0.5}
                    width={wx}
                    height={wz}
                    rx={0.05}
                    fill={isSelected ? '#e8dfd1' : '#ffffff'}
                    stroke={isSelected ? '#1c1b19' : '#c9c3b8'}
                    strokeWidth={0.035}
                  />
                  {labelLayout.show ? (
                    <text
                      x={0}
                      y={labelLayout.fontSize * 0.34}
                      textAnchor="middle"
                      transform={labelTransform}
                      fill="#57534d"
                      fontSize={labelLayout.fontSize}
                      fontWeight={500}
                      fontFamily="ui-sans-serif, system-ui, -apple-system, sans-serif"
                    >
                      {shortLabel}
                    </text>
                  ) : null}
                </g>
              );
            })}

            {measurements.walls.map((wall) => {
              const [x1, z1] = wall.start_xz;
              const [x2, z2] = wall.end_xz;
              const mx = (x1 + x2) * 0.5;
              const mz = (z1 + z2) * 0.5;
              const nx = wall.inward_normal[0];
              const nz = wall.inward_normal[2];
              const isVerticalWall = Math.abs(nx) > Math.abs(nz);
              const outwardOffset = isVerticalWall
                ? getFloorplanVerticalWallOffsetM(pxPerMeter, 0.64, 6)
                : 0.42;
              const lx = mx - nx * outwardOffset;
              const lz = mz - nz * outwardOffset;
              const isSelected = selectedEntity === wall.mesh_node_name;
              return (
                <g
                  key={wall.wall_id}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectEntity(wall.mesh_node_name);
                  }}
                  style={{ cursor: 'pointer' }}
                >
                  <line
                    x1={x1}
                    y1={z1}
                    x2={x2}
                    y2={z2}
                    stroke={isSelected ? '#8a6234' : '#1c1b19'}
                    strokeWidth={isSelected ? 0.13 : 0.095}
                    strokeLinecap="square"
                  />
                  <text
                    x={lx}
                    y={lz + 0.05}
                    textAnchor="middle"
                    fill={isSelected ? '#8a6234' : '#1c1b19'}
                    fontSize={0.2}
                    fontFamily="ui-monospace, SFMono-Regular, monospace"
                  >
                    {formatLength(wall.length_m, unitSystem)}
                  </text>
                </g>
              );
            })}

            {measurements.openings.map((op) => {
              const wall = measurements.walls.find((w) => w.wall_id === op.wall_id);
              if (!wall) return null;
              const dx = wall.end_xz[0] - wall.start_xz[0];
              const dz = wall.end_xz[1] - wall.start_xz[1];
              const len = Math.hypot(dx, dz) || 1;
              const ux = dx / len;
              const uz = dz / len;
              const half = op.width_m * 0.5;
              const cx = op.center_xyz[0];
              const cz = op.center_xyz[2];
              const p1x = cx - ux * half;
              const p1z = cz - uz * half;
              const p2x = cx + ux * half;
              const p2z = cz + uz * half;

              if (op.opening_type === 'door') {
                const nx = wall.inward_normal[0];
                const nz = wall.inward_normal[2];
                const r = op.width_m;
                // Hinge at p1, leaf swings inward along inward_normal
                const tipX = p1x + nx * r;
                const tipZ = p1z + nz * r;
                // Determine sweep flag using 2D cross product of (p2-p1) and (tip-p1)
                const cross = (p2x - p1x) * (tipZ - p1z) - (p2z - p1z) * (tipX - p1x);
                const sweep = cross >= 0 ? 1 : 0;
                return (
                  <g key={op.opening_id}>
                    <line
                      x1={p1x}
                      y1={p1z}
                      x2={p2x}
                      y2={p2z}
                      stroke="#f1eee7"
                      strokeWidth={0.14}
                    />
                    <line
                      x1={p1x}
                      y1={p1z}
                      x2={tipX}
                      y2={tipZ}
                      stroke="#8a6234"
                      strokeWidth={0.055}
                    />
                    <path
                      d={`M ${p2x} ${p2z} A ${r} ${r} 0 0 ${sweep} ${tipX} ${tipZ}`}
                      fill="none"
                      stroke="#8a6234"
                      strokeWidth={0.035}
                      strokeDasharray="0.09 0.06"
                    />
                  </g>
                );
              }

              return (
                <line
                  key={op.opening_id}
                  x1={p1x}
                  y1={p1z}
                  x2={p2x}
                  y2={p2z}
                  stroke="#5e8fa8"
                  strokeWidth={0.14}
                />
              );
            })}

            {measurements.annotations.map((ann) => (
              <g key={ann.annotation_id}>
                <line
                  x1={ann.snapped_point_a[0]}
                  y1={ann.snapped_point_a[2]}
                  x2={ann.snapped_point_b[0]}
                  y2={ann.snapped_point_b[2]}
                  stroke="#8a6234"
                  strokeWidth={0.04}
                  strokeDasharray="0.12 0.08"
                />
                <circle cx={ann.snapped_point_a[0]} cy={ann.snapped_point_a[2]} r={0.06} fill="#8a6234" />
                <circle cx={ann.snapped_point_b[0]} cy={ann.snapped_point_b[2]} r={0.06} fill="#8a6234" />
              </g>
            ))}

            <circle
              cx={cameraXZ[0]}
              cy={cameraXZ[1]}
              r={0.12}
              fill="#1c1b19"
              stroke="#ffffff"
              strokeWidth={2.2}
              vectorEffect="non-scaling-stroke"
            />
          </svg>
        )}
      </div>
    </div>
  );
}
