import { useState, type MouseEvent } from 'react';
import type { RoomMeasurements, UnitSystem, Vec2 } from '../types/contracts';
import { isPointInPolygonXZ, polygonBoundsXZ } from '../utils/geometry';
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

  const bounds = polygonBoundsXZ(measurements.floor_polygon_xz);
  const padding = 1.05;
  const viewW = bounds.width + padding * 2;
  const viewH = bounds.depth + padding * 2;
  const minX = bounds.minX - padding;
  const minZ = bounds.minZ - padding;
  const scaleW = viewW / zoom;
  const scaleH = viewH / zoom;
  const vbX = bounds.centerX - scaleW * 0.5;
  const vbZ = bounds.centerZ - scaleH * 0.5;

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
          <span className="mono-muted">
            {formatArea(measurements.summary.floor_area_m2, unitSystem)} | Click interior to
            teleport
          </span>
        </div>

        <div className="floorplan-actions">
          {svgUrl ? (
            <div className="calm-pill-group" role="group" aria-label="Floorplan source">
              <button
                type="button"
                aria-pressed={viewKind === 'interactive'}
                className={`calm-pill-btn calm-pill-sm ${viewKind === 'interactive' ? 'is-active' : ''}`}
                onClick={() => setViewKind('interactive')}
              >
                Interactive
              </button>
              <button
                type="button"
                aria-pressed={viewKind === 'artifact'}
                className={`calm-pill-btn calm-pill-sm ${viewKind === 'artifact' ? 'is-active' : ''}`}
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
                className="icon-btn icon-btn-sm"
                aria-label="Zoom out floorplan"
                onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.2).toFixed(2))))}
              >
                <MinusIcon width={13} height={13} />
              </button>
              <span className="mono-muted">{Math.round(zoom * 100)}%</span>
              <button
                type="button"
                className="icon-btn icon-btn-sm"
                aria-label="Zoom in floorplan"
                onClick={() => setZoom((z) => Math.min(2.6, Number((z + 0.2).toFixed(2))))}
              >
                <PlusIcon width={13} height={13} />
              </button>
              <button
                type="button"
                className="icon-btn icon-btn-sm"
                aria-label="Reset floorplan zoom"
                onClick={() => setZoom(1)}
              >
                <ResetIcon width={13} height={13} />
              </button>
            </div>
          ) : null}
        </div>
      </div>

      <div className="floorplan-canvas-wrap">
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
                  <text
                    x={0}
                    y={0.05}
                    textAnchor="middle"
                    fill="#6e6a63"
                    fontSize={0.16}
                    fontFamily="ui-monospace, SFMono-Regular, monospace"
                  >
                    {item.category}
                  </text>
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
              const lx = mx - nx * 0.36;
              const lz = mz - nz * 0.36;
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
                    fontSize={0.21}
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
              return (
                <line
                  key={op.opening_id}
                  x1={cx - ux * half}
                  y1={cz - uz * half}
                  x2={cx + ux * half}
                  y2={cz + uz * half}
                  stroke={op.opening_type === 'window' ? '#5e8fa8' : '#8a6234'}
                  strokeWidth={0.14}
                  strokeDasharray={op.opening_type === 'door' ? '0.16 0.09' : undefined}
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
              strokeWidth={0.045}
            />
          </svg>
        )}
      </div>
    </div>
  );
}
