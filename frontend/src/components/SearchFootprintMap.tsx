import { useEffect, useRef } from 'react'
import * as L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import type { SearchResultTile } from '../types/search'

interface SearchFootprintMapProps {
  archiveBounds: [number, number, number, number]
  results: SearchResultTile[]
  hoveredTileId: string | null
  drawnBbox: [number, number, number, number] | null
  drawMode: boolean
  onSelectTile?: (tileId: string) => void
  onHoverTile?: (tileId: string | null) => void
  onBboxDrawn: (bbox: [number, number, number, number]) => void
}

function toLatLngBounds(
  bounds: [number, number, number, number],
): L.LatLngBoundsExpression {
  const [west, south, east, north] = bounds
  return [
    [south, west],
    [north, east],
  ]
}

export function SearchFootprintMap({
  archiveBounds,
  results,
  hoveredTileId,
  drawnBbox,
  drawMode,
  onSelectTile,
  onHoverTile,
  onBboxDrawn,
}: SearchFootprintMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const mapRef = useRef<L.Map | null>(null)
  const gridLayerRef = useRef<L.LayerGroup | null>(null)
  const resultsLayerRef = useRef<L.LayerGroup | null>(null)
  const bboxLayerRef = useRef<L.LayerGroup | null>(null)
  const rectByTileRef = useRef<Map<string, L.Rectangle>>(new Map())
  const onBboxDrawnRef = useRef(onBboxDrawn)
  const onSelectTileRef = useRef(onSelectTile)
  const onHoverTileRef = useRef(onHoverTile)

  onBboxDrawnRef.current = onBboxDrawn
  onSelectTileRef.current = onSelectTile
  onHoverTileRef.current = onHoverTile

  // Initialize CRS.Simple map once (zero basemap, zero network tiles)
  useEffect(() => {
    const el = containerRef.current
    if (!el || mapRef.current) return

    const map = L.map(el, {
      crs: L.CRS.Simple,
      minZoom: -6,
      maxZoom: 2,
      zoomSnap: 0.25,
      attributionControl: false,
    })

    gridLayerRef.current = L.layerGroup().addTo(map)
    resultsLayerRef.current = L.layerGroup().addTo(map)
    bboxLayerRef.current = L.layerGroup().addTo(map)
    mapRef.current = map

    map.fitBounds(toLatLngBounds(archiveBounds), { padding: [16, 16] })

    return () => {
      map.remove()
      mapRef.current = null
      gridLayerRef.current = null
      resultsLayerRef.current = null
      bboxLayerRef.current = null
      rectByTileRef.current.clear()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Draw local 4x4 cell reference grid inside archiveBounds
  useEffect(() => {
    const map = mapRef.current
    const gridLayer = gridLayerRef.current
    if (!map || !gridLayer) return

    gridLayer.clearLayers()
    const [west, south, east, north] = archiveBounds
    const width = east - west
    const height = north - south

    L.rectangle(toLatLngBounds(archiveBounds), {
      color: 'rgba(148, 163, 184, 0.35)',
      weight: 1.5,
      fillColor: '#0F172A',
      fillOpacity: 0.55,
      interactive: false,
    }).addTo(gridLayer)

    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 4; col++) {
        const cw = width / 4
        const ch = height / 4
        const x0 = west + col * cw
        const x1 = x0 + cw
        const y1 = north - row * ch
        const y0 = y1 - ch
        const cellRect = L.rectangle(
          [
            [y0, x0],
            [y1, x1],
          ],
          {
            color: 'rgba(148, 163, 184, 0.18)',
            weight: 1,
            dashArray: '4 4',
            fill: false,
            interactive: false,
          },
        )
        cellRect.addTo(gridLayer)
        L.marker([(y0 + y1) / 2, (x0 + x1) / 2], {
          interactive: false,
          icon: L.divIcon({
            className: 'terralens-cell-label',
            html: `<span>r${row}c${col}</span>`,
            iconSize: [40, 18],
            iconAnchor: [20, 9],
          }),
        }).addTo(gridLayer)
      }
    }

    map.fitBounds(toLatLngBounds(archiveBounds), { padding: [16, 16] })
  }, [archiveBounds])

  // Render search result footprints
  useEffect(() => {
    const resultsLayer = resultsLayerRef.current
    if (!resultsLayer) return

    resultsLayer.clearLayers()
    rectByTileRef.current.clear()

    // Deduplicate overlapping geographic footprints slightly for clear display while keeping each tile interactive
    results.forEach((tile, idx) => {
      const rect = L.rectangle(toLatLngBounds(tile.bounds), {
        color: '#2DD4BF',
        weight: 2,
        fillColor: '#2DD4BF',
        fillOpacity: 0.14,
      })
      rect.bindTooltip(
        `#${idx + 1} ${tile.tile_id} (${tile.cell_id}) • score ${(tile.score * 100).toFixed(1)}%`,
        { direction: 'top', sticky: true },
      )
      rect.on('mouseover', () => onHoverTileRef.current?.(tile.tile_id))
      rect.on('mouseout', () => onHoverTileRef.current?.(null))
      rect.on('click', () => onSelectTileRef.current?.(tile.tile_id))
      rect.addTo(resultsLayer)
      rectByTileRef.current.set(tile.tile_id, rect)
    })
  }, [results])

  // Highlight hovered card's footprint
  useEffect(() => {
    rectByTileRef.current.forEach((rect, tileId) => {
      const isHovered = tileId === hoveredTileId
      rect.setStyle({
        color: isHovered ? '#F59E0B' : '#2DD4BF',
        weight: isHovered ? 3.5 : 2,
        fillColor: isHovered ? '#F59E0B' : '#2DD4BF',
        fillOpacity: isHovered ? 0.32 : 0.14,
      })
      if (isHovered) {
        rect.bringToFront()
      }
    })
  }, [hoveredTileId])

  // Render active drawn filter bbox
  useEffect(() => {
    const bboxLayer = bboxLayerRef.current
    if (!bboxLayer) return
    bboxLayer.clearLayers()
    if (!drawnBbox) return

    L.rectangle(toLatLngBounds(drawnBbox), {
      color: '#F59E0B',
      weight: 2.5,
      dashArray: '6 4',
      fillColor: '#F59E0B',
      fillOpacity: 0.12,
      interactive: false,
    }).addTo(bboxLayer)
  }, [drawnBbox])

  // Handle "draw area on map" click-and-drag rectangle selection
  useEffect(() => {
    const map = mapRef.current
    const bboxLayer = bboxLayerRef.current
    if (!map || !bboxLayer) return

    if (!drawMode) {
      map.dragging.enable()
      map.getContainer().style.cursor = ''
      return
    }

    map.dragging.disable()
    map.getContainer().style.cursor = 'crosshair'

    let startLatLng: L.LatLng | null = null
    let previewRect: L.Rectangle | null = null

    const onMouseDown = (e: L.LeafletMouseEvent) => {
      startLatLng = e.latlng
      bboxLayer.clearLayers()
      previewRect = L.rectangle(
        L.latLngBounds(startLatLng, startLatLng),
        {
          color: '#F59E0B',
          weight: 2,
          dashArray: '5 4',
          fillColor: '#F59E0B',
          fillOpacity: 0.18,
          interactive: false,
        },
      ).addTo(bboxLayer)
    }

    const onMouseMove = (e: L.LeafletMouseEvent) => {
      if (!startLatLng || !previewRect) return
      previewRect.setBounds(L.latLngBounds(startLatLng, e.latlng))
    }

    const onMouseUp = (e: L.LeafletMouseEvent) => {
      if (!startLatLng) return
      const endLatLng = e.latlng
      const west = Math.min(startLatLng.lng, endLatLng.lng)
      const east = Math.max(startLatLng.lng, endLatLng.lng)
      const south = Math.min(startLatLng.lat, endLatLng.lat)
      const north = Math.max(startLatLng.lat, endLatLng.lat)
      startLatLng = null
      previewRect = null

      if (east - west >= 50 && north - south >= 50) {
        onBboxDrawnRef.current([
          Math.round(west),
          Math.round(south),
          Math.round(east),
          Math.round(north),
        ])
      }
    }

    map.on('mousedown', onMouseDown)
    map.on('mousemove', onMouseMove)
    map.on('mouseup', onMouseUp)

    return () => {
      map.off('mousedown', onMouseDown)
      map.off('mousemove', onMouseMove)
      map.off('mouseup', onMouseUp)
      map.dragging.enable()
      map.getContainer().style.cursor = ''
    }
  }, [drawMode])

  return (
    <div
      ref={containerRef}
      role="region"
      aria-label="Tile footprint map in CRS.Simple coordinates"
      className="h-80 w-full overflow-hidden rounded-2xl border border-white/10 bg-[#070B16] lg:h-[420px]"
    />
  )
}
