import { useEffect, useRef } from 'react'
import * as L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import type { ChangeCandidate } from '../types/change'
import {
  formatChangeType,
  formatShortDate,
  formatSuppressionReason,
} from '../utils/changeLabels'

interface ChangeExplorerMapProps {
  archiveBounds: [number, number, number, number]
  candidates: ChangeCandidate[]
  selectedCandidateId: string | null
  showSuppressed: boolean
  drawnBbox: [number, number, number, number] | null
  drawMode: boolean
  onSelectCandidate: (candidateId: string) => void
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

export function ChangeExplorerMap({
  archiveBounds,
  candidates,
  selectedCandidateId,
  showSuppressed,
  drawnBbox,
  drawMode,
  onSelectCandidate,
  onBboxDrawn,
}: ChangeExplorerMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const mapRef = useRef<L.Map | null>(null)
  const gridLayerRef = useRef<L.LayerGroup | null>(null)
  const candidateLayerRef = useRef<L.LayerGroup | null>(null)
  const bboxLayerRef = useRef<L.LayerGroup | null>(null)
  const rectByIdRef = useRef<Map<string, L.Rectangle>>(new Map())

  const onBboxDrawnRef = useRef(onBboxDrawn)
  const onSelectRef = useRef(onSelectCandidate)
  onBboxDrawnRef.current = onBboxDrawn
  onSelectRef.current = onSelectCandidate

  // Initialize Leaflet CRS.Simple viewport once (zero online basemap)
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
    candidateLayerRef.current = L.layerGroup().addTo(map)
    bboxLayerRef.current = L.layerGroup().addTo(map)
    mapRef.current = map

    map.fitBounds(toLatLngBounds(archiveBounds), { padding: [16, 16] })

    return () => {
      map.remove()
      mapRef.current = null
      gridLayerRef.current = null
      candidateLayerRef.current = null
      bboxLayerRef.current = null
      rectByIdRef.current.clear()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Render 4x4 sector grid inside archive bounds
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
      fillOpacity: 0.65,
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

        L.rectangle(
          [
            [y0, x0],
            [y1, x1],
          ],
          {
            color: 'rgba(148, 163, 184, 0.16)',
            weight: 1,
            dashArray: '4 4',
            fill: false,
            interactive: false,
          },
        ).addTo(gridLayer)

        L.marker([(y0 + y1) / 2, (x0 + x1) / 2], {
          interactive: false,
          icon: L.divIcon({
            className: 'terralens-cell-label',
            html: `<span>R${row + 1}·C${col + 1}</span>`,
            iconSize: [44, 18],
            iconAnchor: [22, 9],
          }),
        }).addTo(gridLayer)
      }
    }

    map.fitBounds(toLatLngBounds(archiveBounds), { padding: [16, 16] })
  }, [archiveBounds])

  // Render candidate footprints
  useEffect(() => {
    const candidateLayer = candidateLayerRef.current
    if (!candidateLayer) return

    candidateLayer.clearLayers()
    rectByIdRef.current.clear()

    const visible = candidates.filter(
      (c) => c.bbox && (c.status !== 'suppressed' || showSuppressed),
    )

    visible.forEach((cand) => {
      if (!cand.bbox) return
      const isSuppressed = cand.status === 'suppressed'
      const isSelected = cand.id === selectedCandidateId
      const baseColor = isSuppressed ? '#F59E0B' : '#2DD4BF'

      const rect = L.rectangle(toLatLngBounds(cand.bbox), {
        color: isSelected ? '#F8FAFC' : baseColor,
        weight: isSelected ? 3.5 : 2,
        dashArray: isSuppressed ? '5 4' : undefined,
        fillColor: baseColor,
        fillOpacity: isSelected ? 0.34 : isSuppressed ? 0.12 : 0.2,
      })

      const labelText = isSuppressed
        ? `${formatSuppressionReason(cand.suppression_reason)} • ${formatShortDate(cand.after_date)}`
        : `${formatChangeType(cand.change_type)} • ${Math.round(cand.confidence * 100)}% • ${formatShortDate(cand.after_date)}`

      rect.bindTooltip(labelText, { direction: 'top', sticky: true })
      rect.on('click', () => onSelectRef.current(cand.id))
      rect.addTo(candidateLayer)
      rectByIdRef.current.set(cand.id, rect)
      if (isSelected) {
        rect.bringToFront()
      }
    })
  }, [candidates, selectedCandidateId, showSuppressed])

  // Render drawn selection bbox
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
      fillOpacity: 0.1,
      interactive: false,
    }).addTo(bboxLayer)
  }, [drawnBbox])

  // Interactive area selection drag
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
      previewRect = L.rectangle(L.latLngBounds(startLatLng, startLatLng), {
        color: '#F59E0B',
        weight: 2,
        dashArray: '5 4',
        fillColor: '#F59E0B',
        fillOpacity: 0.16,
        interactive: false,
      }).addTo(bboxLayer)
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
      aria-label="Multi-temporal change selection map in local coordinate space"
      className="h-72 w-full overflow-hidden rounded-2xl border border-white/10 bg-[#070B16] lg:h-[360px]"
    />
  )
}
