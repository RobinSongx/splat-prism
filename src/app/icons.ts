/**
 * Lightweight zero-dependency inline SVG icon set (Lucide-inspired 24x24 grid).
 * Uses currentColor and uniform 1.75px stroke for crisp studio legibility at 1x and Retina 2x DPR.
 */
function svg(body: string, size = 14, className = 'ico'): string {
  return `<svg class="${className}" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
}

export const ICONS = {
  prism: (size = 16) =>
    `<svg class="ico ico-prism" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2 3 12l9 10 9-10-9-10Z" fill="currentColor" fill-opacity="0.14"/><path d="M12 2v20"/><path d="M3 12h18"/></svg>`,
  upload: (size = 13) =>
    svg('<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>', size),
  rotateCcw: (size = 13) =>
    svg('<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>', size),
  panelLeftClose: (size = 14) =>
    svg('<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/><path d="m16 15-3-3 3-3"/>', size),
  panelLeftOpen: (size = 14) =>
    svg('<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/><path d="m14 9 3 3-3 3"/>', size),
  panelClose: (size = 14) =>
    svg('<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M15 3v18"/><path d="m8 9 3 3-3 3"/>', size),
  panelOpen: (size = 14) =>
    svg('<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M15 3v18"/><path d="m10 15-3-3 3-3"/>', size),
  search: (size = 12) =>
    svg('<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>', size),
  x: (size = 11) =>
    svg('<path d="M18 6 6 18"/><path d="m6 6 12 12"/>', size),
  layers: (size = 12) =>
    svg('<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>', size),
  box: (size = 13) =>
    svg('<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>', size),
  pointer: (size = 13) =>
    svg('<path d="m4 4 7.07 17 2.51-7.39L21 11.07Z"/>', size),
  sun: (size = 13) =>
    svg('<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>', size),
  plus: (size = 13) =>
    svg('<path d="M5 12h14"/><path d="M12 5v14"/>', size),
  trash: (size = 13) =>
    svg('<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>', size),
  refresh: (size = 13) =>
    svg('<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>', size),
  eye: (size = 13) =>
    svg('<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><circle cx="12" cy="12" r="3"/>', size),
  eyeOff: (size = 13) =>
    svg('<path d="M10.733 5.076a10.744 10.744 0 0 1 11.205 6.575 1 1 0 0 1 0 .696 10.747 10.747 0 0 1-1.444 2.49"/><path d="M14.084 14.158a3 3 0 0 1-4.242-4.242"/><path d="M17.479 17.499a10.75 10.75 0 0 1-15.417-5.151 1 1 0 0 1 0-.696 10.75 10.75 0 0 1 4.446-5.143"/><path d="m2 2 20 20"/>', size),
  focus: (size = 13) =>
    svg('<circle cx="12" cy="12" r="3"/><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>', size),
  flipHorizontal: (size = 13) =>
    svg('<path d="m16 3 4 4-4 4"/><path d="M20 7H4"/><path d="m8 21-4-4 4-4"/><path d="M4 17h16"/>', size),
  flipVertical: (size = 13) =>
    svg('<path d="m17 18-5 4-5-4"/><path d="m17 6-5-4-5 4"/><line x1="12" y1="2" x2="12" y2="22"/>', size),
  play: (size = 11) =>
    svg('<polygon points="6 3 20 12 6 21 6 3" fill="currentColor" stroke-width="1.4"/>', size),
  pause: (size = 11) =>
    svg('<rect x="6" y="4" width="4" height="16" rx="1" fill="currentColor" stroke-width="1.3"/><rect x="14" y="4" width="4" height="16" rx="1" fill="currentColor" stroke-width="1.3"/>', size),
  home: (size = 13) =>
    svg('<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/>', size),
  chevronRight: (size = 12) =>
    svg('<path d="m9 18 6-6-6-6"/>', size),
  chevronDown: (size = 12) =>
    svg('<path d="m6 9 6 6 6-6"/>', size),
};
