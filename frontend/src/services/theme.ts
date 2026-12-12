import { useSyncExternalStore } from 'react';

export type ThemePreference = 'system' | 'light' | 'dark';

const STORAGE_KEY = 'logipredict_theme';
const media = typeof window !== 'undefined' ? window.matchMedia('(prefers-color-scheme: dark)') : null;

const readPreference = (): ThemePreference => {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    return saved === 'light' || saved === 'dark' ? saved : 'system';
  } catch {
    return 'system';
  }
};

let preference = readPreference();
const listeners = new Set<() => void>();
const notify = () => listeners.forEach((l) => l());

const apply = () => {
  const root = document.documentElement;
  if (preference === 'system') root.removeAttribute('data-theme');
  else root.setAttribute('data-theme', preference);
};

media?.addEventListener('change', notify);

export const setThemePreference = (next: ThemePreference) => {
  preference = next;
  try {
    if (next === 'system') localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // Storage can be blocked; the choice still applies for this visit.
  }
  apply();
  notify();
};

const subscribe = (l: () => void) => {
  listeners.add(l);
  return () => {
    listeners.delete(l);
  };
};

export const useThemePreference = (): ThemePreference => useSyncExternalStore(subscribe, () => preference);

/** The theme actually on screen, resolving "system" to light or dark. */
export const useResolvedTheme = (): 'light' | 'dark' =>
  useSyncExternalStore(subscribe, () =>
    preference === 'system' ? (media?.matches ? 'dark' : 'light') : preference
  );

/**
 * Chart colors as CSS color strings. They read the same tokens as the rest of the UI,
 * so charts follow the theme without re-rendering.
 */
export const chartColor = {
  ink: 'rgb(var(--c-ink))',
  muted: 'rgb(var(--c-ink-muted))',
  faint: 'rgb(var(--c-ink-faint))',
  grid: 'rgb(var(--c-line))',
  surface: 'rgb(var(--c-surface))',
  accent: 'rgb(var(--c-accent))',
  low: 'rgb(var(--c-risk-low))',
  moderate: 'rgb(var(--c-risk-moderate))',
  high: 'rgb(var(--c-risk-high))',
  critical: 'rgb(var(--c-risk-critical))',
} as const;

/** Color for a late-delivery rate, on the same scale as the risk bands. */
export const rateColor = (pct: number) =>
  pct >= 75 ? chartColor.critical : pct >= 50 ? chartColor.high : pct >= 35 ? chartColor.moderate : chartColor.low;
