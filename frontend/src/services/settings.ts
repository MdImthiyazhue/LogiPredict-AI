import { useSyncExternalStore } from 'react';
import { AppSettings } from '../types';

const STORAGE_KEY = 'logipredict_settings';

export const DEFAULT_SETTINGS: AppSettings = {
  decisionThreshold: 0.5,
  showHistoricalBadges: true,
};

const read = (): AppSettings => {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}');
    return {
      decisionThreshold:
        typeof saved.decisionThreshold === 'number' ? saved.decisionThreshold : DEFAULT_SETTINGS.decisionThreshold,
      showHistoricalBadges: saved.showHistoricalBadges ?? DEFAULT_SETTINGS.showHistoricalBadges,
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
};

let current = read();
const listeners = new Set<() => void>();

export const saveSettings = (settings: AppSettings) => {
  current = settings;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Storage can be blocked. The setting still applies until the page is reloaded.
  }
  listeners.forEach((notify) => notify());
};

const subscribe = (notify: () => void) => {
  listeners.add(notify);
  return () => {
    listeners.delete(notify);
  };
};

/** Current settings, shared by every component that uses them. */
export const useSettings = (): AppSettings => useSyncExternalStore(subscribe, () => current);
