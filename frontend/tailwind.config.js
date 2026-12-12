/** @type {import('tailwindcss').Config} */

// Every color is a CSS variable holding "R G B" channels, defined per theme in index.css.
// That keeps opacity modifiers working (bg-risk-critical/10) in both light and dark.
const token = (name) => `rgb(var(--c-${name}) / <alpha-value>)`;

export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: ['selector', '[data-theme="dark"]'],
  theme: {
    extend: {
      colors: {
        canvas: token('canvas'),
        surface: token('surface'),
        sunken: token('sunken'),
        line: {
          DEFAULT: token('line'),
          strong: token('line-strong'),
        },
        ink: {
          DEFAULT: token('ink'),
          muted: token('ink-muted'),
          faint: token('ink-faint'),
        },
        accent: {
          DEFAULT: token('accent'),
          strong: token('accent-strong'),
          soft: token('accent-soft'),
        },
        'on-accent': token('on-accent'),
        risk: {
          low: token('risk-low'),
          moderate: token('risk-moderate'),
          high: token('risk-high'),
          critical: token('risk-critical'),
        },
      },
      // Text utilities get the AA-contrast steps; fills keep the validated mark colors.
      textColor: {
        risk: {
          low: token('risk-low-text'),
          moderate: token('risk-moderate-text'),
          high: token('risk-high-text'),
          critical: token('risk-critical-text'),
        },
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', 'system-ui', '-apple-system', '"Segoe UI"', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'ui-monospace', 'SFMono-Regular', 'Consolas', 'monospace'],
      },
      fontSize: {
        '2xs': ['0.6875rem', { lineHeight: '1rem' }],
      },
      borderRadius: {
        DEFAULT: '0.25rem',
        md: '0.375rem',
        lg: '0.5rem',
        xl: '0.5rem',
        '2xl': '0.625rem',
      },
      spacing: {
        18: '4.5rem',
      },
      boxShadow: {
        // Kept as no-ops so legacy class names cannot reintroduce glows.
        glow: 'none',
        glowRed: 'none',
        glowEmerald: 'none',
        raised: '0 1px 2px rgb(var(--c-shadow) / 0.06), 0 1px 1px rgb(var(--c-shadow) / 0.04)',
        overlay: '0 8px 24px rgb(var(--c-shadow) / 0.14), 0 2px 6px rgb(var(--c-shadow) / 0.08)',
      },
    },
  },
  plugins: [],
};
