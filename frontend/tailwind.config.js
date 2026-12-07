/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        brand: {
          50: '#ecfeff',
          100: '#cffafe',
          200: '#a5f3fc',
          300: '#67e8f9',
          400: '#22d3ee',
          500: '#06b6d4',
          600: '#0891b2',
          700: '#0e7490',
          800: '#155e75',
          900: '#164e63',
          950: '#083344',
        },
        surface: {
          base: '#0B0F19',
          card: '#111827',
          cardHover: '#1F2937',
          panel: '#151D30',
          border: 'rgba(255, 255, 255, 0.08)',
          borderHover: 'rgba(255, 255, 255, 0.16)',
        },
        risk: {
          low: '#10B981',      // Emerald
          moderate: '#F59E0B', // Amber
          high: '#F97316',     // Orange
          critical: '#EF4444', // Red
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        glow: '0 0 20px -5px rgba(6, 182, 212, 0.25)',
        glowRed: '0 0 20px -5px rgba(239, 68, 68, 0.25)',
        glowEmerald: '0 0 20px -5px rgba(16, 185, 129, 0.25)',
      }
    },
  },
  plugins: [],
}

