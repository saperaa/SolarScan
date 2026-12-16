import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { Menu, X, ArrowUpRight } from 'lucide-react';
import { REPO_URL } from '../lib/team';

const NAV_ITEMS = [
  { to: '/', label: 'Home', end: true },
  { to: '/demo', label: 'Demo', end: false },
  { to: '/how-it-works', label: 'How it works', end: false },
  { to: '/results', label: 'Results', end: false },
  { to: '/team', label: 'Team', end: false },
];

export function Layout() {
  const location = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  const mainRef = useRef<HTMLElement | null>(null);
  const prevPathRef = useRef(location.pathname);

  useEffect(() => {
    setMenuOpen(false);
    if (prevPathRef.current !== location.pathname) {
      prevPathRef.current = location.pathname;
      window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
      mainRef.current?.focus({ preventScroll: true });
    }
  }, [location.pathname]);

  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [menuOpen]);

  return (
    <div style={{ minHeight: '100dvh', display: 'flex', flexDirection: 'column' }}>
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <header className="topbar">
        <div className="wrap topbar-inner">
          <Link to="/" className="brand" aria-label="SolarScan home">
            <span className="brand-mark" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <rect x="2" y="2" width="20" height="20" stroke="#98A6B8" strokeWidth="1.6" />
                <line x1="2" y1="8.5" x2="22" y2="8.5" stroke="#3B4554" strokeWidth="1.2" />
                <line x1="2" y1="15.5" x2="22" y2="15.5" stroke="#3B4554" strokeWidth="1.2" />
                <rect x="8.5" y="9.5" width="7" height="5" stroke="#FF9F0A" strokeWidth="2" />
              </svg>
            </span>
            <span>SolarScan</span>
          </Link>

          <nav className="nav-deck" aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => {
              const isActive = item.end
                ? location.pathname === item.to
                : location.pathname.startsWith(item.to);
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={`nav-tab${isActive ? ' active' : ''}`}
                >
                  {isActive && (
                    <motion.span
                      layoutId="nav-tab-active"
                      className="nav-tab-bg"
                      transition={{ type: 'spring', stiffness: 480, damping: 38 }}
                    />
                  )}
                  <span>{item.label}</span>
                </NavLink>
              );
            })}
          </nav>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="nav-ext nav-ext-desktop"
            >
              GitHub
              <ArrowUpRight size={14} aria-hidden="true" />
            </a>

            <button
              type="button"
              className="menu-toggle"
              aria-label={menuOpen ? 'Close menu' : 'Open menu'}
              aria-expanded={menuOpen}
              aria-controls="mobile-nav"
              onClick={() => setMenuOpen((v) => !v)}
            >
              {menuOpen ? <X size={19} aria-hidden="true" /> : <Menu size={19} aria-hidden="true" />}
            </button>
          </div>
        </div>

        <AnimatePresence>
          {menuOpen && (
            <motion.div
              id="mobile-nav"
              className="mobile-menu"
              initial={{ opacity: 0, y: -6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.16 }}
            >
              <nav aria-label="Mobile navigation">
                {NAV_ITEMS.map((item) => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    className={({ isActive }) => (isActive ? 'active' : '')}
                  >
                    <span>{item.label}</span>
                  </NavLink>
                ))}
                <a href={REPO_URL} target="_blank" rel="noreferrer">
                  <span>GitHub repository</span>
                  <ArrowUpRight size={15} aria-hidden="true" />
                </a>
              </nav>
            </motion.div>
          )}
        </AnimatePresence>
      </header>

      <main
        id="main-content"
        ref={mainRef}
        tabIndex={-1}
        style={{ flex: 1, outline: 'none' }}
      >
        <AnimatePresence mode="wait">
          <motion.div
            key={location.pathname}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.16 }}
          >
            <Outlet />
          </motion.div>
        </AnimatePresence>
      </main>

      <footer className="colophon">
        <div className="wrap colophon-inner">
          <div>
            <strong style={{ color: 'var(--ink)' }}>SolarScan</strong> — CSE281 Digital Image
            Processing, Alamein International University. Classical DIP only.
          </div>
          <div className="colophon-links">
            <span className="mono" style={{ fontSize: 12 }}>PVEL-AD (Su et al., IEEE TII 2022)</span>
            <Link to="/results">Results</Link>
            <Link to="/team">Team</Link>
            <a href={REPO_URL} target="_blank" rel="noreferrer">
              GitHub
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
