import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowUpRight } from 'lucide-react';
import { REPO_URL } from '../lib/team';

const NAV_ITEMS = [
  { to: '/', label: 'Home', idx: '01', end: true },
  { to: '/demo', label: 'Demo', idx: '02', end: false },
  { to: '/how-it-works', label: 'How it works', idx: '03', end: false },
  { to: '/results', label: 'Results', idx: '04', end: false },
  { to: '/team', label: 'Team', idx: '05', end: false },
];

export function Layout() {
  const location = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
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
    const onScroll = () => setScrolled(window.scrollY > 32);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [menuOpen]);

  const activeItem =
    NAV_ITEMS.find((item) =>
      item.end ? location.pathname === item.to : location.pathname.startsWith(item.to),
    ) || NAV_ITEMS[0];

  return (
    <div style={{ minHeight: '100dvh', display: 'flex', flexDirection: 'column' }}>
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <header className={`topbar${scrolled ? ' is-scrolled' : ''}`}>
        <div className="wrap">
          <div className="nav-rail">
            <span className="nav-rail-prism" aria-hidden="true" />

            {/* Left Optical Reticle Wordmark */}
            <Link to="/" className="nav-brand" aria-label="SolarScan home">
              <span className="nav-reticle" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                  <path d="M3 8V4.5C3 3.67 3.67 3 4.5 3H8" stroke="#38BDF8" strokeWidth="1.6" strokeLinecap="round" />
                  <path d="M16 3H19.5C20.33 3 21 3.67 21 4.5V8" stroke="#38BDF8" strokeWidth="1.6" strokeLinecap="round" />
                  <path d="M3 16V19.5C3 20.33 3.67 21 4.5 21H8" stroke="#38BDF8" strokeWidth="1.6" strokeLinecap="round" />
                  <path d="M16 21H19.5C20.33 21 21 20.33 21 19.5V16" stroke="#38BDF8" strokeWidth="1.6" strokeLinecap="round" />
                  <rect x="7.5" y="8.5" width="9" height="7" rx="1" stroke="#F5A623" strokeWidth="1.6" />
                  <circle cx="12" cy="12" r="1.4" fill="#FFD480" />
                </svg>
              </span>
              <span className="nav-brand-text">SolarScan</span>
            </Link>

            <span className="nav-divider nav-desktop-only" aria-hidden="true" />

            {/* Center Precision Optical Lens Selector */}
            <nav className="nav-links" aria-label="Primary navigation">
              {NAV_ITEMS.map((item) => {
                const isActive = item.end
                  ? location.pathname === item.to
                  : location.pathname.startsWith(item.to);
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    className={`nav-link-item${isActive ? ' active' : ''}`}
                  >
                    {isActive && (
                      <motion.span
                        layoutId="nav-lens-glow"
                        className="nav-lens-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 36 }}
                      >
                        <span className="nav-lens-filament" aria-hidden="true" />
                      </motion.span>
                    )}
                    <span className="nav-link-idx mono" aria-hidden="true">
                      {item.idx}
                    </span>
                    <span className="nav-link-label">{item.label}</span>
                  </NavLink>
                );
              })}
            </nav>

            {/* Mobile Active Route Readout */}
            <span className="nav-mobile-status mono" aria-hidden="true">
              <span style={{ color: 'var(--cyan)' }}>{activeItem.idx}</span>
              <span>{activeItem.label}</span>
            </span>

            <span className="nav-divider nav-desktop-only" aria-hidden="true" />

            {/* Right Actions */}
            <div className="nav-right">
              <a
                href={REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="nav-gh nav-desktop-only"
              >
                <span className="nav-live-dot" aria-hidden="true" />
                <span>GitHub</span>
                <ArrowUpRight size={13} aria-hidden="true" />
              </a>

              <button
                type="button"
                className={`menu-toggle${menuOpen ? ' open' : ''}`}
                aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
                aria-expanded={menuOpen}
                aria-controls="mobile-nav"
                onClick={() => setMenuOpen((v) => !v)}
              >
                <span className="menu-line top" aria-hidden="true" />
                <span className="menu-line bottom" aria-hidden="true" />
              </button>
            </div>
          </div>

          <AnimatePresence>
            {menuOpen && (
              <motion.div
                id="mobile-nav"
                className="mobile-menu"
                initial={{ opacity: 0, y: -10, scale: 0.985 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -8, scale: 0.985 }}
                transition={{ duration: 0.2, ease: [0.16, 1, 0.3, 1] }}
              >
                <nav aria-label="Mobile navigation">
                  {NAV_ITEMS.map((item) => (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.end}
                      className={({ isActive }) => (isActive ? 'active' : '')}
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 12 }}>
                        <span className="mono mobile-idx">{item.idx}</span>
                        <span>{item.label}</span>
                      </span>
                      <span className="mobile-beam" aria-hidden="true" />
                    </NavLink>
                  ))}
                  <a href={REPO_URL} target="_blank" rel="noreferrer" className="mobile-gh">
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 12 }}>
                      <span className="mono mobile-idx">GH</span>
                      <span>GitHub repository</span>
                    </span>
                    <ArrowUpRight size={15} aria-hidden="true" />
                  </a>
                </nav>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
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
