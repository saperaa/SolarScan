import { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { MotionConfig } from 'framer-motion';
import { Layout } from './components/Layout';
import { HomePage } from './pages/HomePage';

const DemoPage = lazy(() =>
  import('./pages/DemoPage').then((m) => ({ default: m.DemoPage })),
);
const HowItWorksPage = lazy(() =>
  import('./pages/HowItWorksPage').then((m) => ({ default: m.HowItWorksPage })),
);
const ResultsPage = lazy(() =>
  import('./pages/ResultsPage').then((m) => ({ default: m.ResultsPage })),
);
const TeamPage = lazy(() =>
  import('./pages/TeamPage').then((m) => ({ default: m.TeamPage })),
);

function RouteFallback() {
  return (
    <div className="wrap" style={{ padding: '64px 0', color: 'var(--text-muted)' }}>
      <span className="mono">Loading view…</span>
    </div>
  );
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<HomePage />} />
            <Route
              path="demo"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <DemoPage />
                </Suspense>
              }
            />
            <Route
              path="how-it-works"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <HowItWorksPage />
                </Suspense>
              }
            />
            <Route
              path="results"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <ResultsPage />
                </Suspense>
              }
            />
            <Route
              path="team"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <TeamPage />
                </Suspense>
              }
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </MotionConfig>
  );
}
