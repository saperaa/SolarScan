import { useState } from 'react';
import { Copy, Check, ArrowUpRight } from 'lucide-react';
import {
  PVEL_AD_BIBTEX,
  PVEL_AD_CITATION,
  REPO_URL,
  TEAM_MEMBERS,
} from '../lib/team';

export function TeamPage() {
  const [copied, setCopied] = useState<'plain' | 'bibtex' | null>(null);

  const handleCopy = async (kind: 'plain' | 'bibtex', text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(kind);
      window.setTimeout(() => setCopied(null), 2400);
    } catch {
      // Clipboard API unavailable
    }
  };

  return (
    <div>
      <header className="page-header">
        <div
          className="wrap"
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'flex-end',
            gap: 20,
          }}
        >
          <div>
            <h1 className="page-title">Team &amp; dataset citation.</h1>
            <p className="page-lead">
              Four CSE281 Digital Image Processing students at Alamein International University,
              spanning six work packages as specified in <code className="mono">docs/roles.md</code>.
            </p>
          </div>

          <a href={REPO_URL} target="_blank" rel="noreferrer" className="btn btn-primary">
            Repository on GitHub
            <ArrowUpRight size={15} aria-hidden="true" />
          </a>
        </div>
      </header>

      <div className="wrap" style={{ paddingBottom: 64 }}>
        <section className="dossier-grid" aria-label="Team members">
          {TEAM_MEMBERS.map((member) => (
            <article key={member.github} className="dossier-card">
              <div className="dossier-head">
                <div>
                  <h2 style={{ margin: '0 0 4px', fontSize: 22, fontWeight: 800, letterSpacing: '-0.025em' }}>
                    {member.name}
                  </h2>
                  <a
                    href={member.githubUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="mono"
                    style={{
                      fontSize: 12.5,
                      fontWeight: 700,
                      color: 'var(--cobalt)',
                      textDecoration: 'none',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 4,
                    }}
                  >
                    {member.github}
                    <ArrowUpRight size={13} aria-hidden="true" />
                  </a>
                </div>

                <div style={{ display: 'flex', gap: 6 }}>
                  {member.roles.map((r) => (
                    <span key={r.number} className="stamp stamp-cobalt">
                      R{r.number}
                    </span>
                  ))}
                </div>
              </div>

              <div className="dossier-body">
                {member.roles.map((role) => (
                  <div key={role.number} className="role-block">
                    <strong style={{ fontSize: 15.5, color: 'var(--ink)' }}>
                      Role {role.number} — {role.title}
                    </strong>
                    <div style={{ fontSize: 13.5, color: 'var(--ink-secondary)' }}>
                      <span style={{ fontWeight: 600, color: 'var(--ink-muted)' }}>Owns: </span>
                      <span className="mono" style={{ fontSize: 12 }}>
                        {role.files.join(', ')}
                      </span>
                    </div>
                    <div style={{ fontSize: 13.5, color: 'var(--ink-secondary)' }}>
                      <span style={{ fontWeight: 600, color: 'var(--ink-muted)' }}>
                        NumPy implementations:{' '}
                      </span>
                      {role.numpyImplementations.join(' / ')}
                    </div>
                    <div style={{ fontSize: 13.5, color: 'var(--ink-secondary)' }}>
                      <span style={{ fontWeight: 600, color: 'var(--ink-muted)' }}>
                        Main experiment:{' '}
                      </span>
                      {role.mainExperiment}
                    </div>
                  </div>
                ))}
              </div>
            </article>
          ))}
        </section>

        {/* PVEL-AD Citation & Academic Licence */}
        <section className="cite-plate" aria-labelledby="citation-heading">
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              alignItems: 'baseline',
              gap: 14,
            }}
          >
            <h2 id="citation-heading" className="band-title">
              PVEL-AD dataset citation
            </h2>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              <button
                type="button"
                className="btn btn-plate btn-sm"
                onClick={() => handleCopy('plain', PVEL_AD_CITATION)}
              >
                {copied === 'plain' ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                {copied === 'plain' ? 'Copied' : 'Copy citation'}
              </button>
              <button
                type="button"
                className="btn btn-plate btn-sm"
                onClick={() => handleCopy('bibtex', PVEL_AD_BIBTEX)}
              >
                {copied === 'bibtex' ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                {copied === 'bibtex' ? 'Copied' : 'Copy BibTeX'}
              </button>
            </div>
          </div>

          <p style={{ margin: 0, fontSize: 15, color: 'var(--ink-secondary)', maxWidth: '74ch' }}>
            {PVEL_AD_CITATION}
          </p>

          <pre className="cite-pre">{PVEL_AD_BIBTEX}</pre>

          <p style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-muted)', maxWidth: '76ch' }}>
            PVEL-AD (36,543 near-infrared polycrystalline EL images; 8 in-scope defect classes) is
            provided for academic and research use under a signed request form. Raw dataset files
            are never stored in git or redistributed on this site; only approved{' '}
            <code className="mono">dev.txt</code> sample cells appear in the live demo.
          </p>

          <div className="sr-only" role="status" aria-live="polite">
            {copied ? `Copied ${copied} citation to clipboard.` : ''}
          </div>
        </section>
      </div>
    </div>
  );
}
