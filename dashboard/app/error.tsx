'use client';

import { useEffect } from 'react';

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">Something went wrong</p>
        <h1>This page failed to render</h1>
        <p className="lede">
          The dashboard hit an unexpected error. You can retry, or head back to the story page.
        </p>
        <div className="btn-row">
          <button className="btn primary" onClick={() => reset()}>
            Try again
          </button>
          <a className="btn" href="/" style={{ display: 'inline-block', textDecoration: 'none' }}>
            Back to Story
          </a>
        </div>
        {error.digest && <p className="muted small">error digest: {error.digest}</p>}
      </div>
    </div>
  );
}
