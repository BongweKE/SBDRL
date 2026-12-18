import { assetExists, assetUrl } from '@/lib/asset';

/**
 * Guarded chart: renders the PNG from /assets only if the file exists on disk
 * (assets land via a separate PR); otherwise shows a muted placeholder.
 */
export default function Chart({
  name,
  alt,
  caption,
}: {
  /** file name under dashboard/public/assets/, e.g. 'eval-gate-waves.png' */
  name: string;
  alt: string;
  caption?: string;
}) {
  if (!assetExists(name)) {
    return (
      <figure className="chart" style={{ margin: 0 }}>
        <div className="chart-missing">
          chart <code>{name}</code> — pending assets PR
        </div>
        {caption && <figcaption>{caption}</figcaption>}
      </figure>
    );
  }
  return (
    <figure className="chart" style={{ margin: 0 }}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={assetUrl(name)} alt={alt} loading="lazy" />
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  );
}
