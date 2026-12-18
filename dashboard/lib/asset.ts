import fs from 'fs';
import path from 'path';

/**
 * Chart PNGs live in dashboard/public/assets/*.png (added by the
 * dashboard-assets PR) and are served at /assets/*.png. We check existence on
 * disk at request time so pages never render broken <img> tags when the assets
 * PR has not landed yet.
 */
export function assetExists(name: string): boolean {
  try {
    return fs.existsSync(path.join(process.cwd(), 'public', 'assets', name));
  } catch {
    return false;
  }
}

export function assetUrl(name: string): string {
  return `/assets/${name}`;
}
