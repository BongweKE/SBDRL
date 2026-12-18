import { NextRequest } from 'next/server';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

const ALLOWED = new Set(['ES', 'NQ', 'GC', 'SI']);

/**
 * GET /api/live?symbol=ES
 * Proxies to process.env.LIVE_ENDPOINT + '?symbol=' + symbol.
 * Returns 503 {error} when LIVE_ENDPOINT is not configured.
 */
export async function GET(req: NextRequest) {
  const symbol = (req.nextUrl.searchParams.get('symbol') ?? 'ES').toUpperCase();
  if (!ALLOWED.has(symbol)) {
    return Response.json({ error: `invalid symbol '${symbol}' — expected one of ${[...ALLOWED].join(', ')}` }, { status: 400 });
  }

  const endpoint = process.env.LIVE_ENDPOINT;
  if (!endpoint) {
    return Response.json(
      { error: 'LIVE_ENDPOINT is not configured on this server — live feed disabled' },
      { status: 503 },
    );
  }

  const sep = endpoint.includes('?') ? '&' : '?';
  const url = `${endpoint}${sep}symbol=${encodeURIComponent(symbol)}`;

  try {
    const upstream = await fetch(url, { cache: 'no-store' });
    const body = await upstream.text();
    return new Response(body, {
      status: upstream.status,
      headers: {
        'content-type': upstream.headers.get('content-type') ?? 'application/json',
        'cache-control': 'no-store',
      },
    });
  } catch {
    return Response.json({ error: 'upstream live endpoint unreachable' }, { status: 502 });
  }
}
