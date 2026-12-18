import fs from 'fs';
import path from 'path';

/**
 * Transfer-analysis contract for dashboard/public/data/transfer.json
 * (produced by a separate PR). Read at request time; falls back to
 * transfer.stub.json, then to an embedded "analysis in progress" stub, so the
 * build and the /transfer page never fail when the real file is absent.
 *
 * Expected shape:
 * {
 *   generated_at,
 *   sim: {
 *     account_start, risk_per_trade,
 *     symbols: { SYM: { final_equity, total_R, n_trades, win_rate,
 *       expectancy_R, max_dd_R,
 *       per_year: [{year, pnl, trades, win_rate}],
 *       per_month: [...], per_week: [...] } },
 *   },
 *   seasonality: { by_dow: [...], by_month: [...], by_week_of_month: [...], by_killzone: [...] }
 * }
 * Charts referenced from /assets/transfer-*.png.
 */

export interface TransferSymbolStat {
  final_equity?: number;
  total_R?: number;
  n_trades?: number;
  win_rate?: number;
  expectancy_R?: number;
  max_dd_R?: number;
  per_year?: Record<string, unknown>[];
  per_month?: Record<string, unknown>[];
  per_week?: Record<string, unknown>[];
  [k: string]: unknown;
}

export interface TransferSim {
  account_start?: number;
  risk_per_trade?: number;
  symbols?: Record<string, TransferSymbolStat>;
  [k: string]: unknown;
}

export interface TransferData {
  generated_at?: string | null;
  sim?: TransferSim;
  seasonality?: Record<string, Record<string, unknown>[] | undefined>;
  note?: string;
  [k: string]: unknown;
}

/** Embedded fallback: signals "analysis in progress" when no file is present. */
export const TRANSFER_STUB: TransferData = {
  generated_at: null,
  note: 'Zero-shot transfer analysis in progress — awaiting dashboard/public/data/transfer.json and /assets/transfer-*.png',
};

function readJsonIfExists(file: string): TransferData | null {
  try {
    const p = path.join(process.cwd(), 'public', 'data', file);
    if (!fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, 'utf8')) as TransferData;
  } catch {
    return null;
  }
}

export function getTransfer(): TransferData {
  return readJsonIfExists('transfer.json') ?? readJsonIfExists('transfer.stub.json') ?? TRANSFER_STUB;
}

/** True when real transfer data (with at least one symbol) is available. */
export function hasTransferData(t: TransferData): boolean {
  return !!t.sim && !!t.sim.symbols && Object.keys(t.sim.symbols).length > 0;
}
