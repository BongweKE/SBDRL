'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';

const LINKS = [
  { href: '/', label: 'Story' },
  { href: '/eda', label: 'EDA' },
  { href: '/model', label: 'Model' },
  { href: '/evaluations', label: 'Evaluations' },
  { href: '/xai', label: 'XAI' },
  { href: '/live', label: 'Live' },
  { href: '/transfer', label: 'Transfer' },
  { href: '/simulate', label: 'Simulate' },
];

export default function Nav() {
  const pathname = usePathname();
  return (
    <nav className="nav-links" aria-label="Primary">
      {LINKS.map((l) => {
        const active = l.href === '/' ? pathname === '/' : pathname.startsWith(l.href);
        return (
          <Link key={l.href} href={l.href} className={active ? 'active' : ''} aria-current={active ? 'page' : undefined}>
            {l.label}
          </Link>
        );
      })}
    </nav>
  );
}
