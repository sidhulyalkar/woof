'use client';

import Link from 'next/link';
import { BottomNav } from '@/components/bottom-nav';
import { PrivateJournalNotes } from '@/components/private-journal-notes';
import { useAuthStore } from '@/lib/stores/auth-store';

export default function PrivateNotesPage() {
  const ownerId = useAuthStore((state) => state.user?.id);
  const token = useAuthStore((state) => state.token);
  return (
    <main id="main-content" className="mx-auto min-h-screen max-w-xl space-y-5 px-4 pb-28 pt-5">
      <Link href="/journey" className="text-sm font-medium text-primary">
        Back to Story
      </Link>
      <header>
        <p className="eyebrow">Only for you</p>
        <h1 className="text-2xl font-bold tracking-tight">Private journal</h1>
      </header>
      {ownerId && token ? (
        <PrivateJournalNotes key={ownerId + ':' + token} ownerId={ownerId} token={token} />
      ) : (
        <p className="text-sm">Sign in to keep your private observations.</p>
      )}
      <BottomNav />
    </main>
  );
}
