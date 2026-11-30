import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Alert, KeyboardAvoidingView, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import type { StackScreenProps } from '@react-navigation/stack';
import type { RootStackParamList } from '../navigation/AppNavigator';
import { useAuth } from '../contexts/AuthContext';
import { bindNativeJournal, type JournalPet, type NoteInput, type PrivateNote } from '../api/private-journal';
import { colors } from '../theme/tokens';

type Props = StackScreenProps<RootStackParamList, 'PrivateJournal'>;
type Journal = Awaited<ReturnType<typeof bindNativeJournal>>;

export default function PrivateJournalScreen({ route, navigation }: Props) {
  const { user } = useAuth();
  return user ? <JournalBody key={user.id} ownerId={user.id} preferredPetId={route.params?.preferredPetId} navigation={navigation} />
    : <Text>Sign in to open your private journal.</Text>;
}

function JournalBody({ ownerId, preferredPetId, navigation }: { ownerId: string; preferredPetId?: string; navigation: Props['navigation'] }) {
  const [pets, setPets] = useState<JournalPet[]>([]);
  const [petId, setPetId] = useState('');
  const [draft, setDraft] = useState('');
  const [pending, setPending] = useState<NoteInput | null>(null);
  const [notes, setNotes] = useState<PrivateNote[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [listBusy, setListBusy] = useState(false);
  const [listFailed, setListFailed] = useState(false);
  const [message, setMessage] = useState('');
  const [revision, setRevision] = useState(0);
  const session = useRef<Journal | null>(null);
  const generation = useRef(0);
  const listGeneration = useRef(0);
  const working = useRef(false);
  const live = useRef(false);
  const allowLeave = useRef(false);

  useEffect(() => {
    live.current = true;
    const epoch = ++generation.current;
    const active = () => live.current && generation.current === epoch;
    session.current = null;
    setReady(false);
    setPets([]);
    setPetId('');
    setNotes([]);
    setCursor(null);
    setMessage('');
    void (async () => {
      try {
        const api = await bindNativeJournal(ownerId, active);
        const rows = await api.pets();
        if (!active()) return;
        session.current = api;
        setPets(rows);
        setPetId(preferredPetId ? rows.find((pet) => pet.id === preferredPetId)?.id ?? '' : rows.length === 1 ? rows[0].id : '');
        setReady(true);
      } catch {
        if (active()) setMessage('Private journal unavailable. Retry when connected.');
      }
    })();
    return () => { live.current = false; generation.current += 1; listGeneration.current += 1; session.current = null; };
  }, [ownerId, preferredPetId, revision]);

  const load = useCallback(async (scope: string, after?: string) => {
    const api = session.current;
    const request = ++listGeneration.current;
    if (!api || !scope) return;
    setListBusy(true);
    setListFailed(false);
    if (!after) { setNotes([]); setCursor(null); }
    try {
      const page = await api.list(scope, after);
      if (!live.current || session.current !== api || listGeneration.current !== request) return;
      setNotes((prior) => after ? [...new Map([...prior, ...page.notes].map((note) => [note.id, note])).values()] : page.notes);
      setCursor(page.nextCursor);
    } catch {
      if (live.current && session.current === api && listGeneration.current === request) setListFailed(true);
    } finally {
      if (live.current && session.current === api && listGeneration.current === request) setListBusy(false);
    }
  }, []);
  useEffect(() => { void load(petId); return () => { listGeneration.current += 1; }; }, [petId, load]);

  useEffect(() => navigation.addListener('beforeRemove', (event) => {
    if (allowLeave.current || (!draft.trim() && !pending && !working.current)) return;
    event.preventDefault();
    if (working.current) return;
    Alert.alert('Leave this note?', 'Unsaved text is not stored on this device. A previous save may have succeeded; check the journal before creating a new note.', [
      { text: 'Stay', style: 'cancel' },
      { text: 'Leave', style: 'destructive', onPress: () => { allowLeave.current = true; navigation.dispatch(event.data.action); } },
    ]);
  }), [navigation, draft, pending]);

  async function save() {
    const api = session.current;
    if (!api || working.current || !petId || !draft.trim() || draft.length > 4000 || !pets.some((pet) => pet.id === petId)) return;
    working.current = true;
    setBusy(true);
    setMessage('');
    try {
      const input = pending ?? { petId, text: draft.trim(), source: 'TYPED' as const, occurredAt: new Date().toISOString(), requestId: await api.requestId() };
      if (!live.current || session.current !== api) return;
      setPending(input);
      await api.save(input);
      if (!live.current || session.current !== api) return;
      setPending(null); setDraft(''); setMessage('Private note saved.');
      await load(petId);
    } catch {
      if (live.current && session.current === api) setMessage('Save not confirmed. Retry the same note; check your connection.');
    } finally {
      working.current = false;
      if (live.current && session.current === api) setBusy(false);
    }
  }

  function discard() {
    if (working.current) return;
    Alert.alert('Clear this draft?', 'If a save was interrupted, the note may already be in your journal.', [
      { text: 'Keep editing', style: 'cancel' },
      { text: 'Clear', style: 'destructive', onPress: () => {
        setDraft(''); setPending(null); setMessage('Check your journal for any earlier save.'); void load(petId);
      } },
    ]);
  }

  function remove(note: PrivateNote) {
    if (working.current || pending || note.petId !== petId) return;
    const api = session.current;
    if (!api) return;
    Alert.alert('Delete this private note?', 'This cannot be undone.', [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Delete', style: 'destructive', onPress: () => {
        if (working.current || session.current !== api || !live.current) return;
        working.current = true; setBusy(true);
        void (async () => {
          try {
            await api.remove(note.id);
            if (live.current && session.current === api) { setMessage('Note deleted.'); await load(petId); }
          } catch {
            if (live.current && session.current === api) setMessage('Deletion not confirmed. Refresh your notes.');
          } finally {
            working.current = false;
            if (live.current && session.current === api) setBusy(false);
          }
        })();
      } },
    ]);
  }

  const blocked = busy || Boolean(pending);
  return (
    <KeyboardAvoidingView style={styles.screen} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
      <ScrollView contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
        <Text style={styles.title}>Keep a little moment</Text>
        <Text style={styles.muted}>Only you can see these notes. They do not change training scores. Saving requires a connection.</Text>
        {!ready && (message ? <Pressable accessibilityRole="button" style={styles.button} onPress={() => setRevision((n) => n + 1)}><Text style={styles.buttonText}>Retry connection</Text></Pressable> : <ActivityIndicator />)}
        {ready && pets.length === 0 && <Text style={styles.muted}>Add an owned dog to start a journal.</Text>}
        <View style={styles.row}>
          {pets.map((pet) => <Pressable key={pet.id} accessibilityRole="button" accessibilityState={{ selected: petId === pet.id, disabled: blocked || Boolean(draft.trim()) }} disabled={blocked || Boolean(draft.trim())} onPress={() => { if (working.current || pending || draft.trim() || pet.id === petId) return; listGeneration.current += 1; setNotes([]); setCursor(null); setPetId(pet.id); }} style={[styles.chip, petId === pet.id && styles.selected]}><Text>{pet.name}</Text></Pressable>)}
        </View>
        {ready && !petId && pets.length > 0 && <Text>Choose a dog first.</Text>}
        {petId !== '' && <>
          <TextInput accessibilityLabel="Private observation" multiline maxLength={4000} editable={!blocked} value={draft} onChangeText={setDraft} style={styles.input} placeholder="What happened today?" />
          <Text style={styles.muted}>{draft.length}/4000 characters</Text>
          <Pressable accessibilityRole="button" accessibilityState={{ disabled: busy || !draft.trim() }} disabled={busy || !draft.trim()} onPress={() => void save()} style={[styles.button, (busy || !draft.trim()) && styles.disabled]}><Text style={styles.buttonText}>{busy ? 'Working…' : pending ? 'Retry same note' : 'Save private note'}</Text></Pressable>
          {draft !== '' && !busy && <Pressable accessibilityRole="button" onPress={discard}><Text style={styles.link}>{pending ? 'Stop retrying' : 'Clear draft'}</Text></Pressable>}
          <View style={styles.row}><Text style={styles.heading}>Your private notes</Text><Pressable accessibilityRole="button" disabled={listBusy || busy} onPress={() => void load(petId)}><Text style={styles.link}>Refresh</Text></Pressable></View>
          {listBusy && <ActivityIndicator />}
          {listFailed && <Text accessibilityRole="alert">Notes unavailable. Refresh to try again.</Text>}
          {!listBusy && !listFailed && notes.length === 0 && <Text style={styles.muted}>No notes yet.</Text>}
          {notes.map((note) => <View key={note.id} style={styles.card}><Text style={styles.muted}>{new Date(note.occurredAt).toLocaleString()} · {note.source === 'VOICE_REVIEWED' ? 'Voice-reviewed' : 'Written'}</Text><Text style={styles.note}>{note.text}</Text><Pressable accessibilityRole="button" disabled={blocked} onPress={() => remove(note)}><Text style={styles.link}>Delete note</Text></Pressable></View>)}
          {cursor && <Pressable accessibilityRole="button" disabled={listBusy || busy} onPress={() => void load(petId, cursor)}><Text style={styles.link}>Load older notes</Text></Pressable>}
        </>}
        {message !== '' && <Text accessibilityRole="alert" style={styles.muted}>{message}</Text>}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.gray[50] }, content: { padding: 20, gap: 14 },
  title: { fontSize: 26, fontWeight: '700', color: colors.gray[900] }, heading: { fontSize: 18, fontWeight: '700', color: colors.gray[900] },
  muted: { fontSize: 13, color: colors.gray[600] }, row: { flexDirection: 'row', flexWrap: 'wrap', gap: 10, alignItems: 'center' },
  chip: { padding: 12, borderRadius: 20, backgroundColor: colors.gray[200] }, selected: { backgroundColor: colors.primary[200] },
  input: { minHeight: 120, textAlignVertical: 'top', borderWidth: 1, borderColor: colors.gray[300], borderRadius: 14, backgroundColor: '#fff', padding: 14, fontSize: 16 },
  button: { backgroundColor: colors.primary[700], borderRadius: 12, padding: 14, alignItems: 'center' }, buttonText: { color: '#fff', fontWeight: '700' },
  disabled: { opacity: 0.5 }, link: { color: colors.primary[700], fontWeight: '600', paddingVertical: 8 },
  card: { backgroundColor: '#fff', padding: 14, borderRadius: 14, gap: 8 }, note: { color: colors.gray[900], fontSize: 15, lineHeight: 22 },
});
