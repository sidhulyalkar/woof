import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  FlatList,
  Image,
  Platform,
  Pressable,
  SafeAreaView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import type { StackScreenProps } from '@react-navigation/stack';
import type { RootStackParamList } from '../navigation/AppNavigator';
import { nativeMediaLibraryApi, type NativeMediaAsset } from '../api/media-library';
import { petsApi } from '../api/pets';
import {
  keepAppleMediaPrivately,
  pickApplePetMedia,
  sharePrivateMediaOnApple,
  type AppleMediaBatch,
} from '../media/apple-media-adapter';
import { createUploadBatch, uploadProgress } from '../media/private-upload-batch';
import type { OwnedPet } from '../api/pets';
import { useAuth } from '../contexts/AuthContext';

type Props = StackScreenProps<RootStackParamList, 'Library'>;

export default function MediaLibraryScreen({ route }: Props) {
  const preferredPetId = route.params?.preferredPetId;
  const { user } = useAuth();
  const ownerId = user?.id;
  const [pets, setPets] = useState<OwnedPet[]>([]);
  const [petId, setPetId] = useState('');
  const [assets, setAssets] = useState<NativeMediaAsset[]>([]);
  const [loading, setLoading] = useState(true);
  const [working, setWorking] = useState(false);
  const [assetsScope, setAssetsScope] = useState('');
  const [refreshing, setRefreshing] = useState(false);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [petsError, setPetsError] = useState(false);
  const requestRef = useRef(0);
  const petRequestRef = useRef(0);
  const workingRef = useRef(false);
  const mountedRef = useRef(true);
  const batchRef = useRef<AppleMediaBatch | null>(null);
  const [progress, setProgress] = useState<ReturnType<typeof uploadProgress> | null>(null);
  const canImport = Platform.OS === 'ios' && Boolean(petId) && !working && !progress;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const visibleAssets = assetsScope === petId ? assets : [];

  const refresh = useCallback(async () => {
    const requestId = ++requestRef.current;
    if (!petId) {
      setAssets([]);
      setAssetsScope('');
      setRefreshing(false);
      setLibraryError(null);
      return;
    }
    setRefreshing(true);
    setLibraryError(null);
    try {
      const result = await nativeMediaLibraryApi.library(petId);
      if (requestRef.current !== requestId) return;
      setAssets(result.assets);
      setAssetsScope(petId);
    } catch {
      if (requestRef.current !== requestId) return;
      setAssets([]);
      setAssetsScope('');
      setLibraryError('Your private library could not refresh. Pull down to try again.');
    } finally {
      if (requestRef.current === requestId) setRefreshing(false);
    }
  }, [petId]);

  const loadPets = useCallback(async () => {
    const requestId = ++petRequestRef.current;
    setLoading(true);
    setPetsError(false);
    setPets([]);
    setPetId('');
    try {
      if (!ownerId) throw new Error('No authenticated owner');
      const response = await petsApi.getMine();
      if (!mountedRef.current || requestId !== petRequestRef.current) return;
      const rows = response.pets.filter((pet) => pet.ownerId === ownerId);
      setPets(rows);
      setPetId(
        preferredPetId
          ? (rows.find((pet) => pet.id === preferredPetId)?.id ?? '')
          : (rows.length === 1 ? rows[0].id : '')
      );
    } catch {
      if (!mountedRef.current || requestId !== petRequestRef.current) return;
      setPets([]);
      setPetId('');
      setPetsError(true);
    } finally {
      if (mountedRef.current && requestId === petRequestRef.current) setLoading(false);
    }
  }, [ownerId, preferredPetId]);

  useEffect(() => {
    void loadPets();
    return () => { petRequestRef.current += 1; };
  }, [loadPets]);

  useEffect(() => {
    void refresh();
    return () => {
      requestRef.current += 1;
    };
  }, [refresh]);

  function choosePet(nextPetId: string) {
    if (workingRef.current || batchRef.current || nextPetId === petId || !pets.some((pet) => pet.id === nextPetId)) return;
    requestRef.current += 1;
    setAssets([]);
    setAssetsScope('');
    setLibraryError(null);
    setRefreshing(true);
    setPetId(nextPetId);
  }

  async function resumeBatch(batch: AppleMediaBatch) {
    const active = () => mountedRef.current && batchRef.current === batch;
    const update = () => {
      if (active()) setProgress(uploadProgress(batch));
    };
    update();
    try {
      await keepAppleMediaPrivately(batch, active, update);
      if (!active()) return;
      batchRef.current = null;
      setProgress(null);
      Alert.alert('Saved privately', 'Your selected media was saved to the private library.');
    } catch {
      if (active()) update();
    }
  }

  async function importFromApplePhotos() {
    if (!canImport || workingRef.current || batchRef.current) return;
    workingRef.current = true;
    setWorking(true);
    try {
      const picked = await pickApplePetMedia(20);
      if (!picked.length || !mountedRef.current) return;
      const batch: AppleMediaBatch = createUploadBatch<
        AppleMediaBatch['entries'][number]['item'],
        NonNullable<AppleMediaBatch['entries'][number]['intent']>
      >(petId, picked);
      batchRef.current = batch;
      await resumeBatch(batch);
    } catch {
      if (mountedRef.current) {
        Alert.alert('Could not select media', 'Try choosing your photos or videos again.');
      }
    } finally {
      if (mountedRef.current) await refresh();
      workingRef.current = false;
      if (mountedRef.current) setWorking(false);
    }
  }

  async function retryBatch() {
    const batch = batchRef.current;
    if (!batch || workingRef.current || uploadProgress(batch).blocked) return;
    workingRef.current = true;
    setWorking(true);
    try {
      await resumeBatch(batch);
    } finally {
      if (mountedRef.current) await refresh();
      workingRef.current = false;
      if (mountedRef.current) setWorking(false);
    }
  }

  function discardBatch() {
    if (workingRef.current || !batchRef.current) return;
    Alert.alert(
      'End this import?',
      'Saved items stay in your library. Some items may already be saved. Unfinished items will not be retried. Refresh and check before selecting them again.',
      [
        { text: 'Keep import', style: 'cancel' },
        {
          text: 'End import',
          style: 'destructive',
          onPress: () => {
            batchRef.current = null;
            setProgress(null);
            void refresh();
          },
        },
      ]
    );
  }

  async function share(asset: NativeMediaAsset) {
    try {
      await sharePrivateMediaOnApple(asset);
    } catch {
      Alert.alert('Could not share', 'Refresh your private library and try again.');
    }
  }

  if (loading) {
    return (
      <SafeAreaView style={styles.center}>
        <ActivityIndicator size="large" color="#7c5ce7" />
        <Text style={styles.muted}>Opening your private pet library…</Text>
      </SafeAreaView>
    );
  }

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.header}>
        <View style={styles.headerCopy}>
          <Text style={styles.eyebrow}>PRIVATE PET LIBRARY</Text>
          <Text style={styles.title}>Moments that teach Woof</Text>
          <Text style={styles.subtitle}>Only media you explicitly keep is uploaded.</Text>
        </View>
        <Pressable
          accessibilityRole="button"
          accessibilityLabel="Choose photos and videos from Apple Photos"
          onPress={importFromApplePhotos}
          disabled={!canImport}
          accessibilityState={{ disabled: !canImport, busy: working }}
          style={({ pressed }) => [styles.addButton, pressed && styles.pressed, !canImport && styles.disabled]}
        >
          {working ? <ActivityIndicator color="#fff" /> : <Ionicons name="images" size={20} color="#fff" />}
        </Pressable>
      </View>

      {progress && (
        <View style={styles.importStatus}>
          <Text style={styles.emptyTitle}>
            {progress.saved} of {progress.total} saved privately
          </Text>
          <Text style={styles.muted}>
            {working
              ? 'Saving selected media…'
              : progress.blocked
                ? 'The server did not confirm an upload intent. End this import and check the library.'
                : 'Import paused. Retry the same items without starting over. If the upload expired, end this import and check the library.'}
          </Text>
          {!working && (
            <View style={styles.importActions}>
              {!progress.blocked && (
                <Pressable
                  accessibilityRole="button"
                  style={styles.secondaryButton}
                  onPress={() => void retryBatch()}
                >
                  <Text style={styles.secondaryButtonText}>Resume import</Text>
                </Pressable>
              )}
              <Pressable
                accessibilityRole="button"
                style={styles.secondaryButton}
                onPress={discardBatch}
              >
                <Text style={styles.secondaryButtonText}>End import</Text>
              </Pressable>
            </View>
          )}
        </View>
      )}

      {(pets.length > 1 || (pets.length === 1 && !petId)) && (
        <FlatList
          horizontal
          data={pets}
          keyExtractor={(item) => item.id}
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={styles.petRow}
          renderItem={({ item }) => (
            <Pressable
              onPress={() => choosePet(item.id)}
              disabled={working || Boolean(progress)}
              accessibilityRole="button"
              accessibilityState={{ selected: item.id === petId, disabled: working || Boolean(progress) }}
              style={[styles.petPill, item.id === petId && styles.petPillSelected]}
            >
              <Text style={[styles.petPillText, item.id === petId && styles.petPillTextSelected]}>{item.name}</Text>
            </Pressable>
          )}
        />
      )}

      <FlatList
        data={visibleAssets}
        refreshing={refreshing}
        onRefresh={() => void refresh()}
        keyExtractor={(item) => item.id}
        numColumns={2}
        columnWrapperStyle={visibleAssets.length > 1 ? styles.gridRow : undefined}
        contentContainerStyle={visibleAssets.length ? styles.grid : styles.emptyContainer}
        ListEmptyComponent={
          <View style={styles.empty}>
            <Ionicons name="images-outline" size={34} color="#8b8b96" />
            {petsError ? (
              <>
                <Text style={styles.emptyTitle}>Could not load your dogs</Text>
                <Pressable
                  onPress={() => void loadPets()}
                  style={styles.secondaryButton}
                  accessibilityRole="button"
                >
                  <Text style={styles.secondaryButtonText}>Try again</Text>
                </Pressable>
              </>
            ) : !petId ? (
              <Text style={styles.emptyTitle}>
                {pets.length ? 'Choose a dog first' : 'Add a dog before keeping a moment'}
              </Text>
            ) : refreshing ? (
              <ActivityIndicator color="#7c5ce7" accessibilityRole="progressbar" />
            ) : libraryError ? (
              <Text style={styles.muted} accessibilityRole="alert">
                {libraryError}
              </Text>
            ) : (
              <>
                <Text style={styles.emptyTitle}>No private moments yet</Text>
                <Text style={styles.muted}>
                  Choose a few photos or clips. Woof never scans your full Photos library.
                </Text>
                {Platform.OS === 'ios' && (
                  <Pressable
                    onPress={importFromApplePhotos}
                    disabled={!canImport}
                    accessibilityState={{ disabled: !canImport }}
                    style={[styles.secondaryButton, !canImport && styles.disabled]}
                    accessibilityRole="button"
                  >
                    <Text style={styles.secondaryButtonText}>Choose from Photos</Text>
                  </Pressable>
                )}
              </>
            )}
            {Platform.OS !== 'ios' && (
              <Text style={styles.muted}>Native photo import is currently available on iOS.</Text>
            )}
          </View>
        }
        renderItem={({ item }) => {
          const displayUrl =
            item.thumbnailUrl || item.posterUrl || (item.mediaType === 'image' ? item.url : null);
          return (
            <View style={styles.card}>
              {displayUrl ? (
                <Image source={{ uri: displayUrl }} style={styles.media} resizeMode="cover" />
              ) : (
                <View style={[styles.media, styles.placeholder]}>
                  <Ionicons name={item.mediaType === 'video' ? 'videocam-outline' : 'image-outline'} size={28} color="#8b8b96" />
                </View>
              )}
              <View style={styles.cardFooter}>
                <Text numberOfLines={1} style={styles.filename}>{item.filename}</Text>
                {Platform.OS === 'ios' && (
                  <Pressable
                    onPress={() => void share(item)}
                    hitSlop={10}
                    accessibilityRole="button"
                    accessibilityLabel={`Share ${item.filename}`}
                  >
                    <Ionicons name="share-outline" size={18} color="#5e5e69" />
                  </Pressable>
                )}
              </View>
            </View>
          );
        }}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#fbfaf8' },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 12, backgroundColor: '#fbfaf8' },
  header: { paddingHorizontal: 20, paddingTop: 16, paddingBottom: 12, flexDirection: 'row', alignItems: 'center', gap: 14 },
  headerCopy: { flex: 1 },
  importStatus: { padding: 16, marginHorizontal: 20, marginBottom: 12, backgroundColor: '#fff', borderRadius: 14 },
  importActions: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  eyebrow: { fontSize: 10, fontWeight: '700', letterSpacing: 1.6, color: '#7c5ce7' },
  title: { marginTop: 4, fontSize: 24, fontWeight: '800', color: '#232329' },
  subtitle: { marginTop: 5, fontSize: 13, lineHeight: 18, color: '#71717a' },
  addButton: { width: 48, height: 48, borderRadius: 18, alignItems: 'center', justifyContent: 'center', backgroundColor: '#7c5ce7' },
  disabled: { opacity: 0.5 },
  pressed: { transform: [{ scale: 0.97 }] },
  petRow: { paddingHorizontal: 20, paddingBottom: 12, gap: 8 },
  petPill: { borderWidth: 1, borderColor: '#dedbe7', borderRadius: 999, paddingHorizontal: 14, paddingVertical: 9, backgroundColor: '#fff' },
  petPillSelected: { borderColor: '#7c5ce7', backgroundColor: '#f0ebff' },
  petPillText: { fontSize: 13, fontWeight: '600', color: '#67636f' },
  petPillTextSelected: { color: '#6742d8' },
  grid: { paddingHorizontal: 14, paddingBottom: 110 },
  gridRow: { gap: 10 },
  card: { flex: 1, margin: 5, overflow: 'hidden', borderRadius: 18, backgroundColor: '#fff', borderWidth: 1, borderColor: '#ece9f0' },
  media: { width: '100%', aspectRatio: 1 },
  placeholder: { alignItems: 'center', justifyContent: 'center', backgroundColor: '#f1eff3' },
  cardFooter: { flexDirection: 'row', alignItems: 'center', gap: 8, paddingHorizontal: 10, paddingVertical: 10 },
  filename: { flex: 1, fontSize: 12, color: '#4b4b52' },
  emptyContainer: { flexGrow: 1, paddingHorizontal: 28, paddingBottom: 100 },
  empty: { flex: 1, minHeight: 360, alignItems: 'center', justifyContent: 'center' },
  emptyTitle: { marginTop: 12, fontSize: 18, fontWeight: '700', color: '#2c2c32' },
  muted: { marginTop: 8, maxWidth: 300, textAlign: 'center', fontSize: 13, lineHeight: 19, color: '#777780' },
  secondaryButton: { marginTop: 18, borderRadius: 14, borderWidth: 1, borderColor: '#d8d3e3', backgroundColor: '#fff', paddingHorizontal: 16, paddingVertical: 12 },
  secondaryButtonText: { color: '#6742d8', fontSize: 13, fontWeight: '700' },
});
