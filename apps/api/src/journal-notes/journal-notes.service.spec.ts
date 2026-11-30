import { PrismaService } from '../prisma/prisma.service';
import { JournalNotesService } from './journal-notes.service';

const dto = {
  petId: 'pet-1',
  requestId: '11111111-1111-4111-8111-111111111111',
  text: '  Returned on my recall cue.  ',
  source: 'VOICE_REVIEWED' as const,
};

function harness() {
  let saved: Record<string, unknown> | undefined;
  const prisma = {
    $queryRaw: jest.fn().mockResolvedValue([{ acquired: 1 }]),
    $transaction: jest.fn().mockImplementation((fn: (tx: unknown) => unknown) => fn(prisma)),
    pet: { findFirst: jest.fn().mockResolvedValue({ id: 'pet-1' }) },
    privateCaptureRevocation: {
      findUnique: jest.fn().mockResolvedValue(null),
      upsert: jest.fn().mockResolvedValue({}),
    },
    journalNote: {
      findUnique: jest.fn().mockImplementation(() => Promise.resolve(saved ?? null)),
      create: jest.fn().mockImplementation(({ data }) => {
        saved = { ...data, id: 'note-1', createdAt: new Date() };
        return Promise.resolve(saved);
      }),
      findFirst: jest.fn().mockResolvedValue(null),
      findMany: jest.fn().mockResolvedValue([]),
      deleteMany: jest.fn().mockResolvedValue({ count: 1 }),
    },
  };
  return { prisma, service: new JournalNotesService(prisma as unknown as PrismaService) };
}

describe('JournalNotesService', () => {
  it('requires a real owned pet before saving', async () => {
    const { prisma, service } = harness();
    prisma.pet.findFirst.mockResolvedValue(null);
    await expect(service.create('owner-1', dto)).rejects.toThrow('Dog not found');
    expect(prisma.journalNote.create).not.toHaveBeenCalled();
  });

  it('replays the same reviewed note and rejects conflicting request reuse', async () => {
    const { service, prisma } = harness();
    const first = await service.create('owner-1', dto);
    const second = await service.create('owner-1', dto);
    expect(first).toEqual(second);
    expect(first.text).toBe('Returned on my recall cue.');
    expect(first.visibility).toBe('PRIVATE');
    expect(first).not.toHaveProperty('inputDigest');
    expect(prisma.journalNote.create).toHaveBeenCalledTimes(1);
    expect(prisma.$queryRaw).toHaveBeenCalledTimes(2);
    expect(prisma.journalNote.findUnique).toHaveBeenCalledWith(
      expect.objectContaining({
        where: { ownerId_requestId: { ownerId: 'owner-1', requestId: dto.requestId } },
      })
    );
    await expect(service.create('owner-1', { ...dto, text: 'Different' })).rejects.toThrow(
      'different note'
    );
  });

  it('rejects blank notes without creating a record', async () => {
    const { service, prisma } = harness();
    await expect(service.create('owner-1', { ...dto, text: '   ' })).rejects.toThrow('before saving');
    expect(prisma.journalNote.create).not.toHaveBeenCalled();
  });

  it('scopes list and cursor lookup to the authenticated owner and selected dog', async () => {
    const { service, prisma } = harness();
    await service.list('owner-1', { petId: 'pet-1' });
    expect(prisma.journalNote.findMany).toHaveBeenCalledWith(expect.objectContaining({
      where: { ownerId: 'owner-1', petId: 'pet-1' },
      take: 51,
    }));
    await expect(service.list('owner-1', { petId: 'pet-1', cursor: 'foreign' })).rejects.toThrow(
      'cursor not found'
    );
    expect(prisma.journalNote.findFirst).toHaveBeenCalledWith(expect.objectContaining({
      where: { ownerId: 'owner-1', petId: 'pet-1', id: 'foreign' },
    }));
  });

  it('deletes only an owned note and hides foreign note existence', async () => {
    const { service, prisma } = harness();
    await expect(service.remove('owner-1', 'other-note')).rejects.toThrow('Journal note not found');
    expect(prisma.journalNote.findFirst).toHaveBeenCalledWith({
      where: { ownerId: 'owner-1', id: 'other-note' },
      select: { requestId: true },
    });
    expect(prisma.journalNote.deleteMany).not.toHaveBeenCalled();
    expect(prisma.privateCaptureRevocation.upsert).not.toHaveBeenCalled();
  });

  it('revokes a deleted note request without retaining note content', async () => {
    const { service, prisma } = harness();
    prisma.journalNote.findFirst.mockResolvedValueOnce({ requestId: dto.requestId });
    await expect(service.remove('owner-1', 'note-1')).resolves.toEqual({ deleted: true });
    const identity = { ownerId: 'owner-1', kind: 'NOTE', requestId: dto.requestId };
    expect(prisma.privateCaptureRevocation.upsert).toHaveBeenCalledWith({
      where: { ownerId_kind_requestId: identity },
      create: identity,
      update: {},
    });
    prisma.privateCaptureRevocation.findUnique.mockResolvedValueOnce({ requestId: dto.requestId });
    await expect(service.create('owner-1', dto)).rejects.toThrow('request was deleted');
    expect(prisma.journalNote.create).not.toHaveBeenCalled();
  });
});
