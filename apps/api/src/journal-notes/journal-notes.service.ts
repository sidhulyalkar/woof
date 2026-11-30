import { BadRequestException, ConflictException, Injectable, NotFoundException } from '@nestjs/common';
import { Prisma } from '@woof/database';
import { createHash } from 'node:crypto';
import { PrismaService } from '../prisma/prisma.service';
import { CreateJournalNoteDto, ListJournalNotesDto } from './journal-notes.dto';

const select = {
  id: true,
  petId: true,
  text: true,
  source: true,
  occurredAt: true,
  createdAt: true,
} satisfies Prisma.JournalNoteSelect;

@Injectable()
export class JournalNotesService {
  constructor(private readonly prisma: PrismaService) {}

  private async requirePet(ownerId: string, petId: string) {
    const pet = await this.prisma.pet.findFirst({
      where: { id: petId, ownerId },
      select: { id: true },
    });
    if (!pet) throw new NotFoundException('Dog not found');
  }

  async create(ownerId: string, dto: CreateJournalNoteDto) {
    await this.requirePet(ownerId, dto.petId);
    const text = dto.text.trim();
    if (!text) throw new BadRequestException('Write or review a note before saving');
    const requestId = dto.requestId.toLowerCase();
    const suppliedTime = dto.occurredAt ? new Date(dto.occurredAt) : null;
    if (suppliedTime && !Number.isFinite(suppliedTime.getTime())) {
      throw new BadRequestException('Invalid observation timestamp');
    }
    const inputDigest = createHash('sha256')
      .update(JSON.stringify([dto.petId, text, dto.source, suppliedTime?.toISOString() ?? null]))
      .digest('hex');
    const now = new Date();
    const occurredAt = suppliedTime && suppliedTime <= now ? suppliedTime : now;

    const row = await this.prisma.$transaction(async (tx) => {
      const lockKey = `woof-journal-note:${ownerId}:${requestId}`;
      await tx.$queryRaw<Array<{ acquired: number }>>(Prisma.sql`
        WITH lock_row AS MATERIALIZED (
          SELECT pg_advisory_xact_lock(hashtextextended(${lockKey}, 0))
        )
        SELECT 1::int AS acquired FROM lock_row
      `);
      const revoked = await tx.privateCaptureRevocation.findUnique({
        where: { ownerId_kind_requestId: { ownerId, kind: 'NOTE', requestId } },
        select: { requestId: true },
      });
      if (revoked) throw new ConflictException('Journal request was deleted');
      const existing = await tx.journalNote.findUnique({
        where: { ownerId_requestId: { ownerId, requestId } },
        select: { ...select, inputDigest: true },
      });
      if (existing) return existing;
      return tx.journalNote.create({
        data: {
          ownerId,
          petId: dto.petId,
          requestId,
          inputDigest,
          text,
          source: dto.source,
          occurredAt,
        },
        select: { ...select, inputDigest: true },
      });
    });
    if (row.inputDigest !== inputDigest) {
      throw new ConflictException('Journal request was already used for a different note');
    }
    return {
      id: row.id,
      petId: row.petId,
      text: row.text,
      source: row.source,
      occurredAt: row.occurredAt,
      createdAt: row.createdAt,
      visibility: 'PRIVATE' as const,
    };
  }

  async list(ownerId: string, dto: ListJournalNotesDto) {
    await this.requirePet(ownerId, dto.petId);
    const scope = { ownerId, petId: dto.petId };
    const anchor = dto.cursor
      ? await this.prisma.journalNote.findFirst({
          where: { ...scope, id: dto.cursor },
          select: { id: true, occurredAt: true },
        })
      : null;
    if (dto.cursor && !anchor) throw new NotFoundException('Journal cursor not found');

    const rows = await this.prisma.journalNote.findMany({
      where: {
        ...scope,
        ...(anchor
          ? {
              OR: [
                { occurredAt: { lt: anchor.occurredAt } },
                { occurredAt: anchor.occurredAt, id: { lt: anchor.id } },
              ],
            }
          : {}),
      },
      orderBy: [{ occurredAt: 'desc' }, { id: 'desc' }],
      take: 51,
      select,
    });
    const notes = rows.slice(0, 50);
    return { notes, nextCursor: rows.length > 50 ? notes[49].id : null };
  }

  async remove(ownerId: string, id: string) {
    return this.prisma.$transaction(async (tx) => {
      const note = await tx.journalNote.findFirst({
        where: { ownerId, id },
        select: { requestId: true },
      });
      if (!note) throw new NotFoundException('Journal note not found');
      const lockKey = `woof-journal-note:${ownerId}:${note.requestId}`;
      await tx.$queryRaw<Array<{ acquired: number }>>(Prisma.sql`
        WITH lock_row AS MATERIALIZED (
          SELECT pg_advisory_xact_lock(hashtextextended(${lockKey}, 0))
        )
        SELECT 1::int AS acquired FROM lock_row
      `);
      const result = await tx.journalNote.deleteMany({ where: { ownerId, id } });
      if (!result.count) throw new NotFoundException('Journal note not found');
      const identity = { ownerId, kind: 'NOTE', requestId: note.requestId };
      await tx.privateCaptureRevocation.upsert({
        where: { ownerId_kind_requestId: identity },
        create: identity,
        update: {},
      });
      return { deleted: true };
    });
  }
}
