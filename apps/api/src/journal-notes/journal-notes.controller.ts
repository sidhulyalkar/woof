import { Body, Controller, Delete, Get, Header, Param, ParseUUIDPipe, Post, Query, Request, UseGuards } from '@nestjs/common';
import { randomUUID } from 'node:crypto';
import type { AuthenticatedRequest } from '../auth/authenticated-request';
import { JwtAuthGuard } from '../auth/guards/jwt-auth.guard';
import { StoryEnabledGuard } from '../story/story-enabled.guard';
import { CreateJournalNoteDto, ListJournalNotesDto } from './journal-notes.dto';
import { JournalNotesService } from './journal-notes.service';

@Controller('journal/notes')
@UseGuards(JwtAuthGuard, StoryEnabledGuard)
export class JournalNotesController {
  constructor(private readonly notes: JournalNotesService) {}

  @Get('request-id')
  @Header('Cache-Control', 'no-store')
  requestId() {
    return { requestId: randomUUID() };
  }

  @Post()
  create(@Request() req: AuthenticatedRequest, @Body() dto: CreateJournalNoteDto) {
    return this.notes.create(req.user.sub, dto);
  }

  @Get()
  list(@Request() req: AuthenticatedRequest, @Query() dto: ListJournalNotesDto) {
    return this.notes.list(req.user.sub, dto);
  }

  @Delete(':id')
  remove(@Request() req: AuthenticatedRequest, @Param('id', ParseUUIDPipe) id: string) {
    return this.notes.remove(req.user.sub, id);
  }
}
