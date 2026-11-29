import { Module } from '@nestjs/common';
import { StoryEnabledGuard } from '../story/story-enabled.guard';
import { JournalNotesController } from './journal-notes.controller';
import { JournalNotesService } from './journal-notes.service';

@Module({
  controllers: [JournalNotesController],
  providers: [JournalNotesService, StoryEnabledGuard],
})
export class JournalNotesModule {}
