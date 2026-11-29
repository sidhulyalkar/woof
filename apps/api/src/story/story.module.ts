import { Module } from '@nestjs/common';
import { HouseholdsModule } from '../households/households.module';
import { StoryVoiceController, StoryVoiceService } from './story-voice';
import { StoryController } from './story.controller';
import { StoryEnabledGuard } from './story-enabled.guard';
import { StoryService } from './story.service';

@Module({
  imports: [HouseholdsModule],
  controllers: [StoryController, StoryVoiceController],
  providers: [StoryService, StoryEnabledGuard, StoryVoiceService],
  exports: [StoryService],
})
export class StoryModule {}
