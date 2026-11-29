import {
  BadRequestException,
  Controller,
  Get,
  Injectable,
  Post,
  ServiceUnavailableException,
  UploadedFile,
  UseGuards,
  UseInterceptors,
} from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { FileInterceptor } from '@nestjs/platform-express';
import { Throttle } from '@nestjs/throttler';
import { JwtAuthGuard } from '../auth/guards/jwt-auth.guard';
import { StoryEnabledGuard } from './story-enabled.guard';

const MAX_BYTES = 4 * 1024 * 1024;
const MODEL = 'ink-whisper';
const API_VERSION = '2026-08-14';

function recordingFormat(bytes: Buffer, mime: string) {
  const type = mime.split(';')[0].toLowerCase();
  if (type === 'audio/webm' && bytes.subarray(0, 4).equals(Buffer.from([0x1a, 0x45, 0xdf, 0xa3]))) {
    return { type, filename: 'note.webm' };
  }
  if (type === 'audio/mp4' && bytes.subarray(4, 8).toString('ascii') === 'ftyp') {
    return { type, filename: 'note.m4a' };
  }
  throw new BadRequestException('Unsupported voice recording format');
}

@Injectable()
export class StoryVoiceService {
  constructor(private readonly config: ConfigService) {}

  available() {
    return (
      this.config.get<string>('ENABLE_STORY_VOICE_NOTES') === 'true' &&
      Boolean(this.config.get<string>('CARTESIA_API_KEY')?.trim())
    );
  }

  async transcribe(file: Express.Multer.File | undefined) {
    if (!this.available()) {
      throw new ServiceUnavailableException('Voice transcription is not enabled');
    }
    if (!file?.buffer?.length || file.buffer.length > MAX_BYTES) {
      throw new BadRequestException('Select a recording smaller than 4 MB');
    }
    const format = recordingFormat(file.buffer, file.mimetype);
    const form = new FormData();
    form.append(
      'file',
      new Blob([new Uint8Array(file.buffer)], { type: format.type }),
      format.filename
    );
    form.append('model', MODEL);
    form.append('language', 'en');

    try {
      const response = await fetch('https://api.cartesia.ai/stt', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${this.config.get<string>('CARTESIA_API_KEY')}`,
          'Cartesia-Version': API_VERSION,
        },
        body: form,
        signal: AbortSignal.timeout(25_000),
        redirect: 'error',
      });
      if (!response.ok) throw new Error('Provider rejected transcription');
      const result: unknown = await response.json();
      if (
        !result ||
        typeof result !== 'object' ||
        !('text' in result) ||
        typeof result.text !== 'string'
      ) {
        throw new Error('Invalid transcription result');
      }
      const text = result.text.trim();
      if (!text || text.length > 8000) throw new Error('Invalid transcript length');
      return { text, provider: 'cartesia', model: MODEL, language: 'en', reviewRequired: true };
    } catch {
      // Never include audio, transcript, credential or provider response in errors.
      throw new ServiceUnavailableException(
        'Voice transcription unavailable. Retry or type your note.'
      );
    }
  }
}

@Controller('story/voice')
@UseGuards(JwtAuthGuard, StoryEnabledGuard)
export class StoryVoiceController {
  constructor(private readonly voice: StoryVoiceService) {}

  @Get('capability')
  capability() {
    return { available: this.voice.available(), provider: 'cartesia' };
  }

  @Post('transcribe')
  @Throttle({ long: { limit: 6, ttl: 60_000 } })
  @UseInterceptors(
    FileInterceptor('file', { limits: { fileSize: MAX_BYTES, files: 1, fields: 0, parts: 2 } })
  )
  transcribe(@UploadedFile() file?: Express.Multer.File) {
    return this.voice.transcribe(file);
  }
}
